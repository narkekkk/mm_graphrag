"""Tag Normalizer service using Gemini 2.5 Flash."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Set

import google.generativeai as genai
import yaml
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.models.taxonomy import (
    FullTaxonomy,
    NormalizationRequest,
    NormalizationResponse,
    NormalizedTag,
    TaxonomyCategory,
    TaxonomyTag,
)

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


class TaxonomyLoader:
    """Loads and manages taxonomy definitions from YAML files."""
    
    def __init__(self, taxonomy_dir: str = "taxonomy"):
        self._taxonomy_dir = Path(taxonomy_dir)
        self._taxonomy: Optional[FullTaxonomy] = None
        self._tag_lookup: Dict[str, Dict[str, TaxonomyTag]] = {}
    
    def load(self) -> FullTaxonomy:
        """Load all taxonomy files."""
        if self._taxonomy is not None:
            return self._taxonomy
        
        taxonomy_data = {}
        
        for category in TaxonomyCategory:
            file_path = self._taxonomy_dir / f"{category.value}.yaml"
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                    tags = [
                        TaxonomyTag(
                            id=tag['id'],
                            category=category,
                            display_name=tag['display_name'],
                            aliases=tag.get('aliases', []),
                            description=tag.get('description'),
                            parent_id=tag.get('parent_id'),
                        )
                        for tag in data.get('tags', [])
                    ]
                    taxonomy_data[category.value] = tags
                    
                    # Build lookup
                    self._tag_lookup[category.value] = {}
                    for tag in tags:
                        self._tag_lookup[category.value][tag.id.lower()] = tag
                        for alias in tag.aliases:
                            self._tag_lookup[category.value][alias.lower()] = tag
        
        self._taxonomy = FullTaxonomy(**taxonomy_data)
        return self._taxonomy
    
    def get_tag_ids(self, category: TaxonomyCategory) -> List[str]:
        """Get all tag IDs for a category."""
        taxonomy = self.load()
        return taxonomy.get_tag_ids_for_category(category)
    
    def find_tag(self, category: TaxonomyCategory, text: str) -> Optional[TaxonomyTag]:
        """Find a tag by text (ID or alias)."""
        self.load()
        lookup = self._tag_lookup.get(category.value, {})
        return lookup.get(text.lower())
    
    def get_tags_for_prompt(self, category: TaxonomyCategory) -> str:
        """Get formatted tag list for LLM prompt."""
        taxonomy = self.load()
        tags = taxonomy.get_tags_for_category(category)
        
        lines = []
        for tag in tags:
            aliases_str = ", ".join(tag.aliases[:3]) if tag.aliases else ""
            lines.append(f"- {tag.id}: {tag.display_name} (aliases: {aliases_str})")
        
        return "\n".join(lines)


class TagNormalizer:
    """Service for normalizing raw tags using Gemini 2.5 Flash."""
    
    def __init__(self):
        self._model = genai.GenerativeModel(settings.normalizer_model)
        self._taxonomy_loader = TaxonomyLoader()
    
    def _get_normalization_prompt(
        self, 
        category: TaxonomyCategory, 
        raw_tags: List[str],
        context: Optional[str] = None,
    ) -> str:
        """Generate the normalization prompt."""
        allowed_tags = self._taxonomy_loader.get_tags_for_prompt(category)
        
        context_section = ""
        if context:
            context_section = f"\nContext about these tags: {context}\n"
        
        return f"""You are a data normalizer. Your task is to map raw tags to canonical tags from a predefined taxonomy.

CATEGORY: {category.value}

ALLOWED CANONICAL TAGS:
{allowed_tags}

RAW TAGS TO NORMALIZE:
{json.dumps(raw_tags)}
{context_section}
RULES:
1. Map each raw tag to the MOST appropriate canonical tag from the allowed list
2. Use the tag ID (e.g., "SMARTPHONE" not "Smartphone")
3. Consider synonyms and related concepts
4. If a raw tag doesn't fit any canonical tag well, mark it as a suggestion
5. Set confidence based on how well the raw tag matches:
   - 1.0: Exact match or very close synonym
   - 0.8-0.9: Good semantic match
   - 0.6-0.7: Partial match, some ambiguity
   - Below 0.6: Consider marking as suggestion instead

Return a JSON object with this structure:
{{
  "normalized": [
    {{
      "original": "raw tag text",
      "normalized": "CANONICAL_TAG_ID",
      "confidence": 0.95,
      "is_new_suggestion": false
    }}
  ],
  "suggestions": ["suggested_new_tag_1", "suggested_new_tag_2"]
}}

For suggestions, include tags that:
- Don't fit well in existing categories
- Appear frequently and might deserve their own canonical tag
- Represent emerging trends or concepts

Return ONLY the JSON object, no additional text."""

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def normalize(
        self,
        category: TaxonomyCategory,
        raw_tags: List[str],
        context: Optional[str] = None,
    ) -> NormalizationResponse:
        """
        Normalize raw tags to canonical taxonomy tags.
        
        Args:
            category: The taxonomy category
            raw_tags: List of raw tags from Vision LLM
            context: Optional context for better normalization
            
        Returns:
            NormalizationResponse with normalized tags and suggestions
        """
        if not raw_tags:
            return NormalizationResponse(normalized_tags=[], suggestions=[])
        
        # First, try direct lookup for exact matches
        normalized = []
        tags_needing_llm = []
        
        for raw_tag in raw_tags:
            direct_match = self._taxonomy_loader.find_tag(category, raw_tag)
            if direct_match:
                normalized.append(NormalizedTag(
                    original=raw_tag,
                    normalized=direct_match.id,
                    confidence=1.0,
                    is_new_suggestion=False,
                ))
            else:
                tags_needing_llm.append(raw_tag)
        
        # If all tags matched directly, return early
        if not tags_needing_llm:
            return NormalizationResponse(normalized_tags=normalized, suggestions=[])
        
        # Use LLM for remaining tags
        prompt = self._get_normalization_prompt(category, tags_needing_llm, context)
        
        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            result = self._parse_response(response.text)
            
            # Combine direct matches with LLM results
            normalized.extend(result.normalized_tags)
            
            return NormalizationResponse(
                normalized_tags=normalized,
                suggestions=result.suggestions,
            )
            
        except Exception as e:
            logger.error(f"Failed to normalize tags: {e}")
            # Return tags as-is with low confidence
            for tag in tags_needing_llm:
                normalized.append(NormalizedTag(
                    original=tag,
                    normalized=tag.upper().replace(" ", "_"),
                    confidence=0.5,
                    is_new_suggestion=True,
                ))
            return NormalizationResponse(normalized_tags=normalized, suggestions=tags_needing_llm)
    
    def _parse_response(self, response_text: str) -> NormalizationResponse:
        """Parse LLM response into NormalizationResponse."""
        try:
            # Clean response
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            data = json.loads(text)
            
            normalized_tags = [
                NormalizedTag(
                    original=item["original"],
                    normalized=item["normalized"],
                    confidence=item.get("confidence", 0.8),
                    is_new_suggestion=item.get("is_new_suggestion", False),
                )
                for item in data.get("normalized", [])
            ]
            
            return NormalizationResponse(
                normalized_tags=normalized_tags,
                suggestions=data.get("suggestions", []),
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse normalization response: {e}")
            return NormalizationResponse(normalized_tags=[], suggestions=[])
    
    async def normalize_asset_description(
        self,
        asset_type: str,
        description: str,
    ) -> List[str]:
        """
        Extract and normalize tags from an asset description.
        
        Args:
            asset_type: Type of asset (hook, object, emotion, etc.)
            description: Raw description from Vision LLM
            
        Returns:
            List of normalized tag IDs
        """
        # Map asset types to taxonomy categories
        category_mapping = {
            "hook": TaxonomyCategory.HOOKS,
            "object": TaxonomyCategory.OBJECTS,
            "emotion": TaxonomyCategory.EMOTIONS,
            "speaker": TaxonomyCategory.SPEAKERS,
            "scenario": TaxonomyCategory.ACTIONS,
            "context": TaxonomyCategory.SETTINGS,
            "cta": TaxonomyCategory.CTAS,
        }
        
        category = category_mapping.get(asset_type.lower())
        if not category:
            logger.warning(f"Unknown asset type: {asset_type}")
            return []
        
        # Extract key terms from description
        extraction_prompt = f"""Extract the key descriptive terms from this {asset_type} description that should be normalized into taxonomy tags.

Description: "{description}"

Return a JSON array of key terms (strings only):
["term1", "term2", "term3"]

Focus on:
- Main concepts and objects mentioned
- Actions or behaviors described
- Emotional tones or moods
- Settings or contexts

Return ONLY the JSON array."""

        try:
            response = self._model.generate_content(
                extraction_prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            raw_tags = json.loads(text)
            
            # Normalize the extracted tags
            result = await self.normalize(category, raw_tags, context=description)
            
            return [tag.normalized for tag in result.normalized_tags if not tag.is_new_suggestion]
            
        except Exception as e:
            logger.error(f"Failed to extract and normalize tags: {e}")
            return []


# Singleton instances
_taxonomy_loader: Optional[TaxonomyLoader] = None
_normalizer: Optional[TagNormalizer] = None


def get_taxonomy_loader() -> TaxonomyLoader:
    """Get the taxonomy loader singleton."""
    global _taxonomy_loader
    if _taxonomy_loader is None:
        _taxonomy_loader = TaxonomyLoader()
    return _taxonomy_loader


def get_normalizer() -> TagNormalizer:
    """Get the normalizer singleton."""
    global _normalizer
    if _normalizer is None:
        _normalizer = TagNormalizer()
    return _normalizer

