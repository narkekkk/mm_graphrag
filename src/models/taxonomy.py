"""Pydantic models for Taxonomy and Normalization."""

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class TaxonomyCategory(str, Enum):
    """Categories of taxonomy tags."""
    OBJECTS = "objects"
    EMOTIONS = "emotions"
    ACTIONS = "actions"
    HOOKS = "hooks"
    SPEAKERS = "speakers"
    SETTINGS = "settings"
    CTAS = "ctas"


class TaxonomyTag(BaseModel):
    """A single taxonomy tag."""
    id: str = Field(..., description="Canonical tag ID (e.g., 'SMARTPHONE')")
    category: TaxonomyCategory
    display_name: str = Field(..., description="Human-readable name")
    aliases: List[str] = Field(default_factory=list, description="Alternative names")
    description: Optional[str] = None
    parent_id: Optional[str] = Field(None, description="Parent tag for hierarchical taxonomy")


class NormalizationRequest(BaseModel):
    """Request for normalizing raw tags."""
    category: TaxonomyCategory
    raw_tags: List[str] = Field(..., description="Raw tags from Vision LLM")
    context: Optional[str] = Field(None, description="Additional context for better normalization")


class NormalizedTag(BaseModel):
    """A normalized tag result."""
    original: str = Field(..., description="Original raw tag")
    normalized: str = Field(..., description="Normalized canonical tag")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_new_suggestion: bool = Field(default=False)


class NormalizationResponse(BaseModel):
    """Response from normalization service."""
    normalized_tags: List[NormalizedTag]
    suggestions: List[str] = Field(
        default_factory=list,
        description="Suggested new tags not in current taxonomy"
    )


class TaxonomyConfig(BaseModel):
    """Configuration for a taxonomy category."""
    category: TaxonomyCategory
    tags: List[TaxonomyTag]
    allow_new_suggestions: bool = True
    max_suggestions_per_request: int = 5


class FullTaxonomy(BaseModel):
    """Complete taxonomy configuration."""
    objects: List[TaxonomyTag] = Field(default_factory=list)
    emotions: List[TaxonomyTag] = Field(default_factory=list)
    actions: List[TaxonomyTag] = Field(default_factory=list)
    hooks: List[TaxonomyTag] = Field(default_factory=list)
    speakers: List[TaxonomyTag] = Field(default_factory=list)
    settings: List[TaxonomyTag] = Field(default_factory=list)
    ctas: List[TaxonomyTag] = Field(default_factory=list)
    
    def get_tags_for_category(self, category: TaxonomyCategory) -> List[TaxonomyTag]:
        """Get all tags for a specific category."""
        return getattr(self, category.value, [])
    
    def get_tag_ids_for_category(self, category: TaxonomyCategory) -> List[str]:
        """Get all tag IDs for a specific category."""
        return [tag.id for tag in self.get_tags_for_category(category)]
    
    def find_tag_by_alias(
        self, 
        category: TaxonomyCategory, 
        alias: str
    ) -> Optional[TaxonomyTag]:
        """Find a tag by its alias."""
        alias_lower = alias.lower()
        for tag in self.get_tags_for_category(category):
            if tag.id.lower() == alias_lower:
                return tag
            if alias_lower in [a.lower() for a in tag.aliases]:
                return tag
        return None

