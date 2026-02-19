"""Text2KG builder for paper-style MMGraphRAG indexing.

Supports two entity/relation extraction modes:
- Asset-based (template): deterministic extraction from ExtractedAssets
- LLM-based (open): Gemini reads each text chunk and freely extracts
  arbitrary entities and relations (paper-aligned)
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
import structlog

from src.core.config import get_settings
from src.models.asset import ExtractedAssets
from src.services.creative_preprocessor import TextChunk

logger = structlog.get_logger()
settings = get_settings()

genai.configure(api_key=settings.google_api_key)


ENTITY_RELATION_EXTRACTION_PROMPT = """You are an expert knowledge graph builder for advertising creative analysis.

Given the text chunk below, extract ALL meaningful entities and relationships.

## Text Chunk
Source: {source}
Content:
{text}

## Rules
- Extract concrete entities: people, objects, brands, actions, emotions, locations, concepts.
- Extract relationships between entity pairs with a descriptive relation type and a strength score.
- Strength score: 0.0 (very weak) to 1.0 (very strong / explicitly stated).
- Entity types should be one of: person, object, brand, action, emotion, location, concept, hook, cta, scenario.
- Relation types should be UPPER_SNAKE_CASE (e.g. USES, PROMOTES, EVOKES, LOCATED_IN, DEMONSTRATES, TARGETS, CONTRASTS_WITH).

Return ONLY valid JSON:
{{
  "entities": [
    {{"name": "...", "type": "...", "description": "brief description"}}
  ],
  "relations": [
    {{"source": "entity name", "target": "entity name", "relation": "RELATION_TYPE", "weight": 0.0, "description": "brief explanation"}}
  ]
}}
"""


@dataclass
class TextEntity:
    """Entity extracted from textual context."""

    id: str
    name: str
    entity_type: str
    description: str
    source_chunk: str
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.entity_type,
            "description": self.description,
            "source_chunk": self.source_chunk,
            "attributes": self.attributes,
        }


@dataclass
class TextRelation:
    """Relation between textual entities."""

    source: str
    target: str
    relation: str
    weight: float = 1.0
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "weight": self.weight,
            "description": self.description,
        }


class Text2KGBuilder:
    """Converts creative text chunks + extracted assets into a text KG.

    When ``settings.text2kg_llm_extraction`` is enabled, each text chunk is
    additionally processed by Gemini to extract free-form entities and
    relations (paper-aligned open information extraction).
    """

    def __init__(self, model_name: Optional[str] = None):
        self._model = genai.GenerativeModel(model_name or settings.normalizer_model)

    async def build(
        self,
        creative_id: str,
        text_chunks: List[TextChunk],
        extracted_assets: Optional[ExtractedAssets] = None,
    ) -> Dict[str, Any]:
        entities: List[TextEntity] = []
        relations: List[TextRelation] = []

        # Chunk entities (structural nodes)
        for idx, chunk in enumerate(text_chunks):
            entities.append(TextEntity(
                id=f"tkg_chunk_{creative_id}_{idx}",
                name=f"chunk_{idx}",
                entity_type="text_chunk",
                description=chunk.text,
                source_chunk=chunk.id,
                attributes=chunk.metadata,
            ))

        # Domain entities from extracted assets (template-based)
        if extracted_assets:
            self._append_asset_entities(creative_id, extracted_assets, entities)
            self._append_asset_relations(entities, extracted_assets, relations)

        # LLM-based open entity/relation extraction (paper-aligned)
        if settings.text2kg_llm_extraction and settings.google_api_key and text_chunks:
            llm_entities, llm_relations = await self._llm_extract_all_chunks(
                creative_id, text_chunks
            )
            entities, relations = self._merge_llm_results(
                entities, relations, llm_entities, llm_relations,
            )

        # Sequential text coherence
        chunk_entities = [e for e in entities if e.entity_type == "text_chunk"]
        for idx in range(len(chunk_entities) - 1):
            relations.append(TextRelation(
                source=chunk_entities[idx].id,
                target=chunk_entities[idx + 1].id,
                relation="FOLLOWS",
                weight=0.6,
                description="Sequential text flow",
            ))

        logger.info(
            "Built Text2KG for %s: %d entities, %d relations",
            creative_id,
            len(entities),
            len(relations),
        )
        return {
            "entities": [e.to_dict() for e in entities],
            "relations": [r.to_dict() for r in relations],
        }

    # ------------------------------------------------------------------
    # LLM open extraction
    # ------------------------------------------------------------------

    async def _extract_entities_from_chunk(
        self,
        chunk: TextChunk,
        creative_id: str,
        start_idx: int,
    ) -> Tuple[List[TextEntity], List[TextRelation]]:
        """Call Gemini on a single text chunk to extract entities and relations."""
        prompt = ENTITY_RELATION_EXTRACTION_PROMPT.format(
            source=chunk.source,
            text=chunk.text,
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads((response.text or "{}").strip())
        except Exception as exc:
            logger.warning("LLM entity extraction failed for chunk %s: %s", chunk.id, exc)
            return [], []

        entities: List[TextEntity] = []
        raw_entities = payload.get("entities") or []
        name_to_id: Dict[str, str] = {}

        for idx, raw in enumerate(raw_entities):
            name = (raw.get("name") or "").strip()
            if not name:
                continue
            etype = (raw.get("type") or "concept").strip().lower()
            eid = f"tkg_llm_{creative_id}_{start_idx + idx}"
            name_to_id[name] = eid
            entities.append(TextEntity(
                id=eid,
                name=name,
                entity_type=etype,
                description=(raw.get("description") or name).strip(),
                source_chunk=chunk.id,
                attributes={"extraction_method": "llm"},
            ))

        relations: List[TextRelation] = []
        for raw_rel in payload.get("relations") or []:
            src_name = (raw_rel.get("source") or "").strip()
            tgt_name = (raw_rel.get("target") or "").strip()
            src_id = name_to_id.get(src_name)
            tgt_id = name_to_id.get(tgt_name)
            if not src_id or not tgt_id or src_id == tgt_id:
                continue
            weight = float(raw_rel.get("weight") or 0.5)
            relations.append(TextRelation(
                source=src_id,
                target=tgt_id,
                relation=(raw_rel.get("relation") or "RELATED_TO").upper(),
                weight=max(0.0, min(1.0, weight)),
                description=(raw_rel.get("description") or ""),
            ))

        return entities, relations

    async def _llm_extract_all_chunks(
        self,
        creative_id: str,
        chunks: List[TextChunk],
    ) -> Tuple[List[TextEntity], List[TextRelation]]:
        """Run LLM extraction on all chunks, deduplicate by (name_lower, type)."""
        all_entities: List[TextEntity] = []
        all_relations: List[TextRelation] = []
        global_idx = 0

        for chunk in chunks:
            ents, rels = await self._extract_entities_from_chunk(
                chunk, creative_id, start_idx=global_idx,
            )
            all_entities.extend(ents)
            all_relations.extend(rels)
            global_idx += len(ents)

        # Deduplicate entities by (name_lower, type)
        seen: Dict[Tuple[str, str], TextEntity] = {}
        deduped_entities: List[TextEntity] = []
        id_remap: Dict[str, str] = {}

        for entity in all_entities:
            key = (entity.name.strip().lower(), entity.entity_type)
            if key in seen:
                id_remap[entity.id] = seen[key].id
                existing = seen[key]
                if len(entity.description) > len(existing.description):
                    existing.description = entity.description
            else:
                seen[key] = entity
                deduped_entities.append(entity)

        # Remap relation IDs after deduplication
        deduped_relations: List[TextRelation] = []
        rel_keys_seen: set = set()
        for rel in all_relations:
            src = id_remap.get(rel.source, rel.source)
            tgt = id_remap.get(rel.target, rel.target)
            if src == tgt:
                continue
            key = (src, tgt, rel.relation)
            if key in rel_keys_seen:
                continue
            rel_keys_seen.add(key)
            deduped_relations.append(TextRelation(
                source=src,
                target=tgt,
                relation=rel.relation,
                weight=rel.weight,
                description=rel.description,
            ))

        logger.info(
            "LLM extraction: %d raw entities -> %d deduped, %d raw relations -> %d deduped",
            len(all_entities), len(deduped_entities),
            len(all_relations), len(deduped_relations),
        )
        return deduped_entities, deduped_relations

    @staticmethod
    def _merge_llm_results(
        asset_entities: List[TextEntity],
        asset_relations: List[TextRelation],
        llm_entities: List[TextEntity],
        llm_relations: List[TextRelation],
    ) -> Tuple[List[TextEntity], List[TextRelation]]:
        """Merge LLM-extracted results with asset-based results.

        Deduplication: if an LLM entity matches an existing asset entity
        by (name_lower, type), keep the asset entity but update its
        description if the LLM version is richer.
        """
        existing_keys: Dict[Tuple[str, str], TextEntity] = {}
        for e in asset_entities:
            existing_keys[(e.name.strip().lower(), e.entity_type)] = e

        id_remap: Dict[str, str] = {}
        for llm_ent in llm_entities:
            key = (llm_ent.name.strip().lower(), llm_ent.entity_type)
            if key in existing_keys:
                existing = existing_keys[key]
                id_remap[llm_ent.id] = existing.id
                if len(llm_ent.description) > len(existing.description):
                    existing.description = llm_ent.description
            else:
                asset_entities.append(llm_ent)
                existing_keys[key] = llm_ent

        rel_keys_seen: set = set()
        for rel in asset_relations:
            rel_keys_seen.add((rel.source, rel.target, rel.relation))

        for rel in llm_relations:
            src = id_remap.get(rel.source, rel.source)
            tgt = id_remap.get(rel.target, rel.target)
            if src == tgt:
                continue
            key = (src, tgt, rel.relation)
            if key in rel_keys_seen:
                continue
            rel_keys_seen.add(key)
            asset_relations.append(TextRelation(
                source=src,
                target=tgt,
                relation=rel.relation,
                weight=rel.weight,
                description=rel.description,
            ))

        return asset_entities, asset_relations

    def _append_asset_entities(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        entities: List[TextEntity],
    ) -> None:
        for idx, hook in enumerate(extracted_assets.hooks):
            entities.append(TextEntity(
                id=f"tkg_hook_{creative_id}_{idx}",
                name=hook.hook_type,
                entity_type="hook",
                description=hook.text_content or hook.description,
                source_chunk="hook",
                attributes={"hook_type": hook.hook_type},
            ))

        for idx, cta in enumerate(extracted_assets.ctas):
            entities.append(TextEntity(
                id=f"tkg_cta_{creative_id}_{idx}",
                name=cta.cta_type or "cta",
                entity_type="cta",
                description=cta.text_content or cta.description,
                source_chunk="cta",
                attributes={"urgency_level": cta.urgency_level},
            ))

        for idx, emotion in enumerate(extracted_assets.emotions):
            entities.append(TextEntity(
                id=f"tkg_emotion_{creative_id}_{idx}",
                name=emotion.primary_emotion,
                entity_type="emotion",
                description=emotion.description,
                source_chunk="emotion",
                attributes={"intensity": emotion.intensity},
            ))

        for idx, obj in enumerate(extracted_assets.objects):
            entities.append(TextEntity(
                id=f"tkg_object_{creative_id}_{idx}",
                name=obj.object_type,
                entity_type="object",
                description=obj.description,
                source_chunk="object",
                attributes={"brand": obj.brand, "color": obj.color},
            ))

    def _append_asset_relations(
        self,
        entities: List[TextEntity],
        extracted_assets: ExtractedAssets,
        relations: List[TextRelation],
    ) -> None:
        hooks = [e for e in entities if e.entity_type == "hook"]
        ctas = [e for e in entities if e.entity_type == "cta"]
        emotions = [e for e in entities if e.entity_type == "emotion"]
        objects = [e for e in entities if e.entity_type == "object"]

        # hook -> cta (persuasion path)
        for hook in hooks:
            for cta in ctas:
                relations.append(TextRelation(
                    source=hook.id,
                    target=cta.id,
                    relation="LEADS_TO",
                    weight=0.75,
                    description="Hook flows into CTA",
                ))

        # hook -> emotion
        for hook in hooks:
            for emotion in emotions:
                relations.append(TextRelation(
                    source=hook.id,
                    target=emotion.id,
                    relation="EVOKES",
                    weight=0.8,
                    description="Hook evokes emotional response",
                ))

        # object -> cta (product-centric CTA)
        for obj in objects:
            for cta in ctas:
                relations.append(TextRelation(
                    source=obj.id,
                    target=cta.id,
                    relation="SUPPORTED_BY",
                    weight=0.6,
                    description="Object context supports CTA",
                ))


_text2kg_builder: Optional[Text2KGBuilder] = None


def get_text2kg_builder() -> Text2KGBuilder:
    """Get singleton Text2KG builder."""
    global _text2kg_builder
    if _text2kg_builder is None:
        _text2kg_builder = Text2KGBuilder()
    return _text2kg_builder
