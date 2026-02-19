"""Img2Graph builder implementing paper-style 5-step flow for creatives."""

import base64
import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
import structlog

from src.core.config import get_settings
from src.models.asset import ExtractedAssets
from src.services.creative_preprocessor import FeatureBlock

logger = structlog.get_logger()
settings = get_settings()
genai.configure(api_key=settings.google_api_key)


BLOCK_DESCRIPTION_PROMPT = """You are extracting structured visual information from an advertising creative feature block.

Return ONLY JSON:
{
  "description": "concise visual description",
  "entity_hints": ["entity mention", "entity mention"],
  "relation_hints": [
    {"source": "entity", "target": "entity", "relation": "USES", "confidence": 0.0}
  ]
}
"""

BLOCK_ENTITY_LINK_PROMPT = """Match one feature block to the most likely entity candidate.

Feature block:
{block_payload}

Candidates:
{candidates_payload}

Return ONLY JSON:
{
  "scores": [
    {"entity_id": "...", "score": 0.0}
  ]
}
"""

GLOBAL_ENTITY_PROMPT = """Create a global scene entity for this advertising creative.

Creative summary:
{summary}

Visual blocks:
{blocks_payload}

Return ONLY JSON:
{
  "scene_description": "...",
  "main_subject": "...",
  "scene_type": "...",
  "mood": "...",
  "visual_style": "..."
}
"""

RELATION_EXTRACTION_PROMPT = """You are an expert visual scene analyzer for advertising creatives.

Given the entities and visual block descriptions below, extract ALL meaningful relationships — both **explicit** (directly observable) and **implicit** (inferred from context, spatial arrangement, visual contrast, narrative role, etc.).

## Entities
{entities_payload}

## Visual Block Descriptions
{blocks_payload}

## Rules
- For each relationship, assign a **strength** score from 0.0 to 1.0.
  - 1.0 = clearly observable, undeniable connection
  - 0.5 = plausible, inferred from context
  - below 0.3 = speculative
- Mark each relation as explicit (directly visible) or implicit (inferred).
- Relation types should be UPPER_SNAKE_CASE (e.g. USES, HOLDS, PROMOTES, EVOKES, CONTRASTS_WITH, REINFORCES, SYMBOLIZES, COMPLEMENTS, TARGETS, APPEARS_WITH).
- Include evidence text explaining why the relation exists.

Return ONLY valid JSON:
{{
  "relations": [
    {{
      "source": "entity label",
      "target": "entity label",
      "relation_type": "RELATION_TYPE",
      "strength": 0.0,
      "is_implicit": false,
      "evidence": "brief explanation"
    }}
  ]
}}
"""


@dataclass
class ImageEntity:
    """Entity extracted from visual content."""

    id: str
    label: str
    entity_type: str
    description: str
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "type": self.entity_type,
            "description": self.description,
            "attributes": self.attributes,
        }


@dataclass
class ImageRelation:
    """Relation between visual entities."""

    source: str
    target: str
    relation: str
    weight: float = 1.0
    description: str = ""
    is_implicit: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "weight": self.weight,
            "description": self.description,
            "is_implicit": self.is_implicit,
        }


class Img2GraphBuilder:
    """Build an image KG from feature blocks and extracted visual assets."""

    def __init__(self, model_name: Optional[str] = None):
        self._model = genai.GenerativeModel(model_name or settings.vision_model)

    async def build(
        self,
        creative_id: str,
        feature_blocks: List[FeatureBlock],
        extracted_assets: ExtractedAssets,
    ) -> Dict[str, Any]:
        # Step 1: segmentation from prepared feature blocks.
        segmented_blocks = self._segment_feature_blocks(feature_blocks)

        # Step 2: per-block descriptions with MLLM enrichment.
        described_blocks: List[Dict[str, Any]] = []
        for block in segmented_blocks:
            described_blocks.append(await self._describe_block(block))

        # Step 3: entity + relation extraction (template + LLM implicit/explicit).
        image_entities = self._extract_image_entities(creative_id, extracted_assets, described_blocks)
        image_relations, relation_evidences = await self._extract_image_relations(
            image_entities,
            extracted_assets,
            described_blocks,
            creative_id,
        )

        # Step 4: block -> entity linking using LLM ranking + lexical fallback.
        block_links, block_entity_scores = await self._link_blocks_to_entities(
            described_blocks,
            image_entities,
        )

        # Step 5: global image entity.
        global_entity, global_entity_source = await self._build_global_entity(
            creative_id=creative_id,
            extracted_assets=extracted_assets,
            described_blocks=described_blocks,
        )

        logger.info(
            "Built Img2Graph for %s: %d blocks, %d entities, %d relations",
            creative_id,
            len(segmented_blocks),
            len(image_entities),
            len(image_relations),
        )
        return {
            "feature_blocks": [b.__dict__ for b in segmented_blocks],
            "described_blocks": described_blocks,
            "entities": [e.to_dict() for e in image_entities],
            "relations": [r.to_dict() for r in image_relations],
            "block_links": block_links,
            "block_entity_scores": block_entity_scores,
            "relation_evidences": relation_evidences,
            "global_entity": global_entity,
            "global_entity_source": global_entity_source,
            "pipeline_steps": {
                "segmentation": True,
                "block_description": True,
                "entity_relation_extraction": True,
                "block_entity_linking": True,
                "global_entity": True,
            },
        }

    def _segment_feature_blocks(self, feature_blocks: List[FeatureBlock]) -> List[FeatureBlock]:
        # Segment ordering keeps temporal consistency for videos.
        return sorted(
            feature_blocks,
            key=lambda b: (
                b.timestamp_start if b.timestamp_start is not None else 10e9,
                b.frame_index if b.frame_index is not None else 10e9,
                b.id,
            ),
        )

    async def _describe_block(self, block: FeatureBlock) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "block_id": block.id,
            "label": block.label,
            "description": block.description,
            "block_type": block.block_type,
            "timestamp_start": block.timestamp_start,
            "timestamp_end": block.timestamp_end,
            "source_ref": block.source_ref,
            "frame_index": block.frame_index,
            "track_id": block.track_id,
            "modality": block.modality,
            "evidence_confidence": block.evidence_confidence,
            "metadata": block.metadata,
            "entity_hints": [],
            "relation_hints": [],
        }

        if not settings.google_api_key or not settings.img2graph_llm_block_descriptions:
            return payload

        try:
            parts: List[Any] = [
                BLOCK_DESCRIPTION_PROMPT,
                json.dumps({
                    "label": block.label,
                    "description": block.description,
                    "block_type": block.block_type,
                    "metadata": block.metadata,
                }),
            ]
            if block.image_base64:
                parts.append({
                    "mime_type": "image/jpeg",
                    "data": base64.b64decode(block.image_base64),
                })

            response = self._model.generate_content(
                parts,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            result = json.loads((response.text or "{}").strip())
            payload["description"] = result.get("description") or payload["description"]
            payload["entity_hints"] = [
                e for e in (result.get("entity_hints") or [])
                if isinstance(e, str) and e.strip()
            ][:8]
            payload["relation_hints"] = [
                r for r in (result.get("relation_hints") or [])
                if isinstance(r, dict)
            ][:8]
            return payload
        except Exception as exc:
            logger.warning("Block description enrichment failed for %s: %s", block.id, exc)
            return payload

    def _extract_image_entities(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        described_blocks: List[Dict[str, Any]],
    ) -> List[ImageEntity]:
        entities: List[ImageEntity] = []
        idx = 0

        def add_entity(label: str, entity_type: str, description: str, attributes: Optional[Dict[str, Any]] = None) -> None:
            nonlocal idx
            normalized = (label or "").strip().lower()
            if not normalized:
                return
            for existing in entities:
                if existing.entity_type == entity_type and existing.label.strip().lower() == normalized:
                    return
            entities.append(ImageEntity(
                id=f"ikg_{entity_type}_{creative_id}_{idx}",
                label=label,
                entity_type=entity_type,
                description=description or label,
                attributes=attributes or {},
            ))
            idx += 1

        for speaker in extracted_assets.speakers:
            add_entity(
                label=speaker.role or "speaker",
                entity_type="person",
                description=speaker.description,
                attributes={
                    "gender": speaker.gender,
                    "clothing_color": speaker.clothing_color,
                    "expression": speaker.expression_detail,
                },
            )

        for obj in extracted_assets.objects:
            add_entity(
                label=obj.object_type or "object",
                entity_type="object",
                description=obj.description,
                attributes={
                    "brand": obj.brand,
                    "color": obj.color,
                    "material": obj.material,
                    "position": obj.position,
                },
            )

        for hook in extracted_assets.hooks:
            add_entity(
                label=hook.hook_type or "hook",
                entity_type="hook",
                description=hook.text_content or hook.description,
            )

        for cta in extracted_assets.ctas:
            add_entity(
                label=cta.cta_type or "cta",
                entity_type="cta",
                description=cta.text_content or cta.description,
            )

        for block in described_blocks:
            for hint in block.get("entity_hints", []):
                add_entity(
                    label=hint[:80],
                    entity_type="visual_hint",
                    description=f"Entity hint from block {block.get('block_id')}: {hint}",
                    attributes={
                        "source_block": block.get("block_id"),
                        "source_ref": block.get("source_ref"),
                    },
                )

        return entities

    async def _extract_image_relations(
        self,
        entities: List[ImageEntity],
        extracted_assets: ExtractedAssets,
        described_blocks: List[Dict[str, Any]],
        creative_id: str = "",
    ) -> Tuple[List[ImageRelation], List[Dict[str, Any]]]:
        relations: List[ImageRelation] = []
        evidences: List[Dict[str, Any]] = []

        # --- Template-based relations (baseline) ---
        people = [e for e in entities if e.entity_type == "person"]
        objects = [e for e in entities if e.entity_type == "object"]
        hooks = [e for e in entities if e.entity_type == "hook"]
        ctas = [e for e in entities if e.entity_type == "cta"]

        for person in people:
            for obj in objects:
                weight = 0.75
                relation = ImageRelation(
                    source=person.id,
                    target=obj.id,
                    relation="USES",
                    weight=weight,
                    description="Person interacts with object in creative",
                )
                if relation.weight >= settings.paper_relation_min_conf:
                    relations.append(relation)
                    evidences.append({
                        "source": person.id,
                        "target": obj.id,
                        "relation": relation.relation,
                        "weight": relation.weight,
                        "evidence": self._find_relation_evidence(person.label, obj.label, described_blocks),
                    })

        for hook in hooks:
            for cta in ctas:
                relation = ImageRelation(
                    source=hook.id,
                    target=cta.id,
                    relation="LEADS_TO",
                    weight=0.8,
                    description="Hook transitions to CTA",
                )
                if relation.weight >= settings.paper_relation_min_conf:
                    relations.append(relation)
                    evidences.append({
                        "source": hook.id,
                        "target": cta.id,
                        "relation": relation.relation,
                        "weight": relation.weight,
                        "evidence": self._find_relation_evidence(hook.label, cta.label, described_blocks),
                    })

        # Additional relation hints from block-level extraction.
        entity_by_label = {e.label.lower(): e for e in entities}
        for block in described_blocks:
            for hint in block.get("relation_hints", []):
                source_label = (hint.get("source") or "").strip().lower()
                target_label = (hint.get("target") or "").strip().lower()
                if not source_label or not target_label:
                    continue
                source_entity = entity_by_label.get(source_label)
                target_entity = entity_by_label.get(target_label)
                if not source_entity or not target_entity:
                    source_entity = self._find_best_entity_by_label(source_label, entities)
                    target_entity = self._find_best_entity_by_label(target_label, entities)
                if not source_entity or not target_entity or source_entity.id == target_entity.id:
                    continue

                relation_type = (hint.get("relation") or "APPEARS_WITH").upper()
                confidence = float(hint.get("confidence") or 0.6)
                if confidence < settings.paper_relation_min_conf:
                    continue
                relation = ImageRelation(
                    source=source_entity.id,
                    target=target_entity.id,
                    relation=relation_type,
                    weight=confidence,
                    description=f"Relation extracted from block {block.get('block_id')}",
                )
                relations.append(relation)
                evidences.append({
                    "source": source_entity.id,
                    "target": target_entity.id,
                    "relation": relation_type,
                    "weight": confidence,
                    "evidence": {
                        "block_id": block.get("block_id"),
                        "source_ref": block.get("source_ref"),
                    },
                })

        # --- LLM-based implicit + explicit relation extraction (paper-aligned) ---
        if settings.img2graph_llm_relations and settings.google_api_key and entities:
            llm_relations, llm_evidences = await self._extract_relations_with_llm(
                entities, described_blocks, creative_id,
            )
            relations, evidences = self._merge_relations(
                relations, evidences, llm_relations, llm_evidences,
            )

        return relations, evidences

    async def _extract_relations_with_llm(
        self,
        entities: List[ImageEntity],
        described_blocks: List[Dict[str, Any]],
        creative_id: str,
    ) -> Tuple[List[ImageRelation], List[Dict[str, Any]]]:
        """Call MLLM to extract explicit and implicit relations with strength scores."""
        entities_payload = json.dumps([
            {"label": e.label, "type": e.entity_type, "description": e.description}
            for e in entities[:30]
        ], ensure_ascii=False)
        blocks_payload = json.dumps([
            {
                "block_id": b.get("block_id"),
                "label": b.get("label"),
                "description": b.get("description"),
                "block_type": b.get("block_type"),
            }
            for b in described_blocks[:20]
        ], ensure_ascii=False)

        prompt = RELATION_EXTRACTION_PROMPT.format(
            entities_payload=entities_payload,
            blocks_payload=blocks_payload,
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.15,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads((response.text or "{}").strip())
        except Exception as exc:
            logger.warning("LLM relation extraction failed for %s: %s", creative_id, exc)
            return [], []

        entity_by_label = {e.label.lower(): e for e in entities}
        relations: List[ImageRelation] = []
        evidences: List[Dict[str, Any]] = []

        for raw in payload.get("relations") or []:
            src_label = (raw.get("source") or "").strip().lower()
            tgt_label = (raw.get("target") or "").strip().lower()
            if not src_label or not tgt_label:
                continue
            src_entity = entity_by_label.get(src_label) or self._find_best_entity_by_label(src_label, entities)
            tgt_entity = entity_by_label.get(tgt_label) or self._find_best_entity_by_label(tgt_label, entities)
            if not src_entity or not tgt_entity or src_entity.id == tgt_entity.id:
                continue

            strength = float(raw.get("strength") or 0.5)
            strength = max(0.0, min(1.0, strength))
            if strength < settings.paper_relation_min_conf:
                continue

            is_implicit = bool(raw.get("is_implicit", False))
            relation_type = (raw.get("relation_type") or "RELATED_TO").upper()
            evidence_text = (raw.get("evidence") or "").strip()

            relations.append(ImageRelation(
                source=src_entity.id,
                target=tgt_entity.id,
                relation=relation_type,
                weight=strength,
                description=evidence_text,
                is_implicit=is_implicit,
            ))
            evidences.append({
                "source": src_entity.id,
                "target": tgt_entity.id,
                "relation": relation_type,
                "weight": strength,
                "is_implicit": is_implicit,
                "evidence": {"llm_explanation": evidence_text},
            })

        logger.info(
            "LLM relation extraction for %s: %d relations (%d implicit)",
            creative_id,
            len(relations),
            sum(1 for r in relations if r.is_implicit),
        )
        return relations, evidences

    @staticmethod
    def _merge_relations(
        template_relations: List[ImageRelation],
        template_evidences: List[Dict[str, Any]],
        llm_relations: List[ImageRelation],
        llm_evidences: List[Dict[str, Any]],
    ) -> Tuple[List[ImageRelation], List[Dict[str, Any]]]:
        """Merge template and LLM relations, dedup by (source, target, relation), keep higher weight."""
        seen: Dict[Tuple[str, str, str], int] = {}
        merged_relations = list(template_relations)
        merged_evidences = list(template_evidences)

        for idx, rel in enumerate(merged_relations):
            seen[(rel.source, rel.target, rel.relation)] = idx

        for rel, evi in zip(llm_relations, llm_evidences):
            key = (rel.source, rel.target, rel.relation)
            if key in seen:
                existing_idx = seen[key]
                if rel.weight > merged_relations[existing_idx].weight:
                    merged_relations[existing_idx] = rel
                    merged_evidences[existing_idx] = evi
            else:
                seen[key] = len(merged_relations)
                merged_relations.append(rel)
                merged_evidences.append(evi)

        return merged_relations, merged_evidences

    async def _link_blocks_to_entities(
        self,
        described_blocks: List[Dict[str, Any]],
        entities: List[ImageEntity],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        links: List[Dict[str, Any]] = []
        scores: List[Dict[str, Any]] = []

        if not entities:
            return links, scores

        for block in described_blocks:
            candidate_scores = self._compute_lexical_candidate_scores(block, entities)
            llm_scores = await self._score_candidates_with_llm(block, entities)
            if llm_scores:
                merged_scores = {
                    c["entity_id"]: max(float(c["score"]), candidate_scores.get(c["entity_id"], 0.0))
                    for c in llm_scores
                }
                for entity_id, lexical_score in candidate_scores.items():
                    merged_scores.setdefault(entity_id, lexical_score)
            else:
                merged_scores = candidate_scores

            ranked = sorted(
                [{"entity_id": eid, "score": float(score)} for eid, score in merged_scores.items()],
                key=lambda x: x["score"],
                reverse=True,
            )
            if not ranked:
                continue

            best = ranked[0]
            scores.append({
                "block_id": block.get("block_id"),
                "scores": ranked[:10],
            })

            if best["score"] < settings.paper_block_link_threshold:
                continue

            links.append({
                "block_id": block.get("block_id"),
                "entity_id": best["entity_id"],
                "confidence": best["score"],
                "evidence_ref": block.get("source_ref") or block.get("block_id"),
                "method": "llm_ranking" if llm_scores else "lexical_fallback",
            })

        return links, scores

    def _compute_lexical_candidate_scores(
        self,
        block: Dict[str, Any],
        entities: List[ImageEntity],
    ) -> Dict[str, float]:
        block_text = f"{block.get('label', '')} {block.get('description', '')}".lower().strip()
        hint_text = " ".join(block.get("entity_hints") or []).lower().strip()
        combined_text = f"{block_text} {hint_text}".strip()

        result: Dict[str, float] = {}
        for entity in entities:
            entity_text = f"{entity.label} {entity.description}".lower().strip()
            ratio = SequenceMatcher(None, combined_text, entity_text).ratio()
            token_overlap = self._token_overlap_score(combined_text, entity_text)
            result[entity.id] = min(1.0, (0.65 * ratio) + (0.35 * token_overlap))
        return result

    async def _score_candidates_with_llm(
        self,
        block: Dict[str, Any],
        entities: List[ImageEntity],
    ) -> List[Dict[str, Any]]:
        if not settings.google_api_key or not settings.img2graph_llm_block_scoring:
            return []

        lexical_scores = self._compute_lexical_candidate_scores(block, entities)
        candidate_entities = sorted(
            entities,
            key=lambda e: lexical_scores.get(e.id, 0.0),
            reverse=True,
        )[:8]
        if not candidate_entities:
            return []

        block_payload = {
            "block_id": block.get("block_id"),
            "label": block.get("label"),
            "description": block.get("description"),
            "entity_hints": block.get("entity_hints"),
            "metadata": block.get("metadata"),
        }
        candidates_payload = [
            {
                "entity_id": e.id,
                "label": e.label,
                "type": e.entity_type,
                "description": e.description,
                "lexical_score": lexical_scores.get(e.id, 0.0),
            }
            for e in candidate_entities
        ]

        try:
            response = self._model.generate_content(
                BLOCK_ENTITY_LINK_PROMPT.format(
                    block_payload=json.dumps(block_payload, ensure_ascii=False),
                    candidates_payload=json.dumps(candidates_payload, ensure_ascii=False),
                ),
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads((response.text or "{}").strip())
            raw_scores = payload.get("scores") or []
            parsed_scores = []
            for item in raw_scores:
                entity_id = item.get("entity_id")
                score = float(item.get("score") or 0.0)
                if entity_id:
                    parsed_scores.append({
                        "entity_id": entity_id,
                        "score": max(0.0, min(1.0, score)),
                    })
            return parsed_scores
        except Exception as exc:
            logger.warning("LLM block linking failed for %s: %s", block.get("block_id"), exc)
            return []

    async def _build_global_entity(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        described_blocks: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], str]:
        default_global = {
            "id": f"img_global_{creative_id}",
            "scene_description": extracted_assets.overall_summary,
            "main_subject": (extracted_assets.objects[0].description if extracted_assets.objects else None),
            "scene_type": extracted_assets.marketing_angle or "creative",
            "mood": (extracted_assets.contexts[0].mood if extracted_assets.contexts else None),
            "visual_style": (extracted_assets.contexts[0].color_scheme if extracted_assets.contexts else None),
        }

        if not settings.google_api_key:
            return default_global, "fallback_assets"

        try:
            compact_blocks = [
                {
                    "id": b.get("block_id"),
                    "label": b.get("label"),
                    "description": b.get("description"),
                    "type": b.get("block_type"),
                }
                for b in described_blocks[:20]
            ]
            response = self._model.generate_content(
                GLOBAL_ENTITY_PROMPT.format(
                    summary=extracted_assets.overall_summary,
                    blocks_payload=json.dumps(compact_blocks, ensure_ascii=False),
                ),
                generation_config=genai.GenerationConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            payload = json.loads((response.text or "{}").strip())
            default_global.update({
                "scene_description": payload.get("scene_description") or default_global["scene_description"],
                "main_subject": payload.get("main_subject") or default_global["main_subject"],
                "scene_type": payload.get("scene_type") or default_global["scene_type"],
                "mood": payload.get("mood") or default_global["mood"],
                "visual_style": payload.get("visual_style") or default_global["visual_style"],
            })
            return default_global, "llm_global_entity"
        except Exception as exc:
            logger.warning("Global entity extraction failed for %s: %s", creative_id, exc)
            return default_global, "fallback_assets"

    def _token_overlap_score(self, left: str, right: str) -> float:
        left_tokens = {t for t in left.split() if len(t) > 2}
        right_tokens = {t for t in right.split() if len(t) > 2}
        if not left_tokens or not right_tokens:
            return 0.0
        intersection = len(left_tokens & right_tokens)
        union = len(left_tokens | right_tokens)
        return intersection / union if union else 0.0

    def _find_relation_evidence(
        self,
        source_label: str,
        target_label: str,
        described_blocks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        source_norm = source_label.lower().strip()
        target_norm = target_label.lower().strip()
        for block in described_blocks:
            block_text = f"{block.get('label', '')} {block.get('description', '')}".lower()
            if source_norm in block_text or target_norm in block_text:
                return {
                    "block_id": block.get("block_id"),
                    "source_ref": block.get("source_ref"),
                }
        return {}

    def _find_best_entity_by_label(
        self,
        label: str,
        entities: List[ImageEntity],
    ) -> Optional[ImageEntity]:
        label = label.strip().lower()
        if not label:
            return None

        best: Optional[ImageEntity] = None
        best_score = 0.0
        for entity in entities:
            score = SequenceMatcher(None, label, entity.label.lower()).ratio()
            if score > best_score:
                best = entity
                best_score = score
        return best if best_score >= 0.6 else None


_img2graph_builder: Optional[Img2GraphBuilder] = None


def get_img2graph_builder() -> Img2GraphBuilder:
    """Get singleton Img2Graph builder."""
    global _img2graph_builder
    if _img2graph_builder is None:
        _img2graph_builder = Img2GraphBuilder()
    return _img2graph_builder
