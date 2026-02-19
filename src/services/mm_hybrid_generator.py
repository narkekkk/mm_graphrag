"""Paper-style hybrid generator (LLM + multimodal drafts + fusion)."""

import json
import base64
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import google.generativeai as genai
import structlog

from src.core.config import get_settings
from src.services.answer_generator import GroundedAnswer, get_answer_generator
from src.services.context_aggregator import AggregatedContext

settings = get_settings()
logger = structlog.get_logger()

genai.configure(api_key=settings.google_api_key)


@dataclass
class HybridGenerationArtifacts:
    """Debug artifacts for the 5-step hybrid generation."""

    text_draft: str
    multimodal_draft_1: str
    multimodal_draft_2: str
    fused_multimodal: str
    integrated_answer: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text_draft": self.text_draft,
            "multimodal_draft_1": self.multimodal_draft_1,
            "multimodal_draft_2": self.multimodal_draft_2,
            "fused_multimodal": self.fused_multimodal,
            "integrated_answer": self.integrated_answer,
        }


class MMHybridGenerator:
    """Implements paper-like 5-step generation for creative analytics."""

    def __init__(self, model_name: Optional[str] = None):
        self._model = genai.GenerativeModel(model_name or settings.normalizer_model)
        self._fallback_generator = get_answer_generator()

    async def generate_paper_hybrid(
        self,
        question: str,
        context: AggregatedContext,
        multimodal_context: Optional[Dict[str, Any]] = None,
        media_inputs: Optional[List[Dict[str, Any]]] = None,
        evidence_summary: Optional[str] = None,
    ) -> tuple[GroundedAnswer, HybridGenerationArtifacts]:
        """
        1) Text-first answer.
        2) Two multimodal drafts.
        3) Fuse multimodal drafts.
        4) Integrate text + fused multimodal.
        5) Return grounded final answer.
        """
        # Step 1: text-first draft (fallback grounded generator)
        text_grounded = await self._fallback_generator.generate(question, context)
        text_draft = text_grounded.answer

        # Prepare compact multimodal context
        mm_context_str = self._format_multimodal_context(multimodal_context or {})
        evidence_summary = evidence_summary or self._build_evidence_summary(multimodal_context or {})

        # Step 2: multimodal drafts
        draft_prompt_1 = (
            f"Question: {question}\n"
            f"Context summary: {context.to_dict()}\n"
            f"Multimodal signals: {mm_context_str}\n"
            f"Evidence summary: {evidence_summary}\n"
            "Generate a concise multimodal answer draft with citations."
        )
        draft_prompt_2 = (
            f"Question: {question}\n"
            f"Text draft: {text_draft}\n"
            f"Multimodal signals: {mm_context_str}\n"
            f"Evidence summary: {evidence_summary}\n"
            "Generate an alternative multimodal answer draft prioritizing visual evidence."
        )

        multimodal_draft_1 = self._safe_generate_with_media(
            draft_prompt_1,
            media_inputs=media_inputs,
            temperature=0.2,
        )
        multimodal_draft_2 = self._safe_generate_with_media(
            draft_prompt_2,
            media_inputs=media_inputs,
            temperature=0.35,
        )

        # Step 3: fuse multimodal drafts
        fuse_prompt = (
            "Fuse these two multimodal drafts into one coherent answer.\n"
            f"Draft A:\n{multimodal_draft_1}\n\n"
            f"Draft B:\n{multimodal_draft_2}\n\n"
            "Return a single concise answer draft."
        )
        fused_multimodal = self._safe_generate(fuse_prompt, temperature=0.2)

        # Step 4: integrate text + multimodal
        integrate_prompt = (
            "Integrate the text draft and fused multimodal draft into final answer.\n"
            f"Question: {question}\n"
            f"Text draft:\n{text_draft}\n\n"
            f"Fused multimodal draft:\n{fused_multimodal}\n\n"
            "Return JSON: {\"answer\": \"...\", \"limitations\": [\"...\"]}"
        )
        integrated = self._safe_generate(integrate_prompt, temperature=0.15)
        integrated_answer = integrated
        limitations = text_grounded.limitations

        try:
            parsed = json.loads(integrated.strip("` \n"))
            integrated_answer = parsed.get("answer", integrated_answer)
            limitations = parsed.get("limitations", limitations)
        except Exception:
            pass

        citations = list(text_grounded.citations)
        citations.extend(self._extract_evidence_citations(multimodal_context or {}))
        seen_sources = set()
        deduped_citations = []
        for citation in citations:
            source = citation.get("source")
            if not source or source in seen_sources:
                continue
            seen_sources.add(source)
            deduped_citations.append(citation)

        confidence = text_grounded.confidence
        grounding_score = text_grounded.grounding_score
        if media_inputs:
            confidence = min(1.0, confidence + min(0.12, 0.02 * len(media_inputs)))
            grounding_score = min(1.0, grounding_score + 0.08)
        elif evidence_summary:
            confidence = min(1.0, confidence + 0.03)
            grounding_score = min(1.0, grounding_score + 0.03)
        else:
            limitations = list(limitations)
            limitations.append("No multimodal evidence available for this answer")

        # Step 5: final grounded response (reuse confidence/citations baseline)
        final_answer = GroundedAnswer(
            question=question,
            answer=integrated_answer,
            confidence=confidence,
            citations=deduped_citations,
            sources_used=text_grounded.sources_used,
            grounding_score=grounding_score,
            is_complete=text_grounded.is_complete,
            limitations=limitations,
        )

        artifacts = HybridGenerationArtifacts(
            text_draft=text_draft,
            multimodal_draft_1=multimodal_draft_1,
            multimodal_draft_2=multimodal_draft_2,
            fused_multimodal=fused_multimodal,
            integrated_answer=integrated_answer,
        )
        return final_answer, artifacts

    def _safe_generate(self, prompt: str, temperature: float = 0.2) -> str:
        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=1200,
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            logger.warning("MM hybrid generation step failed: %s", exc)
            return ""

    def _safe_generate_with_media(
        self,
        prompt: str,
        media_inputs: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
    ) -> str:
        if not media_inputs:
            return self._safe_generate(prompt, temperature=temperature)

        parts: List[Any] = [prompt]
        for media in media_inputs[:4]:
            mime_type = media.get("mime_type", "image/jpeg")
            data = media.get("data")
            if not data:
                continue
            if isinstance(data, str):
                try:
                    data = base64.b64decode(data)
                except Exception:
                    continue
            parts.append({"mime_type": mime_type, "data": data})

        if len(parts) == 1:
            return self._safe_generate(prompt, temperature=temperature)

        try:
            response = self._model.generate_content(
                parts,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=1200,
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            logger.warning("MM hybrid generation with media failed: %s", exc)
            return self._safe_generate(prompt, temperature=temperature)

    def _build_evidence_summary(self, multimodal_context: Dict[str, Any]) -> str:
        if not multimodal_context:
            return ""
        evidence_refs = multimodal_context.get("evidence_refs") or []
        global_entities = multimodal_context.get("global_entities") or []
        feature_blocks = multimodal_context.get("feature_blocks") or []
        return (
            f"feature_blocks={len(feature_blocks)}, "
            f"global_entities={len(global_entities)}, "
            f"evidence_refs={len(evidence_refs)}"
        )

    def _extract_evidence_citations(self, multimodal_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        citations: List[Dict[str, Any]] = []
        for idx, evidence in enumerate((multimodal_context.get("evidence_refs") or [])[:15], start=1):
            source = evidence.get("evidence_ref") or evidence.get("source_ref")
            block_id = evidence.get("block_id")
            target_id = evidence.get("target_id")
            if not source and block_id:
                source = f"feature_block:{block_id}"
            if not source:
                continue
            citations.append({
                "index": idx,
                "source": source,
                "type": "visual_evidence",
                "block_id": block_id,
                "target_id": target_id,
            })
        return citations

    def _format_multimodal_context(self, multimodal_context: Dict[str, Any]) -> str:
        if not multimodal_context:
            return "no multimodal context"
        try:
            return json.dumps(multimodal_context, default=str)[:4000]
        except Exception:
            return str(multimodal_context)[:4000]


_mm_hybrid_generator: Optional[MMHybridGenerator] = None


def get_mm_hybrid_generator() -> MMHybridGenerator:
    """Get singleton MM hybrid generator."""
    global _mm_hybrid_generator
    if _mm_hybrid_generator is None:
        _mm_hybrid_generator = MMHybridGenerator()
    return _mm_hybrid_generator
