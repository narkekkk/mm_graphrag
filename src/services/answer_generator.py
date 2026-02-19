"""
Grounded Answer Generator Service.

Generates answers strictly grounded in the provided context,
with citation injection and confidence scoring.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.services.context_aggregator import AggregatedContext, get_context_aggregator

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


@dataclass
class GroundedAnswer:
    """An answer grounded in provided context."""
    question: str
    answer: str
    confidence: float
    citations: List[Dict[str, Any]] = field(default_factory=list)
    sources_used: List[str] = field(default_factory=list)
    grounding_score: float = 0.0
    is_complete: bool = True
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence": self.confidence,
            "citations": self.citations,
            "sources_used": self.sources_used,
            "grounding_score": self.grounding_score,
            "is_complete": self.is_complete,
            "limitations": self.limitations,
        }


GROUNDED_ANSWER_PROMPT = """You are a marketing analyst answering questions about advertising creatives. You MUST base your answer ONLY on the provided context data.

## Critical Instructions:
1. ONLY use information from the provided context
2. If the context doesn't contain enough information, say "I don't have enough data to fully answer this"
3. Cite specific sources using [Source: X] format
4. Be specific and actionable
5. Never make up or infer information not in the context
6. When the question asks "in which creatives" or similar, list ALL matching creatives with their IDs and file names from the context. Do NOT limit to just one example.

## User Question:
{question}

## Available Context:
{context}

## Your Task:
1. Answer the question using ONLY the provided context
2. Include citations like [Source: community_1], [Source: path_3], [Source: creative_xyz]
3. If data is insufficient, acknowledge limitations
4. Provide confidence level (high/medium/low) based on data support

Return a JSON object:
{{
  "answer": "Your grounded answer with [Source: X] citations",
  "confidence": "high|medium|low",
  "citations_used": ["list of sources cited"],
  "is_complete": true/false,
  "limitations": ["list any data limitations or gaps"]
}}

Return ONLY valid JSON."""


class GroundedAnswerGenerator:
    """
    Generates answers strictly grounded in provided context.

    Key features:
    - Strict grounding: only uses provided context
    - Citation injection for source tracking
    - Confidence scoring based on data coverage
    - "I don't know" detection for insufficient data
    - Hallucination prevention
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        min_confidence_threshold: float = 0.3,
    ):
        self._model = genai.GenerativeModel(model_name or settings.normalizer_model)
        self._temperature = temperature
        self._min_confidence = min_confidence_threshold
        self._aggregator = get_context_aggregator()

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def generate(
        self,
        question: str,
        context: AggregatedContext,
    ) -> GroundedAnswer:
        """
        Generate an answer strictly grounded in the provided context.

        Args:
            question: The user's question
            context: Aggregated context from all sources

        Returns:
            GroundedAnswer with citations and confidence
        """
        logger.info(f"Generating grounded answer for: {question[:50]}...")

        # Check if we have any context
        if not self._has_sufficient_context(context):
            return self._create_insufficient_data_response(question, context)

        # Format context for LLM
        formatted_context = self._aggregator.format_for_llm(context)

        # Generate answer
        prompt = GROUNDED_ANSWER_PROMPT.format(
            question=question,
            context=formatted_context,
        )

        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=self._temperature,
                response_mime_type="application/json",
            ),
        )

        # Parse response
        result = self._parse_response(response.text, question, context)

        # Validate grounding
        result.grounding_score = self.validate_grounding(result.answer, context)

        logger.info(
            f"Generated answer with confidence: {result.confidence}, "
            f"grounding: {result.grounding_score:.2f}"
        )

        return result

    def _has_sufficient_context(self, context: AggregatedContext) -> bool:
        """Check if we have sufficient context to answer."""
        has_global = bool(context.global_summaries)
        has_local = bool(context.local_nodes)
        has_paths = bool(context.path_insights)
        has_cross_modal = bool(context.cross_modal_connections)

        # Need at least one substantial source
        return has_global or has_local or has_paths or has_cross_modal

    def _create_insufficient_data_response(
        self,
        question: str,
        context: AggregatedContext,
    ) -> GroundedAnswer:
        """Create response when we don't have enough data."""
        return GroundedAnswer(
            question=question,
            answer=(
                "I don't have enough data in the knowledge graph to answer this question. "
                "The system may need more creatives analyzed, or the question may be about "
                "topics not yet covered in the data."
            ),
            confidence=0.0,
            citations=[],
            sources_used=context.sources_used,
            grounding_score=0.0,
            is_complete=False,
            limitations=[
                "Insufficient data in knowledge graph",
                f"Sources checked: {', '.join(context.sources_used) if context.sources_used else 'none'}",
            ],
        )

    def _parse_response(
        self,
        response_text: str,
        question: str,
        context: AggregatedContext,
    ) -> GroundedAnswer:
        """Parse LLM response into GroundedAnswer."""
        try:
            # Clean and parse JSON
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]

            result = json.loads(text.strip())

            # Map confidence string to float
            confidence_map = {"high": 0.85, "medium": 0.6, "low": 0.35}
            confidence_str = result.get("confidence", "medium")
            confidence = confidence_map.get(confidence_str.lower(), 0.5)

            # Extract citations from answer text
            citations = self._extract_citations(result.get("answer", ""))

            return GroundedAnswer(
                question=question,
                answer=result.get("answer", "Unable to generate answer."),
                confidence=confidence,
                citations=citations,
                sources_used=context.sources_used,
                grounding_score=0.0,  # Will be calculated separately
                is_complete=result.get("is_complete", True),
                limitations=result.get("limitations", []),
            )

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse grounded answer response: {e}")
            # Return fallback response
            return GroundedAnswer(
                question=question,
                answer=response_text[:1000] if response_text else "Failed to generate answer.",
                confidence=0.4,
                citations=[],
                sources_used=context.sources_used,
                is_complete=False,
                limitations=["Response parsing failed"],
            )

    def _extract_citations(self, answer: str) -> List[Dict[str, Any]]:
        """Extract citations from answer text."""
        citations = []

        # Find all [Source: X] patterns
        pattern = r'\[Source:\s*([^\]]+)\]'
        matches = re.findall(pattern, answer)

        for i, match in enumerate(matches):
            citations.append({
                "index": i + 1,
                "source": match.strip(),
                "type": self._infer_citation_type(match),
            })

        return citations

    def _infer_citation_type(self, source: str) -> str:
        """Infer the type of citation from source string."""
        source_lower = source.lower()

        if "community" in source_lower:
            return "global_community"
        elif "path" in source_lower:
            return "reasoning_path"
        elif "creative" in source_lower:
            return "local_creative"
        elif "cross" in source_lower or "visual" in source_lower:
            return "cross_modal"
        else:
            return "general"

    def validate_grounding(
        self,
        answer: str,
        context: AggregatedContext,
    ) -> float:
        """
        Validate that the answer is grounded in the context.

        Returns a score between 0 and 1 indicating how well
        the answer is supported by the context.
        """
        if not answer or not context:
            return 0.0

        score = 0.0
        checks = 0

        # Check 1: Citations present
        citations = self._extract_citations(answer)
        if citations:
            score += 0.3
        checks += 1

        # Check 2: Answer mentions data from context
        answer_lower = answer.lower()

        # Check for global pattern mentions
        if context.dominant_patterns:
            for pattern in context.dominant_patterns[:5]:
                if pattern.lower() in answer_lower:
                    score += 0.1
                    break
        checks += 1

        # Check 3: Length/detail appropriate to context
        context_size = (
            len(context.global_summaries) +
            len(context.local_nodes) +
            len(context.path_insights)
        )
        answer_length = len(answer.split())

        # Answer should be proportional to context
        if context_size > 10 and answer_length > 50:
            score += 0.2
        elif context_size > 5 and answer_length > 30:
            score += 0.15
        elif answer_length > 20:
            score += 0.1
        checks += 1

        # Check 4: Acknowledgment of limitations if data is sparse
        if context.coverage_score < 0.5:
            if "limited" in answer_lower or "don't have" in answer_lower or "insufficient" in answer_lower:
                score += 0.2
        else:
            score += 0.1  # Bonus for having good coverage
        checks += 1

        # Check 5: No obvious hallucination markers
        hallucination_markers = [
            "typically", "usually", "in general",
            "studies show", "research indicates",
            "it's common knowledge"
        ]
        has_hallucination_risk = any(
            marker in answer_lower for marker in hallucination_markers
        )
        if not has_hallucination_risk:
            score += 0.1
        checks += 1

        # Normalize score
        max_score = 0.3 + 0.1 + 0.2 + 0.2 + 0.1  # Sum of all possible points
        return min(1.0, score / max_score)

    async def generate_with_fallback(
        self,
        question: str,
        context: AggregatedContext,
    ) -> GroundedAnswer:
        """
        Generate answer with fallback for error handling.

        This wraps generate() with additional error handling.
        """
        try:
            return await self.generate(question, context)
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            return GroundedAnswer(
                question=question,
                answer=(
                    "I encountered an error while generating the answer. "
                    "Please try again or rephrase your question."
                ),
                confidence=0.0,
                citations=[],
                sources_used=context.sources_used if context else [],
                grounding_score=0.0,
                is_complete=False,
                limitations=[f"Generation error: {str(e)}"],
            )


# Singleton instance
_answer_generator: Optional[GroundedAnswerGenerator] = None


def get_answer_generator() -> GroundedAnswerGenerator:
    """Get the answer generator singleton."""
    global _answer_generator
    if _answer_generator is None:
        _answer_generator = GroundedAnswerGenerator()
    return _answer_generator
