"""
Question Analyzer Service for intent and entity extraction.

Analyzes user questions to determine intent, extract entities,
and check schema coverage before query execution.
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


class QuestionIntent(str, Enum):
    """Types of question intents."""
    COUNT = "count"           # "How many creatives use X?"
    COMPARE = "compare"       # "Compare A vs B"
    EXPLAIN = "explain"       # "Why does X work?"
    FIND = "find"            # "Find creatives with X"
    TREND = "trend"          # "What are the trends in X?"
    LIST = "list"            # "List all X"
    DESCRIBE = "describe"    # "Describe/What is X?"
    ANALYZE = "analyze"      # "Analyze X"
    RECOMMEND = "recommend"  # "What should we do about X?"


class TemporalScope(str, Enum):
    """Temporal scope of the question."""
    CURRENT = "current"      # Now, recent
    HISTORICAL = "historical" # Past, last month
    FUTURE = "future"        # Predictions
    ALL_TIME = "all_time"    # No time constraint


@dataclass
class ExtractedEntity:
    """An entity extracted from the question."""
    text: str
    entity_type: str
    normalized: Optional[str] = None
    confidence: float = 1.0


@dataclass
class CoverageResult:
    """Result of schema coverage check."""
    can_answer: bool
    covered_fields: List[str]
    missing_fields: List[str]
    suggestions: List[str]
    coverage_percentage: float


@dataclass
class QuestionAnalysis:
    """Complete analysis of a question."""
    original_question: str
    intent: QuestionIntent
    intent_confidence: float

    # Extracted entities
    entities: List[ExtractedEntity] = field(default_factory=list)

    # Temporal information
    temporal_scope: TemporalScope = TemporalScope.ALL_TIME
    time_references: List[str] = field(default_factory=list)

    # Schema coverage
    required_fields: List[str] = field(default_factory=list)
    schema_coverage: Optional[CoverageResult] = None

    # Question characteristics
    is_global: bool = False         # About trends/patterns across many
    is_specific: bool = False       # About specific creative/entity
    requires_comparison: bool = False
    requires_aggregation: bool = False

    # Additional context
    keywords: List[str] = field(default_factory=list)
    suggested_sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_question": self.original_question,
            "intent": self.intent.value,
            "intent_confidence": self.intent_confidence,
            "entities": [
                {"text": e.text, "type": e.entity_type, "normalized": e.normalized}
                for e in self.entities
            ],
            "temporal_scope": self.temporal_scope.value,
            "is_global": self.is_global,
            "is_specific": self.is_specific,
            "requires_comparison": self.requires_comparison,
            "keywords": self.keywords,
            "suggested_sources": self.suggested_sources,
        }


QUESTION_ANALYSIS_PROMPT = """Analyze this question about advertising creatives and extract structured information.

## Question:
{question}

## Available Schema Fields:
- Hook types: question, statement, shock, curiosity, problem, benefit, social_proof, urgency
- Emotions: joy, trust, fear, surprise, sadness, disgust, anger, anticipation, fomo, curiosity
- Speakers: gender, age_range, role (presenter, user, expert, influencer)
- Objects: type, brand, category, material
- CTAs: type, urgency_level, text_content
- Visual: camera_angle, lighting, color_scheme, visual_style
- Scenarios: narrative_type, setting, problem_solution

## Return a JSON object:
{{
  "intent": "count|compare|explain|find|trend|list|describe|analyze|recommend",
  "intent_confidence": 0.0-1.0,
  "entities": [
    {{"text": "extracted text", "type": "hook|emotion|speaker|object|cta|competitor|creative", "normalized": "normalized_form"}}
  ],
  "temporal_scope": "current|historical|future|all_time",
  "time_references": ["any specific time mentions"],
  "is_global": true/false,
  "is_specific": true/false,
  "requires_comparison": true/false,
  "requires_aggregation": true/false,
  "required_fields": ["list of schema fields needed to answer"],
  "keywords": ["important keywords from question"],
  "suggested_sources": ["global_communities|local_graph|path_reasoning|cross_modal"]
}}

Return ONLY valid JSON."""


# Schema fields available in the knowledge graph
AVAILABLE_SCHEMA_FIELDS = {
    # Hook fields
    "hook_type", "hook_description", "hook_text", "hook_confidence",

    # Speaker fields
    "speaker_gender", "speaker_age_range", "speaker_role", "speaker_appearance",
    "speaker_ethnicity", "speaker_skin_tone", "speaker_body_type",
    "speaker_clothing", "speaker_hair",

    # Object fields
    "object_type", "object_brand", "object_category", "object_material",
    "object_color", "object_size",

    # Emotion fields
    "primary_emotion", "emotion_intensity", "secondary_emotions",

    # CTA fields
    "cta_type", "cta_text", "cta_urgency",

    # Visual/Context fields
    "location_type", "lighting", "color_scheme", "camera_angle",
    "camera_movement", "visual_style", "dominant_colors",

    # Scenario fields
    "narrative_type", "setting", "problem_solution",

    # Cross-modal
    "cross_modal_links", "visual_text_alignment",

    # Competitor
    "competitor_name", "competitor_patterns",

    # Creative metadata
    "creative_id", "media_type", "file_name",
}


class QuestionAnalyzer:
    """
    Analyzes questions for intent, entities, and answerability.

    Key features:
    - Intent classification (count, compare, explain, find, trend, etc.)
    - Entity extraction (competitors, products, attributes)
    - Temporal detection (now, last month, etc.)
    - Schema coverage check (can we answer this question?)
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
    ):
        self._model = genai.GenerativeModel(model_name or settings.normalizer_model)

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def analyze(self, question: str) -> QuestionAnalysis:
        """
        Analyze a question for intent, entities, and answerability.

        Args:
            question: The user's question

        Returns:
            QuestionAnalysis with extracted information
        """
        logger.info(f"Analyzing question: {question[:50]}...")

        prompt = QUESTION_ANALYSIS_PROMPT.format(question=question)

        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        analysis = self._parse_response(response.text, question)

        # Check schema coverage
        analysis.schema_coverage = self.check_schema_coverage(
            analysis.required_fields
        )

        logger.info(
            f"Question analysis: intent={analysis.intent.value}, "
            f"entities={len(analysis.entities)}, global={analysis.is_global}"
        )

        return analysis

    def _parse_response(self, response_text: str, question: str) -> QuestionAnalysis:
        """Parse LLM response into QuestionAnalysis."""
        try:
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]

            result = json.loads(text.strip())

            # Map intent string to enum
            intent_str = result.get("intent", "analyze").lower()
            try:
                intent = QuestionIntent(intent_str)
            except ValueError:
                intent = QuestionIntent.ANALYZE

            # Map temporal scope
            temporal_str = result.get("temporal_scope", "all_time").lower()
            try:
                temporal = TemporalScope(temporal_str)
            except ValueError:
                temporal = TemporalScope.ALL_TIME

            # Parse entities
            entities = []
            for e in result.get("entities", []):
                entities.append(ExtractedEntity(
                    text=e.get("text", ""),
                    entity_type=e.get("type", "unknown"),
                    normalized=e.get("normalized"),
                ))

            return QuestionAnalysis(
                original_question=question,
                intent=intent,
                intent_confidence=float(result.get("intent_confidence", 0.7)),
                entities=entities,
                temporal_scope=temporal,
                time_references=result.get("time_references", []),
                required_fields=result.get("required_fields", []),
                is_global=result.get("is_global", False),
                is_specific=result.get("is_specific", False),
                requires_comparison=result.get("requires_comparison", False),
                requires_aggregation=result.get("requires_aggregation", False),
                keywords=result.get("keywords", []),
                suggested_sources=result.get("suggested_sources", []),
            )

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse question analysis: {e}")
            return self._fallback_analysis(question)

    def _fallback_analysis(self, question: str) -> QuestionAnalysis:
        """Create fallback analysis when LLM parsing fails."""
        question_lower = question.lower()

        # Simple rule-based intent detection
        if any(w in question_lower for w in ["how many", "count", "number of"]):
            intent = QuestionIntent.COUNT
        elif any(w in question_lower for w in ["compare", "vs", "versus", "difference"]):
            intent = QuestionIntent.COMPARE
        elif any(w in question_lower for w in ["why", "explain", "reason"]):
            intent = QuestionIntent.EXPLAIN
        elif any(w in question_lower for w in ["find", "show me", "search"]):
            intent = QuestionIntent.FIND
        elif any(w in question_lower for w in ["trend", "trending", "popular"]):
            intent = QuestionIntent.TREND
        elif any(w in question_lower for w in ["list", "all"]):
            intent = QuestionIntent.LIST
        else:
            intent = QuestionIntent.ANALYZE

        # Detect global vs specific
        is_global = any(w in question_lower for w in [
            "trend", "pattern", "industry", "most", "common", "popular"
        ])
        is_specific = any(w in question_lower for w in [
            "this", "that", "specific", "particular"
        ])

        return QuestionAnalysis(
            original_question=question,
            intent=intent,
            intent_confidence=0.5,
            is_global=is_global,
            is_specific=is_specific,
            keywords=question.lower().split()[:10],
        )

    def check_schema_coverage(
        self,
        required_fields: List[str],
    ) -> CoverageResult:
        """
        Check if required fields exist in the schema.

        Args:
            required_fields: List of fields needed to answer the question

        Returns:
            CoverageResult with coverage information
        """
        if not required_fields:
            return CoverageResult(
                can_answer=True,
                covered_fields=[],
                missing_fields=[],
                suggestions=[],
                coverage_percentage=1.0,
            )

        covered = []
        missing = []

        for field in required_fields:
            # Normalize field name
            normalized = field.lower().replace(" ", "_")

            if normalized in AVAILABLE_SCHEMA_FIELDS:
                covered.append(field)
            else:
                # Check for partial matches
                partial_match = any(
                    normalized in schema_field or schema_field in normalized
                    for schema_field in AVAILABLE_SCHEMA_FIELDS
                )
                if partial_match:
                    covered.append(field)
                else:
                    missing.append(field)

        coverage = len(covered) / len(required_fields) if required_fields else 1.0

        # Generate suggestions for missing fields
        suggestions = []
        for field in missing:
            suggestion = self._suggest_alternative(field)
            if suggestion:
                suggestions.append(f"Instead of '{field}', try querying '{suggestion}'")

        return CoverageResult(
            can_answer=coverage >= 0.5,  # Can answer if at least 50% covered
            covered_fields=covered,
            missing_fields=missing,
            suggestions=suggestions,
            coverage_percentage=coverage,
        )

    def _suggest_alternative(self, missing_field: str) -> Optional[str]:
        """Suggest alternative field for a missing field."""
        alternatives = {
            "revenue": "We don't have revenue data. Try analyzing CTA effectiveness instead.",
            "conversion": "No conversion data available. Check CTA patterns.",
            "performance": "No performance metrics. Analyze engagement patterns instead.",
            "views": "No view counts. Focus on creative elements.",
            "engagement": "No engagement metrics. Analyze emotional appeals.",
        }

        for keyword, suggestion in alternatives.items():
            if keyword in missing_field.lower():
                return suggestion

        return None

    async def get_search_strategy(
        self,
        analysis: QuestionAnalysis,
    ) -> Dict[str, Any]:
        """
        Determine optimal search strategy based on question analysis.

        Returns strategy recommendations for the query pipeline.
        """
        strategy = {
            "search_mode": "hybrid",  # Default
            "use_global": True,
            "use_local": True,
            "use_paths": True,
            "use_cross_modal": False,
            "max_results": 20,
        }

        # Adjust based on analysis
        if analysis.is_global and not analysis.is_specific:
            strategy["search_mode"] = "global"
            strategy["use_local"] = False
            strategy["max_results"] = 50

        elif analysis.is_specific and not analysis.is_global:
            strategy["search_mode"] = "local"
            strategy["use_global"] = False
            strategy["max_results"] = 10

        # Intent-based adjustments
        if analysis.intent == QuestionIntent.TREND:
            strategy["search_mode"] = "global"
            strategy["use_global"] = True
            strategy["max_results"] = 50

        elif analysis.intent == QuestionIntent.COMPARE:
            strategy["use_paths"] = True
            strategy["max_results"] = 30

        elif analysis.intent == QuestionIntent.COUNT:
            strategy["max_results"] = 100  # Need more for counting

        # Check if cross-modal is needed
        if any(kw in analysis.keywords for kw in ["visual", "image", "scene", "video"]):
            strategy["use_cross_modal"] = True

        return strategy


# Singleton instance
_question_analyzer: Optional[QuestionAnalyzer] = None


def get_question_analyzer() -> QuestionAnalyzer:
    """Get the question analyzer singleton."""
    global _question_analyzer
    if _question_analyzer is None:
        _question_analyzer = QuestionAnalyzer()
    return _question_analyzer
