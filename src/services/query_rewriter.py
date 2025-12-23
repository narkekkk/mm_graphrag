"""
Query Rewriter Service for query decomposition and normalization.

Splits complex questions into sub-questions, normalizes terms
to schema vocabulary, and provides suggestions for better queries.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.services.question_analyzer import QuestionAnalysis, QuestionIntent

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


@dataclass
class SubQuestion:
    """A decomposed sub-question."""
    question: str
    purpose: str  # Why this sub-question is needed
    dependencies: List[int] = field(default_factory=list)  # Indices of dependent sub-questions
    priority: int = 1  # 1=high, 2=medium, 3=low


@dataclass
class TermMapping:
    """Mapping from user term to schema term."""
    original: str
    normalized: str
    confidence: float
    alternatives: List[str] = field(default_factory=list)


@dataclass
class RewrittenQuery:
    """Result of query rewriting."""
    original_question: str
    rewritten_question: str

    # Sub-questions for complex queries
    sub_questions: List[SubQuestion] = field(default_factory=list)

    # Term normalizations
    term_mappings: List[TermMapping] = field(default_factory=list)

    # Suggestions
    suggestions: List[str] = field(default_factory=list)
    clarification_needed: bool = False
    clarification_questions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_question": self.original_question,
            "rewritten_question": self.rewritten_question,
            "sub_questions": [
                {"question": sq.question, "purpose": sq.purpose}
                for sq in self.sub_questions
            ],
            "term_mappings": [
                {"original": tm.original, "normalized": tm.normalized}
                for tm in self.term_mappings
            ],
            "suggestions": self.suggestions,
            "clarification_needed": self.clarification_needed,
            "clarification_questions": self.clarification_questions,
        }


QUERY_REWRITE_PROMPT = """You are helping rewrite and decompose questions about advertising creatives for a knowledge graph system.

## Original Question:
{question}

## Question Analysis:
- Intent: {intent}
- Is Global: {is_global}
- Entities: {entities}

## Available Schema Terms (use these exact terms):
Hook Types: question, statement, shock, curiosity, problem, benefit, social_proof, urgency
Emotions: joy, trust, fear, surprise, sadness, disgust, anger, anticipation, fomo, curiosity, desire, belonging
Speaker Roles: presenter, user, expert, influencer, celebrity
Object Categories: smartphone, laptop, cosmetics, food, beverage, clothing, furniture, vehicle
CTA Types: button, verbal, text_overlay, end_card
Visual Styles: minimal, professional, casual, dramatic, playful, luxury
Camera Angles: close_up, medium, wide, aerial, low_angle

## Tasks:
1. Rewrite the question using standard schema terms
2. If complex, decompose into simpler sub-questions
3. Map any informal terms to schema vocabulary
4. Suggest improvements if the question is unclear

Return JSON:
{{
  "rewritten_question": "Question using schema terms",
  "sub_questions": [
    {{"question": "Sub-question 1", "purpose": "Why needed", "priority": 1}}
  ],
  "term_mappings": [
    {{"original": "user term", "normalized": "schema term", "confidence": 0.9, "alternatives": []}}
  ],
  "suggestions": ["List of suggestions to improve the query"],
  "clarification_needed": true/false,
  "clarification_questions": ["Questions to ask user if clarification needed"]
}}

Return ONLY valid JSON."""


class QueryRewriter:
    """
    Rewrites and decomposes queries for better processing.

    Key features:
    - Splits complex questions into sub-questions
    - Normalizes terms to schema vocabulary
    - Provides suggestions for unclear queries
    - Detects when clarification is needed
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
    ):
        self._model = genai.GenerativeModel(model_name or settings.normalizer_model)

        # Build vocabulary mapping for quick lookups
        self._vocabulary = self._build_vocabulary()

    def _build_vocabulary(self) -> Dict[str, List[str]]:
        """Build vocabulary mapping from common terms to schema terms."""
        return {
            # Hook type mappings
            "question": ["asking", "query", "interrogative", "?"],
            "statement": ["declaration", "claim", "assertion"],
            "shock": ["shocking", "surprising", "startling", "jaw-dropping"],
            "curiosity": ["intriguing", "mysterious", "puzzling"],
            "problem": ["issue", "challenge", "pain point", "struggle"],
            "benefit": ["advantage", "value", "perk", "gain"],
            "social_proof": ["testimonial", "review", "endorsement", "proof"],
            "urgency": ["urgent", "limited time", "hurry", "now", "scarcity"],

            # Emotion mappings
            "joy": ["happy", "happiness", "joyful", "cheerful", "positive"],
            "fear": ["scared", "afraid", "worried", "anxious", "fearful"],
            "trust": ["trustworthy", "reliable", "credible", "confident"],
            "surprise": ["surprised", "unexpected", "amazing", "wow"],
            "fomo": ["missing out", "fear of missing", "limited", "exclusive"],

            # Speaker role mappings
            "presenter": ["host", "narrator", "announcer", "spokesperson"],
            "expert": ["specialist", "professional", "authority", "doctor"],
            "influencer": ["creator", "social media", "blogger", "youtuber"],
            "user": ["customer", "testimonial giver", "real person"],

            # Visual style mappings
            "minimal": ["minimalist", "clean", "simple", "sparse"],
            "professional": ["corporate", "business", "polished"],
            "dramatic": ["cinematic", "epic", "bold", "intense"],
            "luxury": ["premium", "high-end", "elegant", "sophisticated"],
        }

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def rewrite(
        self,
        question: str,
        analysis: Optional[QuestionAnalysis] = None,
    ) -> RewrittenQuery:
        """
        Rewrite and potentially decompose a question.

        Args:
            question: Original question
            analysis: Optional pre-computed question analysis

        Returns:
            RewrittenQuery with normalized question and sub-questions
        """
        logger.info(f"Rewriting query: {question[:50]}...")

        # Extract info from analysis if provided
        intent = analysis.intent.value if analysis else "analyze"
        is_global = analysis.is_global if analysis else False
        entities = [e.text for e in analysis.entities] if analysis else []

        prompt = QUERY_REWRITE_PROMPT.format(
            question=question,
            intent=intent,
            is_global=is_global,
            entities=entities,
        )

        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        result = self._parse_response(response.text, question)

        # Add any quick normalizations we can do locally
        result = self._add_local_normalizations(result)

        logger.info(
            f"Query rewritten: {len(result.sub_questions)} sub-questions, "
            f"{len(result.term_mappings)} term mappings"
        )

        return result

    def _parse_response(self, response_text: str, question: str) -> RewrittenQuery:
        """Parse LLM response into RewrittenQuery."""
        try:
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]

            result = json.loads(text.strip())

            # Parse sub-questions
            sub_questions = []
            for sq in result.get("sub_questions", []):
                sub_questions.append(SubQuestion(
                    question=sq.get("question", ""),
                    purpose=sq.get("purpose", ""),
                    priority=sq.get("priority", 1),
                ))

            # Parse term mappings
            term_mappings = []
            for tm in result.get("term_mappings", []):
                term_mappings.append(TermMapping(
                    original=tm.get("original", ""),
                    normalized=tm.get("normalized", ""),
                    confidence=float(tm.get("confidence", 0.8)),
                    alternatives=tm.get("alternatives", []),
                ))

            return RewrittenQuery(
                original_question=question,
                rewritten_question=result.get("rewritten_question", question),
                sub_questions=sub_questions,
                term_mappings=term_mappings,
                suggestions=result.get("suggestions", []),
                clarification_needed=result.get("clarification_needed", False),
                clarification_questions=result.get("clarification_questions", []),
            )

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse query rewrite response: {e}")
            return RewrittenQuery(
                original_question=question,
                rewritten_question=question,
            )

    def _add_local_normalizations(self, result: RewrittenQuery) -> RewrittenQuery:
        """Add any obvious normalizations based on vocabulary."""
        question_lower = result.rewritten_question.lower()

        for schema_term, aliases in self._vocabulary.items():
            for alias in aliases:
                if alias.lower() in question_lower:
                    # Check if we already have this mapping
                    already_mapped = any(
                        tm.original.lower() == alias.lower()
                        for tm in result.term_mappings
                    )
                    if not already_mapped:
                        result.term_mappings.append(TermMapping(
                            original=alias,
                            normalized=schema_term,
                            confidence=0.85,
                        ))

        return result

    def normalize_term(self, term: str) -> Tuple[str, float]:
        """
        Normalize a single term to schema vocabulary.

        Args:
            term: User term to normalize

        Returns:
            Tuple of (normalized_term, confidence)
        """
        term_lower = term.lower().strip()

        # Direct match check
        for schema_term, aliases in self._vocabulary.items():
            if term_lower == schema_term:
                return schema_term, 1.0
            for alias in aliases:
                if term_lower == alias.lower():
                    return schema_term, 0.9

        # Partial match check
        for schema_term, aliases in self._vocabulary.items():
            if term_lower in schema_term or schema_term in term_lower:
                return schema_term, 0.7
            for alias in aliases:
                if term_lower in alias.lower() or alias.lower() in term_lower:
                    return schema_term, 0.6

        # No match found
        return term, 0.0

    async def suggest_improvements(
        self,
        question: str,
        coverage_issues: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Generate suggestions for improving a query.

        Args:
            question: Original question
            coverage_issues: Known schema coverage issues

        Returns:
            List of improvement suggestions
        """
        suggestions = []

        # Length-based suggestions
        if len(question.split()) < 3:
            suggestions.append(
                "Your question is quite short. Consider adding more context "
                "about what specific aspect you want to analyze."
            )

        if len(question.split()) > 30:
            suggestions.append(
                "Your question is quite long. Consider breaking it into "
                "multiple focused questions for better results."
            )

        # Coverage-based suggestions
        if coverage_issues:
            for issue in coverage_issues:
                suggestions.append(
                    f"The system may not have data for '{issue}'. "
                    f"Consider rephrasing or focusing on available attributes."
                )

        # Vagueness detection
        vague_words = ["thing", "stuff", "something", "whatever", "good", "bad"]
        for vague in vague_words:
            if vague in question.lower():
                suggestions.append(
                    f"The term '{vague}' is vague. Try using specific terms like "
                    f"'hook type', 'emotion', 'CTA', or 'visual style'."
                )
                break

        return suggestions

    def split_complex_question(
        self,
        question: str,
    ) -> List[SubQuestion]:
        """
        Split a complex question into simpler sub-questions (rule-based fallback).

        Args:
            question: Complex question to split

        Returns:
            List of SubQuestion objects
        """
        sub_questions = []

        # Check for "and" connections
        if " and " in question.lower():
            parts = question.lower().split(" and ")
            for i, part in enumerate(parts):
                sub_questions.append(SubQuestion(
                    question=part.strip().capitalize() + "?",
                    purpose=f"Part {i+1} of compound question",
                    priority=1,
                ))

        # Check for multiple question marks
        elif question.count("?") > 1:
            parts = question.split("?")
            for i, part in enumerate(parts):
                if part.strip():
                    sub_questions.append(SubQuestion(
                        question=part.strip() + "?",
                        purpose=f"Question {i+1}",
                        priority=i + 1,
                    ))

        # Check for comparison patterns
        elif any(comp in question.lower() for comp in ["vs", "versus", "compare", "difference"]):
            sub_questions.append(SubQuestion(
                question=f"What are the characteristics of the first item in: {question}",
                purpose="Analyze first comparison target",
                priority=1,
            ))
            sub_questions.append(SubQuestion(
                question=f"What are the characteristics of the second item in: {question}",
                purpose="Analyze second comparison target",
                priority=1,
            ))
            sub_questions.append(SubQuestion(
                question="What are the key differences between these items?",
                purpose="Compare and contrast",
                priority=2,
                dependencies=[0, 1],
            ))

        return sub_questions


# Singleton instance
_query_rewriter: Optional[QueryRewriter] = None


def get_query_rewriter() -> QueryRewriter:
    """Get the query rewriter singleton."""
    global _query_rewriter
    if _query_rewriter is None:
        _query_rewriter = QueryRewriter()
    return _query_rewriter
