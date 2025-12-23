"""
Path Interpreter Service for converting paths to insights.

Converts graph paths into natural language insights using
templates and LLM-based interpretation.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.services.path_retriever import Path, PathNode
from src.services.path_ranker import RankedPath

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


# Templates for common path patterns
PATH_TEMPLATES = {
    # Creative -> Hook -> Emotion
    ("Creative", "Hook", "Emotion"): (
        "The creative uses a {hook_type} hook ({hook_desc}) "
        "which evokes {emotion} ({emotion_desc})"
    ),

    # Creative -> Hook
    ("Creative", "Hook"): (
        "The creative starts with: {hook_desc}"
    ),

    # Creative -> Emotion
    ("Creative", "Emotion"): (
        "The creative evokes {emotion}: {emotion_desc}"
    ),

    # Creative -> CTA
    ("Creative", "CTA"): (
        "The creative ends with CTA: {cta_desc}"
    ),

    # Hook -> Emotion
    ("Hook", "Emotion"): (
        "The hook '{hook_desc}' evokes {emotion}"
    ),

    # SceneNode -> TextNode (cross-modal)
    ("SceneNode", "TextNode"): (
        "Visual element '{scene_label}' {link_type} text '{text_content}'"
    ),

    # Creative -> Speaker
    ("Creative", "Speaker"): (
        "Features speaker: {speaker_desc}"
    ),

    # Creative -> Object
    ("Creative", "Object"): (
        "Shows object: {object_desc}"
    ),
}


@dataclass
class PathInsight:
    """An insight derived from a path."""
    path: Path
    insight_text: str
    insight_type: str  # "pattern", "connection", "amplification", "comparison"
    confidence: float
    supporting_data: Dict[str, Any]


PATH_INTERPRETATION_PROMPT = """You are analyzing a path through a knowledge graph about advertising creatives. Convert this path into a clear, actionable insight.

## Path:
{path_string}

## Path Details:
{path_details}

## Context Question (if any):
{question}

## Task:
Generate a concise insight (1-2 sentences) that:
1. Explains what this path reveals about the advertising creative
2. Identifies the marketing significance
3. Uses natural language (avoid graph jargon)

Return a JSON object:
{{
  "insight": "The clear insight text",
  "insight_type": "pattern|connection|amplification|comparison",
  "key_finding": "One key takeaway",
  "marketing_relevance": "high|medium|low"
}}"""


class PathInterpreter:
    """
    Converts paths to human-readable insights.

    Key features:
    - Template-based interpretation for common patterns
    - LLM-based interpretation for complex paths
    - Caching of interpretations
    - Batch processing support
    """

    def __init__(
        self,
        use_templates: bool = True,
        use_llm_fallback: bool = True,
    ):
        self._use_templates = use_templates
        self._use_llm = use_llm_fallback
        self._model = genai.GenerativeModel(settings.normalizer_model)
        self._cache: Dict[str, PathInsight] = {}

    async def interpret_path(
        self,
        path: Path,
        question: Optional[str] = None,
        use_cache: bool = True,
    ) -> PathInsight:
        """
        Convert a single path to an insight.

        Args:
            path: Path to interpret
            question: Optional context question
            use_cache: Whether to use cached interpretations

        Returns:
            PathInsight object
        """
        # Check cache
        cache_key = self._get_cache_key(path)
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        # Try template-based interpretation first
        if self._use_templates:
            insight = self._try_template_interpretation(path)
            if insight:
                if use_cache:
                    self._cache[cache_key] = insight
                return insight

        # Fall back to LLM interpretation
        if self._use_llm:
            insight = await self._llm_interpretation(path, question)
        else:
            insight = self._default_interpretation(path)

        if use_cache:
            self._cache[cache_key] = insight

        return insight

    async def interpret_paths(
        self,
        paths: List[Path],
        question: Optional[str] = None,
        max_insights: int = 10,
    ) -> List[PathInsight]:
        """
        Convert multiple paths to insights.

        Args:
            paths: List of paths to interpret
            question: Optional context question
            max_insights: Maximum insights to return

        Returns:
            List of PathInsight objects
        """
        insights = []

        for path in paths[:max_insights]:
            try:
                insight = await self.interpret_path(path, question)
                insights.append(insight)
            except Exception as e:
                logger.warning(f"Failed to interpret path: {e}")
                continue

        return insights

    async def interpret_ranked_paths(
        self,
        ranked_paths: List[RankedPath],
        question: str,
        max_insights: int = 10,
    ) -> List[Tuple[RankedPath, PathInsight]]:
        """
        Interpret ranked paths, preserving ranking information.

        Args:
            ranked_paths: List of RankedPath objects
            question: Context question
            max_insights: Maximum insights to return

        Returns:
            List of (RankedPath, PathInsight) tuples
        """
        results = []

        for ranked in ranked_paths[:max_insights]:
            try:
                insight = await self.interpret_path(ranked.path, question)
                results.append((ranked, insight))
            except Exception as e:
                logger.warning(f"Failed to interpret ranked path: {e}")
                continue

        return results

    def _try_template_interpretation(self, path: Path) -> Optional[PathInsight]:
        """Try to interpret using predefined templates."""
        if not path.nodes:
            return None

        # Get node type sequence
        node_types = tuple(n.node_type for n in path.nodes)

        # Look for matching template
        template = None
        for pattern, tmpl in PATH_TEMPLATES.items():
            if node_types == pattern or self._is_subsequence(pattern, node_types):
                template = tmpl
                break

        if not template:
            return None

        # Extract variables for template
        variables = self._extract_template_variables(path)

        try:
            insight_text = template.format(**variables)
        except KeyError:
            return None

        return PathInsight(
            path=path,
            insight_text=insight_text,
            insight_type="pattern",
            confidence=0.8,
            supporting_data=variables,
        )

    def _is_subsequence(self, pattern: Tuple[str, ...], sequence: Tuple[str, ...]) -> bool:
        """Check if pattern is a subsequence of sequence."""
        if len(pattern) > len(sequence):
            return False

        # Check if pattern matches start and end
        if pattern[0] == sequence[0] and pattern[-1] == sequence[-1]:
            return True

        return False

    def _extract_template_variables(self, path: Path) -> Dict[str, str]:
        """Extract variables from path for template filling."""
        variables: Dict[str, str] = {}

        for node in path.nodes:
            props = node.properties
            node_type = node.node_type.lower()

            # Generic description
            desc = props.get("description", props.get("content", props.get("label", "")))
            if desc:
                variables[f"{node_type}_desc"] = str(desc)[:100]

            # Specific fields based on node type
            if node_type == "hook":
                variables["hook_type"] = props.get("hook_type", "unknown")
                variables["hook_desc"] = str(desc)[:100] if desc else "hook"

            elif node_type == "emotion":
                variables["emotion"] = props.get("primary_emotion", "emotion")
                variables["emotion_desc"] = str(desc)[:100] if desc else ""

            elif node_type == "cta":
                variables["cta_desc"] = props.get("text_content", str(desc)[:100] if desc else "CTA")

            elif node_type == "speaker":
                variables["speaker_desc"] = str(desc)[:100] if desc else "speaker"
                variables["speaker_role"] = props.get("role", "")

            elif node_type == "object":
                variables["object_desc"] = str(desc)[:100] if desc else "object"

            elif node_type == "scenenode":
                variables["scene_label"] = props.get("label", "visual element")

            elif node_type == "textnode":
                variables["text_content"] = props.get("content", "")[:100]

        # Extract relationship info
        for rel in path.relationships:
            if "CROSS_MODAL" in rel.rel_type:
                link_type = rel.rel_type.replace("CROSS_MODAL_", "").lower()
                variables["link_type"] = link_type

        return variables

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def _llm_interpretation(
        self,
        path: Path,
        question: Optional[str] = None,
    ) -> PathInsight:
        """Use LLM to interpret complex paths."""
        path_string = path.to_string()
        path_details = self._format_path_details(path)

        prompt = PATH_INTERPRETATION_PROMPT.format(
            path_string=path_string,
            path_details=path_details,
            question=question or "General analysis",
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )

            import json
            result = json.loads(response.text.strip())

            return PathInsight(
                path=path,
                insight_text=result.get("insight", path_string),
                insight_type=result.get("insight_type", "connection"),
                confidence=0.85 if result.get("marketing_relevance") == "high" else 0.7,
                supporting_data={
                    "key_finding": result.get("key_finding", ""),
                    "marketing_relevance": result.get("marketing_relevance", "medium"),
                },
            )

        except Exception as e:
            logger.warning(f"LLM interpretation failed: {e}")
            return self._default_interpretation(path)

    def _default_interpretation(self, path: Path) -> PathInsight:
        """Create default interpretation when other methods fail."""
        path_string = path.to_string()

        # Simple pattern detection
        node_types = [n.node_type for n in path.nodes]

        if "Hook" in node_types and "Emotion" in node_types:
            insight_type = "pattern"
            insight = f"Path shows hook-emotion connection: {path_string}"
        elif "SceneNode" in node_types and "TextNode" in node_types:
            insight_type = "connection"
            insight = f"Cross-modal link between visual and text: {path_string}"
        else:
            insight_type = "connection"
            insight = f"Connection path: {path_string}"

        return PathInsight(
            path=path,
            insight_text=insight,
            insight_type=insight_type,
            confidence=0.5,
            supporting_data={"node_types": node_types},
        )

    def _format_path_details(self, path: Path) -> str:
        """Format path details for LLM prompt."""
        details = []

        for i, node in enumerate(path.nodes):
            props = node.properties
            desc = props.get("description", props.get("content", props.get("label", "")))
            details.append(f"Node {i+1} [{node.node_type}]: {desc}")

        for i, rel in enumerate(path.relationships):
            details.append(f"Relationship {i+1}: {rel.rel_type}")

        return "\n".join(details)

    def _get_cache_key(self, path: Path) -> str:
        """Generate cache key for a path."""
        return "->".join(f"{n.id}:{n.node_type}" for n in path.nodes)

    def clear_cache(self) -> int:
        """Clear interpretation cache."""
        count = len(self._cache)
        self._cache.clear()
        return count

    def format_insights_for_answer(
        self,
        insights: List[PathInsight],
        include_paths: bool = False,
    ) -> str:
        """
        Format insights for inclusion in answer generation.

        Args:
            insights: List of PathInsight objects
            include_paths: Whether to include raw path strings

        Returns:
            Formatted string for LLM context
        """
        if not insights:
            return "No path-based insights available."

        lines = ["**Path-Based Insights:**\n"]

        for i, insight in enumerate(insights):
            lines.append(f"{i+1}. {insight.insight_text}")
            if include_paths:
                lines.append(f"   Path: {insight.path.to_string()}")
            lines.append("")

        return "\n".join(lines)


# Singleton instance
_path_interpreter: Optional[PathInterpreter] = None


def get_path_interpreter() -> PathInterpreter:
    """Get the path interpreter singleton."""
    global _path_interpreter
    if _path_interpreter is None:
        _path_interpreter = PathInterpreter()
    return _path_interpreter
