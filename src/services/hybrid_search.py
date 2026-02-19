"""
Hybrid Search Service combining Global and Local search.

Classifies questions and routes them to appropriate search strategies,
then merges results for comprehensive answers.
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.services.global_search import get_global_search, GlobalSearch, GlobalContext, CommunityMatch
from src.services.embedder import get_embedding_service
from src.services.mmkg_retriever import MMKGRetriever, get_mmkg_retriever

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


class SearchMode(str, Enum):
    """Search mode classification."""
    GLOBAL = "global"  # High-level trends, patterns across many creatives
    LOCAL = "local"    # Specific creative or narrow query
    HYBRID = "hybrid"  # Benefits from both approaches


@dataclass
class LocalResult:
    """Result from local graph search."""
    nodes: List[Dict[str, Any]]
    paths: List[Dict[str, Any]]
    creative_ids: List[str]
    query_used: str
    feature_blocks: List[Dict[str, Any]] = field(default_factory=list)
    global_entities: List[Dict[str, Any]] = field(default_factory=list)
    evidence_refs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class HybridResult:
    """Combined result from hybrid search."""
    question: str
    search_mode: SearchMode
    answer: str

    # Global search results
    global_context: Optional[GlobalContext] = None
    communities_used: int = 0

    # Local search results
    local_results: Optional[LocalResult] = None
    nodes_visited: int = 0

    # Metadata
    execution_time_ms: float = 0.0
    confidence: float = 0.0
    reasoning: List[str] = field(default_factory=list)


QUESTION_CLASSIFICATION_PROMPT = """Classify the following question about advertising creatives into one of three search modes:

## Question:
{question}

## Search Modes:
1. **GLOBAL**: Questions about trends, patterns, industry insights, comparisons across many creatives
   - Examples: "What are the industry trends?", "What hook types are most popular?", "How do competitors compare?"
   - Indicators: aggregate words (most, trends, patterns, common, average, typically, generally)

2. **LOCAL**: Questions about specific creatives, narrow lookups, or detailed analysis
   - Examples: "What is in creative X?", "Find creatives with blue backgrounds", "Show me the hook in this ad"
   - Indicators: specific IDs, file names, precise attributes, singular focus

3. **HYBRID**: Questions that benefit from both high-level context and specific examples
   - Examples: "What techniques make hooks effective?", "Why do some CTAs work better?", "Compare emotion strategies"
   - Indicators: "why", "how", explanation requests, effectiveness analysis

Return ONLY a JSON object:
{{
  "mode": "GLOBAL|LOCAL|HYBRID",
  "confidence": 0.0-1.0,
  "reasoning": "brief explanation"
}}"""


HYBRID_ANSWER_PROMPT = """You are synthesizing information from both global patterns (community summaries) and local details (specific graph nodes) to answer a question about advertising creatives.

## User Question:
{question}

## Global Context (Industry Patterns):
{global_context}

## Local Context (Specific Examples):
{local_context}

## Task:
Provide a comprehensive answer that:
1. Addresses the question directly
2. Uses global patterns to provide context and trends
3. Uses specific examples from local results to illustrate points
4. Balances high-level insights with concrete details
5. Acknowledges any limitations in the data

Keep the answer focused and actionable. Cite specific examples when available.

Your analysis:"""


class HybridSearch:
    """
    Hybrid search combining global and local strategies.

    Key features:
    - Question classification to determine search mode
    - Parallel execution of global and local searches
    - Result merging and deduplication
    - Confidence-based ranking
    """

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        global_search: Optional[GlobalSearch] = None,
        mmkg_retriever: Optional[MMKGRetriever] = None,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._global_search = global_search or get_global_search()
        self._mmkg_retriever = mmkg_retriever or get_mmkg_retriever()
        self._embedder = get_embedding_service()
        self._model = genai.GenerativeModel(settings.normalizer_model)

    def _is_paper_mode(self) -> bool:
        ingestion_mode = (settings.ingestion_pipeline_mode or "legacy").lower()
        return ingestion_mode == "paper" or (settings.mm_indexing_mode or "").lower().startswith("paper")

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def classify_question(self, question: str) -> Tuple[SearchMode, float, str]:
        """
        Classify a question to determine the appropriate search mode.

        Args:
            question: The user's question

        Returns:
            Tuple of (SearchMode, confidence, reasoning)
        """
        prompt = QUESTION_CLASSIFICATION_PROMPT.format(question=question)

        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )

        try:
            result = json.loads(response.text.strip())
            mode_str = result.get("mode", "HYBRID").upper()
            mode = SearchMode(mode_str.lower())
            confidence = float(result.get("confidence", 0.7))
            reasoning = result.get("reasoning", "")

            logger.info(f"Question classified as {mode.value} (confidence: {confidence})")
            return mode, confidence, reasoning

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"Failed to parse classification result: {e}")
            # Default to hybrid for safety
            return SearchMode.HYBRID, 0.5, "Classification failed, defaulting to hybrid"

    async def search(
        self,
        question: str,
        creative_id: Optional[str] = None,
        force_mode: Optional[SearchMode] = None,
    ) -> HybridResult:
        """
        Execute appropriate search strategy based on question classification.

        Args:
            question: The user's question
            creative_id: Optional specific creative to focus on
            force_mode: Optional mode override (skip classification)

        Returns:
            HybridResult with answer and metadata
        """
        start_time = time.time()
        reasoning = []

        # Classify question or use forced mode
        if force_mode:
            mode = force_mode
            classification_confidence = 1.0
            reasoning.append(f"Using forced mode: {mode.value}")
        else:
            mode, classification_confidence, class_reasoning = await self.classify_question(question)
            reasoning.append(f"Classified as {mode.value}: {class_reasoning}")

        # If a specific creative_id is provided, bias towards local
        if creative_id and mode == SearchMode.GLOBAL:
            mode = SearchMode.HYBRID
            reasoning.append(f"Creative ID provided, switching to hybrid mode")

        # In paper mode, always include local MMKG retrieval
        paper_mode = (settings.ingestion_pipeline_mode or "").lower() == "paper" or \
                     (settings.mm_indexing_mode or "").lower().startswith("paper")
        if paper_mode and mode == SearchMode.GLOBAL:
            mode = SearchMode.HYBRID
            reasoning.append("Paper mode active: upgrading global to hybrid for MMKG local retrieval")

        # Execute search based on mode
        global_context = None
        local_results = None

        if mode == SearchMode.GLOBAL:
            # Global only
            global_context = await self._global_search.get_global_context(question)
            reasoning.append(f"Global search found {len(global_context.communities)} communities")

        elif mode == SearchMode.LOCAL:
            # Local only
            local_results = await self._execute_local_search(question, creative_id)
            reasoning.append(f"Local search found {len(local_results.nodes)} nodes")

        else:  # HYBRID
            # Execute both in parallel
            global_task = self._global_search.get_global_context(question)
            local_task = self._execute_local_search(question, creative_id)

            global_context, local_results = await asyncio.gather(global_task, local_task)
            reasoning.append(
                f"Hybrid search: {len(global_context.communities)} communities, "
                f"{len(local_results.nodes)} nodes"
            )

        # Generate answer
        answer, answer_confidence = await self._generate_answer(
            question=question,
            mode=mode,
            global_context=global_context,
            local_results=local_results,
        )

        # Calculate overall confidence
        confidence = self._calculate_confidence(
            mode=mode,
            classification_confidence=classification_confidence,
            answer_confidence=answer_confidence,
            global_context=global_context,
            local_results=local_results,
        )

        execution_time = (time.time() - start_time) * 1000

        return HybridResult(
            question=question,
            search_mode=mode,
            answer=answer,
            global_context=global_context,
            communities_used=len(global_context.communities) if global_context else 0,
            local_results=local_results,
            nodes_visited=len(local_results.nodes) if local_results else 0,
            execution_time_ms=execution_time,
            confidence=confidence,
            reasoning=reasoning,
        )

    async def _execute_local_search(
        self,
        question: str,
        creative_id: Optional[str] = None,
    ) -> LocalResult:
        """Execute local graph search."""
        if self._is_paper_mode():
            try:
                mmkg_result = await self._mmkg_retriever.retrieve_hybrid_granularity(
                    question=question,
                    creative_id=creative_id,
                    top_k_entities=30,
                )
                normalized_nodes = []
                for node in mmkg_result.nodes:
                    labels = node.get("labels", [])
                    normalized_nodes.append({
                        "creative_id": node.get("creative_id"),
                        "file_name": node.get("file_name", ""),
                        "relationship": node.get("relationship"),
                        "node_type": labels[0] if labels else "Unknown",
                        "node_id": node.get("node_id"),
                        "properties": node.get("properties", {}),
                        "labels": labels,
                        "retrieval_source": node.get("retrieval_source", "vector"),
                    })
                return LocalResult(
                    nodes=normalized_nodes,
                    paths=mmkg_result.paths,
                    creative_ids=mmkg_result.creative_ids,
                    query_used=f"paper_mmkg::{question}",
                    feature_blocks=mmkg_result.feature_blocks,
                    global_entities=mmkg_result.global_entities,
                    evidence_refs=mmkg_result.evidence_refs,
                )
            except Exception as e:
                logger.warning(f"Paper MMKG local retrieval failed, falling back to legacy local search: {e}")

        nodes = []
        paths = []
        creative_ids = []

        if creative_id:
            # Search within specific creative
            query = """
            MATCH (c:Creative {id: $creative_id})-[r]->(n)
            RETURN c.id as creative_id, type(r) as rel, labels(n)[0] as label,
                   n.id as node_id, properties(n) as props
            LIMIT 50
            """
            results = self._neo4j.run_query(query, {"creative_id": creative_id})
            creative_ids = [creative_id]

        else:
            # Semantic search to find relevant nodes
            # First, search in Qdrant for relevant assets
            search_results = await self._embedder.search_similar(
                query=question,
                limit=20,
            )

            # Get creative IDs from search results
            for result in search_results:
                payload = result.get("payload", {})
                cid = payload.get("creative_id")
                if cid and cid not in creative_ids:
                    creative_ids.append(cid)

            if creative_ids:
                # Get graph context for these creatives
                query = """
                MATCH (c:Creative)-[r]->(n)
                WHERE c.id IN $creative_ids
                RETURN c.id as creative_id, type(r) as rel, labels(n)[0] as label,
                       n.id as node_id, properties(n) as props
                LIMIT 100
                """
                results = self._neo4j.run_query(query, {"creative_ids": creative_ids[:10]})
            else:
                results = []

        # Process results
        for r in results:
            nodes.append({
                "creative_id": r.get("creative_id"),
                "relationship": r.get("rel"),
                "node_type": r.get("label"),
                "node_id": r.get("node_id"),
                "properties": r.get("props", {}),
            })

        # Get some paths for context
        if creative_ids:
            path_query = """
            MATCH path = (c:Creative)-[*1..2]->(n)
            WHERE c.id IN $creative_ids
            RETURN [node in nodes(path) | labels(node)[0]] as node_types,
                   [rel in relationships(path) | type(rel)] as rel_types
            LIMIT 20
            """
            path_results = self._neo4j.run_query(path_query, {"creative_ids": creative_ids[:5]})

            for p in path_results:
                paths.append({
                    "node_types": p.get("node_types", []),
                    "relationships": p.get("rel_types", []),
                })

        return LocalResult(
            nodes=nodes,
            paths=paths,
            creative_ids=creative_ids,
            query_used=question,
            feature_blocks=[],
            global_entities=[],
            evidence_refs=[],
        )

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def _generate_answer(
        self,
        question: str,
        mode: SearchMode,
        global_context: Optional[GlobalContext],
        local_results: Optional[LocalResult],
    ) -> Tuple[str, float]:
        """Generate answer based on search results."""

        # Handle no results case
        if not global_context and not local_results:
            return "I don't have enough data to answer this question.", 0.0

        if mode == SearchMode.GLOBAL and global_context:
            # Use global search's answer generation
            result = await self._global_search.answer_global_question(question)
            return result["answer"], result["confidence"]

        elif mode == SearchMode.LOCAL and local_results:
            # Generate answer from local results
            return await self._generate_local_answer(question, local_results)

        else:  # HYBRID
            # Generate combined answer
            global_text = self._format_global_context(global_context) if global_context else "No global patterns found."
            local_text = self._format_local_context(local_results) if local_results else "No specific examples found."

            prompt = HYBRID_ANSWER_PROMPT.format(
                question=question,
                global_context=global_text,
                local_context=local_text,
            )

            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=1000,
                ),
            )

            answer = response.text.strip()

            # Calculate confidence based on both sources
            global_confidence = global_context.confidence if global_context else 0
            local_confidence = 0.7 if local_results and local_results.nodes else 0
            confidence = (global_confidence + local_confidence) / 2

            return answer, confidence

    async def _generate_local_answer(
        self,
        question: str,
        local_results: LocalResult,
    ) -> Tuple[str, float]:
        """Generate answer from local search results."""
        if not local_results.nodes:
            return "No relevant data found for this query.", 0.0

        # Format context for LLM
        context = self._format_local_context(local_results)

        prompt = f"""Based on the following knowledge graph data, answer the question.

## Question:
{question}

## Graph Data:
{context}

Provide a clear, specific answer based only on the data provided. If the data doesn't fully answer the question, acknowledge the limitation.

Answer:"""

        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.3,
                max_output_tokens=800,
            ),
        )

        answer = response.text.strip()
        confidence = min(0.9, 0.5 + len(local_results.nodes) * 0.02)

        return answer, confidence

    def _format_global_context(self, context: GlobalContext) -> str:
        """Format global context for LLM prompt."""
        if not context or not context.communities:
            return "No global patterns available."

        parts = [
            f"**Global Patterns** ({context.total_creatives_covered} creatives analyzed)",
            f"Dominant patterns: {', '.join(context.dominant_patterns[:5])}",
            "",
            "**Top Community Summaries:**",
        ]

        for i, c in enumerate(context.communities[:3]):
            parts.append(f"{i+1}. [{c.main_theme or 'Pattern'}] (Score: {c.score:.2f})")
            parts.append(f"   {c.summary[:200]}...")
            parts.append("")

        return "\n".join(parts)

    def _format_local_context(self, results: LocalResult) -> str:
        """Format local results for LLM prompt."""
        if not results or not results.nodes:
            return "No specific examples available."

        parts = [
            f"**Local Graph Data** ({len(results.creative_ids)} creatives, {len(results.nodes)} nodes)",
            "",
        ]

        # Group by creative
        by_creative: Dict[str, List[Dict]] = {}
        for node in results.nodes:
            cid = node.get("creative_id", "unknown")
            if cid not in by_creative:
                by_creative[cid] = []
            by_creative[cid].append(node)

        for creative_id, nodes in list(by_creative.items())[:5]:
            parts.append(f"**Creative: {creative_id}**")
            for node in nodes[:5]:
                props = node.get("properties", {})
                desc = props.get("description", props.get("content", props.get("label", "")))
                parts.append(f"  - [{node.get('node_type')}] {desc[:100] if desc else node.get('node_id')}")
            parts.append("")

        return "\n".join(parts)

    def _calculate_confidence(
        self,
        mode: SearchMode,
        classification_confidence: float,
        answer_confidence: float,
        global_context: Optional[GlobalContext],
        local_results: Optional[LocalResult],
    ) -> float:
        """Calculate overall confidence score."""
        # Base confidence from answer generation
        confidence = answer_confidence

        # Adjust based on data coverage
        if mode in [SearchMode.GLOBAL, SearchMode.HYBRID] and global_context:
            if global_context.total_creatives_covered > 50:
                confidence += 0.1
            elif global_context.total_creatives_covered < 10:
                confidence -= 0.1

        if mode in [SearchMode.LOCAL, SearchMode.HYBRID] and local_results:
            if len(local_results.nodes) > 20:
                confidence += 0.05
            elif len(local_results.nodes) < 5:
                confidence -= 0.1

        # Factor in classification confidence
        confidence = confidence * 0.8 + classification_confidence * 0.2

        return max(0.0, min(1.0, confidence))


# Singleton instance
_hybrid_search: Optional[HybridSearch] = None


def get_hybrid_search() -> HybridSearch:
    """Get the hybrid search singleton."""
    global _hybrid_search
    if _hybrid_search is None:
        _hybrid_search = HybridSearch()
    return _hybrid_search
