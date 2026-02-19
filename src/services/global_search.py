"""
Global Search Service using Community Summaries.

Implements global search over community summaries stored in Qdrant,
enabling answers to high-level questions about industry trends and patterns.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.db.qdrant import get_qdrant_client, QdrantClient
from src.services.embedder import get_embedding_service, EmbeddingService
from src.services.community_summarizer import get_community_summarizer, CommunitySummary

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


# Qdrant collection for community summaries
COMMUNITY_COLLECTION_NAME = settings.qdrant_community_collection_name


@dataclass
class CommunityMatch:
    """A matched community from global search."""
    community_id: str
    summary: str
    score: float
    level: int
    size: int
    key_patterns: List[str]
    main_theme: Optional[str] = None


@dataclass
class GlobalContext:
    """Aggregated context from global search."""
    question: str
    communities: List[CommunityMatch]
    aggregated_summary: str
    total_creatives_covered: int
    dominant_patterns: List[str]
    confidence: float


GLOBAL_ANSWER_PROMPT = """You are analyzing advertising industry trends based on community summaries from a knowledge graph. Each community represents a cluster of related creative patterns.

## User Question:
{question}

## Relevant Community Summaries (ranked by relevance):
{community_summaries}

## Statistics:
- Total communities analyzed: {num_communities}
- Total creatives covered: {total_creatives}
- Dominant patterns across communities: {dominant_patterns}

Based on these community summaries, provide a comprehensive answer that:
1. Directly addresses the user's question
2. Synthesizes insights from multiple communities
3. Identifies overarching trends and patterns
4. Provides specific examples from the community data
5. Notes any limitations in the available data

Important: Only use information from the provided community summaries. If the data doesn't support a claim, acknowledge the limitation.

Your analysis:"""


class GlobalSearch:
    """
    Implements global search over community summaries.

    Key features:
    - Embeds community summaries into Qdrant for semantic search
    - Searches relevant communities based on question
    - Aggregates context from top communities
    - Generates global answers using community insights
    """

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        qdrant_client: Optional[QdrantClient] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._qdrant = qdrant_client or get_qdrant_client()
        self._embedder = embedding_service or get_embedding_service()
        self._summarizer = get_community_summarizer()
        self._model = genai.GenerativeModel(settings.normalizer_model)

    async def ensure_collection(self) -> None:
        """Create Qdrant collection for community summaries if not exists."""
        from qdrant_client.http.models import Distance, VectorParams

        collections = self._qdrant._client.get_collections()
        collection_names = [c.name for c in collections.collections]

        if COMMUNITY_COLLECTION_NAME not in collection_names:
            self._qdrant._client.create_collection(
                collection_name=COMMUNITY_COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=settings.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )

            # Create payload indexes
            from qdrant_client.http import models
            self._qdrant._client.create_payload_index(
                collection_name=COMMUNITY_COLLECTION_NAME,
                field_name="level",
                field_schema=models.PayloadSchemaType.INTEGER,
            )
            self._qdrant._client.create_payload_index(
                collection_name=COMMUNITY_COLLECTION_NAME,
                field_name="community_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

            logger.info(f"Created Qdrant collection: {COMMUNITY_COLLECTION_NAME}")

    async def embed_summaries(
        self,
        force_reembed: bool = False,
    ) -> Dict[str, Any]:
        """
        Embed all community summaries into Qdrant.

        Args:
            force_reembed: If True, re-embed all summaries even if they exist

        Returns:
            Statistics about embedded summaries
        """
        logger.info("Embedding community summaries to Qdrant")

        await self.ensure_collection()

        # Get all summaries from Neo4j
        summaries = await self._summarizer.get_all_summaries()

        if not summaries:
            logger.warning("No community summaries found to embed")
            return {"embedded": 0, "skipped": 0}

        stats = {"embedded": 0, "skipped": 0, "errors": 0}

        for summary in summaries:
            try:
                # Check if already embedded (unless force re-embed)
                if not force_reembed:
                    existing = self._check_summary_exists(summary.community_id)
                    if existing:
                        stats["skipped"] += 1
                        continue

                # Generate embedding for the summary text
                # Combine summary with key patterns for richer embedding
                text_to_embed = f"{summary.summary}\n\nKey patterns: {', '.join(summary.key_patterns)}"
                embedding = await self._embedder.generate_embedding(text_to_embed)

                # Prepare payload
                payload = {
                    "community_id": summary.community_id,
                    "summary": summary.summary,
                    "level": summary.level,
                    "size": summary.size,
                    "key_patterns": summary.key_patterns,
                    "main_theme": summary.main_theme,
                    "embedded_at": datetime.now().isoformat(),
                }

                # Upsert to Qdrant
                point_id = str(uuid4())
                self._qdrant._client.upsert(
                    collection_name=COMMUNITY_COLLECTION_NAME,
                    points=[{
                        "id": point_id,
                        "vector": embedding,
                        "payload": payload,
                    }],
                )

                stats["embedded"] += 1

            except Exception as e:
                logger.error(f"Failed to embed summary {summary.community_id}: {e}")
                stats["errors"] += 1

        logger.info(f"Embedded community summaries: {stats}")
        return stats

    def _check_summary_exists(self, community_id: str) -> bool:
        """Check if a community summary is already embedded."""
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue

        try:
            results = self._qdrant._client.scroll(
                collection_name=COMMUNITY_COLLECTION_NAME,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="community_id",
                            match=MatchValue(value=community_id),
                        )
                    ]
                ),
                limit=1,
            )[0]
            return len(results) > 0
        except Exception:
            return False

    async def search(
        self,
        question: str,
        top_k: int = 5,
        level: Optional[int] = None,
        min_score: float = 0.5,
    ) -> List[CommunityMatch]:
        """
        Search for relevant communities based on a question.

        Args:
            question: The user's question
            top_k: Number of communities to return
            level: Optional filter by hierarchy level
            min_score: Minimum similarity score threshold

        Returns:
            List of matching communities ranked by relevance
        """
        logger.info(f"Global search: '{question[:50]}...'")

        # Generate query embedding
        query_embedding = await self._embedder.generate_query_embedding(question)

        # Build filter
        query_filter = None
        if level is not None:
            from qdrant_client.http.models import Filter, FieldCondition, MatchValue
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="level",
                        match=MatchValue(value=level),
                    )
                ]
            )

        # Search Qdrant using query_points (new API)
        results = self._qdrant._client.query_points(
            collection_name=COMMUNITY_COLLECTION_NAME,
            query=query_embedding,
            limit=top_k,
            query_filter=query_filter,
            score_threshold=min_score,
        )

        # Convert to CommunityMatch objects
        matches = []
        for hit in results.points:
            payload = hit.payload or {}
            matches.append(CommunityMatch(
                community_id=payload.get("community_id", ""),
                summary=payload.get("summary", ""),
                score=hit.score,
                level=payload.get("level", 0),
                size=payload.get("size", 0),
                key_patterns=payload.get("key_patterns", []),
                main_theme=payload.get("main_theme"),
            ))

        logger.info(f"Found {len(matches)} relevant communities")
        return matches

    async def get_global_context(
        self,
        question: str,
        top_k: int = 5,
    ) -> GlobalContext:
        """
        Get aggregated context from top communities for answering global questions.

        Args:
            question: The user's question
            top_k: Number of communities to include

        Returns:
            GlobalContext with aggregated information
        """
        # Search for relevant communities
        communities = await self.search(question, top_k=top_k)

        if not communities:
            return GlobalContext(
                question=question,
                communities=[],
                aggregated_summary="No relevant communities found.",
                total_creatives_covered=0,
                dominant_patterns=[],
                confidence=0.0,
            )

        # Calculate statistics
        total_creatives = sum(c.size for c in communities)

        # Extract dominant patterns across all communities
        pattern_counts: Dict[str, int] = {}
        for community in communities:
            for pattern in community.key_patterns:
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

        dominant_patterns = sorted(
            pattern_counts.keys(),
            key=lambda p: pattern_counts[p],
            reverse=True
        )[:10]

        # Calculate confidence based on coverage and scores
        avg_score = sum(c.score for c in communities) / len(communities) if communities else 0
        coverage_factor = min(1.0, total_creatives / 100)  # Scale by coverage
        confidence = avg_score * 0.7 + coverage_factor * 0.3

        # Build aggregated summary from top communities
        summaries = [f"[{c.main_theme or 'Pattern'}]: {c.summary}" for c in communities[:3]]
        aggregated = " ".join(summaries)

        return GlobalContext(
            question=question,
            communities=communities,
            aggregated_summary=aggregated[:1000],  # Limit length
            total_creatives_covered=total_creatives,
            dominant_patterns=dominant_patterns,
            confidence=confidence,
        )

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def answer_global_question(
        self,
        question: str,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Answer a global question using community summaries.

        Args:
            question: The user's question
            top_k: Number of communities to consider

        Returns:
            Answer with supporting context
        """
        logger.info(f"Answering global question: '{question[:50]}...'")

        # Get global context
        context = await self.get_global_context(question, top_k=top_k)

        if not context.communities:
            return {
                "answer": "I don't have enough data to answer this question. The knowledge graph may not contain relevant community patterns.",
                "confidence": 0.0,
                "communities_used": 0,
                "creatives_covered": 0,
            }

        # Format community summaries for prompt
        community_summaries = "\n\n".join([
            f"**Community {i+1}** (Relevance: {c.score:.2f}, Size: {c.size} creatives)\n"
            f"Theme: {c.main_theme or 'General'}\n"
            f"Summary: {c.summary}\n"
            f"Patterns: {', '.join(c.key_patterns[:5])}"
            for i, c in enumerate(context.communities)
        ])

        # Generate answer using LLM
        prompt = GLOBAL_ANSWER_PROMPT.format(
            question=question,
            community_summaries=community_summaries,
            num_communities=len(context.communities),
            total_creatives=context.total_creatives_covered,
            dominant_patterns=", ".join(context.dominant_patterns[:5]),
        )

        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.3,
                max_output_tokens=1000,
            ),
        )

        answer = response.text.strip()

        return {
            "answer": answer,
            "confidence": context.confidence,
            "communities_used": len(context.communities),
            "creatives_covered": context.total_creatives_covered,
            "dominant_patterns": context.dominant_patterns[:5],
            "community_details": [
                {
                    "id": c.community_id,
                    "theme": c.main_theme,
                    "score": c.score,
                    "size": c.size,
                }
                for c in context.communities
            ],
        }

    async def refresh_embeddings(self) -> Dict[str, Any]:
        """
        Refresh all community summary embeddings.

        Call this after communities are re-detected or summaries are updated.

        Returns:
            Statistics about the refresh operation
        """
        logger.info("Refreshing community summary embeddings")

        # Delete existing embeddings
        try:
            self._qdrant._client.delete_collection(COMMUNITY_COLLECTION_NAME)
            logger.info(f"Deleted collection {COMMUNITY_COLLECTION_NAME}")
        except Exception:
            pass  # Collection may not exist

        # Re-embed all summaries
        return await self.embed_summaries(force_reembed=True)

    async def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the community summary collection."""
        try:
            info = self._qdrant._client.get_collection(COMMUNITY_COLLECTION_NAME)
            return {
                "points_count": info.points_count,
                "segments_count": info.segments_count,
                "status": str(info.status),
            }
        except Exception as e:
            return {"error": str(e), "status": "not_found"}


# Singleton instance
_global_search: Optional[GlobalSearch] = None


def get_global_search() -> GlobalSearch:
    """Get the global search singleton."""
    global _global_search
    if _global_search is None:
        _global_search = GlobalSearch()
    return _global_search
