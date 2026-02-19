"""
Incremental Updater Service for community and embedding updates.

Handles efficient updates when new creatives are added, detecting
affected communities and updating only what's necessary.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set

import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.services.community_detector import get_community_detector, CommunityDetector
from src.services.community_summarizer import get_community_summarizer, CommunitySummarizer
from src.services.global_search import get_global_search, GlobalSearch
from src.services.embedder import get_embedding_service, EmbeddingService

settings = get_settings()
logger = structlog.get_logger()


@dataclass
class UpdateResult:
    """Result of an incremental update operation."""
    creative_id: str
    affected_communities: List[str]
    updated_summaries: int
    updated_embeddings: int
    execution_time_ms: float
    errors: List[str] = field(default_factory=list)


@dataclass
class BatchUpdateResult:
    """Result of a batch update operation."""
    total_creatives: int
    successful_updates: int
    affected_communities: Set[str]
    updated_summaries: int
    updated_embeddings: int
    total_execution_time_ms: float
    errors: List[str] = field(default_factory=list)


class IncrementalUpdater:
    """
    Handles incremental updates to communities and embeddings.

    Key features:
    - Detects communities affected by new creatives
    - Incrementally re-summarizes affected communities only
    - Updates embeddings only for changed content
    - Batch processing for efficiency
    """

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        community_detector: Optional[CommunityDetector] = None,
        community_summarizer: Optional[CommunitySummarizer] = None,
        global_search: Optional[GlobalSearch] = None,
        embedding_service: Optional[EmbeddingService] = None,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._detector = community_detector or get_community_detector()
        self._summarizer = community_summarizer or get_community_summarizer()
        self._global_search = global_search or get_global_search()
        self._embedder = embedding_service or get_embedding_service()

    async def update_for_new_creative(
        self,
        creative_id: str,
        regenerate_communities: bool = False,
    ) -> UpdateResult:
        """
        Update communities and embeddings affected by a new creative.

        Args:
            creative_id: The new creative's ID
            regenerate_communities: If True, re-run community detection (slower)

        Returns:
            UpdateResult with statistics about the update
        """
        import time
        start_time = time.time()

        logger.info(f"Starting incremental update for creative {creative_id}")

        errors = []
        affected_communities: List[str] = []
        updated_summaries = 0
        updated_embeddings = 0

        try:
            # Step 1: Optionally regenerate communities
            if regenerate_communities:
                logger.info("Regenerating community structure")
                try:
                    hierarchy = await self._detector.build_hierarchy()
                    await self._detector.store_communities_in_neo4j(hierarchy)
                except Exception as e:
                    errors.append(f"Community detection failed: {e}")

            # Step 2: Find affected communities
            affected_communities = await self._find_affected_communities(creative_id)
            logger.info(f"Found {len(affected_communities)} affected communities")

            # Step 3: Update summaries for affected communities
            for community_id in affected_communities:
                try:
                    await self._summarizer.summarize_community(
                        community_id,
                        force_regenerate=True,
                    )
                    updated_summaries += 1
                except Exception as e:
                    errors.append(f"Failed to update summary for {community_id}: {e}")

            # Step 4: Update embeddings for the new creative's nodes
            try:
                updated_embeddings = await self._update_creative_embeddings(creative_id)
            except Exception as e:
                errors.append(f"Failed to update embeddings: {e}")

            # Step 5: Re-embed affected community summaries
            if updated_summaries > 0:
                try:
                    await self._global_search.embed_summaries(force_reembed=False)
                except Exception as e:
                    errors.append(f"Failed to update community embeddings: {e}")

        except Exception as e:
            errors.append(f"Update failed: {e}")
            logger.error(f"Incremental update failed: {e}")

        execution_time = (time.time() - start_time) * 1000

        logger.info(
            f"Incremental update complete: {len(affected_communities)} communities, "
            f"{updated_summaries} summaries, {updated_embeddings} embeddings, "
            f"{execution_time:.0f}ms"
        )

        return UpdateResult(
            creative_id=creative_id,
            affected_communities=affected_communities,
            updated_summaries=updated_summaries,
            updated_embeddings=updated_embeddings,
            execution_time_ms=execution_time,
            errors=errors,
        )

    async def batch_update(
        self,
        creative_ids: List[str],
        regenerate_communities: bool = True,
    ) -> BatchUpdateResult:
        """
        Update for multiple new creatives efficiently.

        Args:
            creative_ids: List of new creative IDs
            regenerate_communities: If True, re-run community detection once

        Returns:
            BatchUpdateResult with aggregate statistics
        """
        import time
        start_time = time.time()

        logger.info(f"Starting batch update for {len(creative_ids)} creatives")

        errors = []
        all_affected_communities: Set[str] = set()
        total_summaries = 0
        total_embeddings = 0
        successful = 0

        try:
            # Step 1: Regenerate communities if requested (once for all)
            if regenerate_communities:
                logger.info("Regenerating community structure for batch")
                try:
                    hierarchy = await self._detector.build_hierarchy()
                    await self._detector.store_communities_in_neo4j(hierarchy)
                except Exception as e:
                    errors.append(f"Community detection failed: {e}")

            # Step 2: Find all affected communities
            for creative_id in creative_ids:
                try:
                    affected = await self._find_affected_communities(creative_id)
                    all_affected_communities.update(affected)
                except Exception as e:
                    errors.append(f"Failed to find communities for {creative_id}: {e}")

            logger.info(f"Total affected communities: {len(all_affected_communities)}")

            # Step 3: Update summaries (deduplicated)
            for community_id in all_affected_communities:
                try:
                    await self._summarizer.summarize_community(
                        community_id,
                        force_regenerate=True,
                    )
                    total_summaries += 1
                except Exception as e:
                    errors.append(f"Failed to update summary for {community_id}: {e}")

            # Step 4: Update embeddings for all creatives
            for creative_id in creative_ids:
                try:
                    count = await self._update_creative_embeddings(creative_id)
                    total_embeddings += count
                    successful += 1
                except Exception as e:
                    errors.append(f"Failed to update embeddings for {creative_id}: {e}")

            # Step 5: Re-embed all community summaries
            if total_summaries > 0:
                try:
                    await self._global_search.embed_summaries(force_reembed=True)
                except Exception as e:
                    errors.append(f"Failed to update community embeddings: {e}")

        except Exception as e:
            errors.append(f"Batch update failed: {e}")
            logger.error(f"Batch update failed: {e}")

        execution_time = (time.time() - start_time) * 1000

        logger.info(
            f"Batch update complete: {successful}/{len(creative_ids)} creatives, "
            f"{len(all_affected_communities)} communities, {total_summaries} summaries"
        )

        return BatchUpdateResult(
            total_creatives=len(creative_ids),
            successful_updates=successful,
            affected_communities=all_affected_communities,
            updated_summaries=total_summaries,
            updated_embeddings=total_embeddings,
            total_execution_time_ms=execution_time,
            errors=errors,
        )

    async def refresh_all_communities(self) -> Dict[str, Any]:
        """
        Refresh all community detection and summarization.

        Use this when:
        - Many creatives have been added
        - Schema changes have been made
        - Communities seem stale

        Returns:
            Statistics about the refresh operation
        """
        import time
        start_time = time.time()

        logger.info("Starting full community refresh")

        stats = {
            "communities_deleted": 0,
            "communities_created": 0,
            "summaries_generated": 0,
            "embeddings_updated": 0,
            "errors": [],
        }

        try:
            # Step 1: Delete existing communities
            deleted = await self._detector.delete_all_communities()
            stats["communities_deleted"] = deleted

            # Step 2: Detect new communities
            hierarchy = await self._detector.build_hierarchy()
            store_stats = await self._detector.store_communities_in_neo4j(hierarchy)
            stats["communities_created"] = store_stats.get("communities_created", 0)

            # Step 3: Generate summaries
            summaries = await self._summarizer.summarize_all(
                batch_size=5,
                force_regenerate=True,
            )
            stats["summaries_generated"] = len(summaries)

            # Step 4: Refresh embeddings
            embed_stats = await self._global_search.refresh_embeddings()
            stats["embeddings_updated"] = embed_stats.get("embedded", 0)

        except Exception as e:
            stats["errors"].append(str(e))
            logger.error(f"Community refresh failed: {e}")

        stats["execution_time_ms"] = (time.time() - start_time) * 1000

        logger.info(f"Community refresh complete: {stats}")
        return stats

    async def _find_affected_communities(
        self,
        creative_id: str,
    ) -> List[str]:
        """Find communities affected by a creative's nodes."""
        query = """
        MATCH (c:Creative {id: $creative_id})
        OPTIONAL MATCH (c)-[]-(n)
        OPTIONAL MATCH (n)-[]-(m)
        WITH collect(DISTINCT n) + collect(DISTINCT m) as impacted_nodes
        UNWIND impacted_nodes as node
        WITH DISTINCT node
        OPTIONAL MATCH (node)-[:BELONGS_TO]->(comm:Community)
        WITH collect(DISTINCT comm.id) as community_ids
        RETURN [cid IN community_ids WHERE cid IS NOT NULL] as communities
        """
        results = self._neo4j.run_query(query, {"creative_id": creative_id})

        if results and results[0].get("communities"):
            return results[0]["communities"]

        return []

    async def _update_creative_embeddings(
        self,
        creative_id: str,
    ) -> int:
        """Update embeddings for a creative's nodes."""
        # Get all text content from the creative's nodes
        query = """
        MATCH (c:Creative {id: $creative_id})-[]-(n)
        WHERE n.description IS NOT NULL
           OR n.content IS NOT NULL
           OR n.label IS NOT NULL
           OR n.scene_description IS NOT NULL
           OR n.main_subject IS NOT NULL
        RETURN n.id as node_id,
               COALESCE(n.description, n.content, n.label, n.scene_description, n.main_subject, '') as text,
               labels(n)[0] as node_type
        """
        results = self._neo4j.run_query(query, {"creative_id": creative_id})

        if not results:
            return 0

        # Generate embeddings for unique texts
        texts_to_embed = {}
        for r in results:
            text = r.get("text", "").strip()
            if text:
                node_id = r.get("node_id")
                texts_to_embed[node_id] = f"{r.get('node_type', 'Node')}: {text}"

        if not texts_to_embed:
            return 0

        # Generate embeddings (this will use cache if available)
        try:
            texts = list(texts_to_embed.values())
            embeddings = await self._embedder.generate_embeddings_batch(texts)
            return len(embeddings)
        except Exception as e:
            logger.warning(f"Failed to generate embeddings: {e}")
            return 0

    async def get_update_stats(self) -> Dict[str, Any]:
        """Get statistics about community coverage and freshness."""
        stats = {}

        # Count creatives and communities
        count_query = """
        MATCH (c:Creative) WITH count(c) as creatives
        MATCH (comm:Community) WITH creatives, count(comm) as communities
        RETURN creatives, communities
        """
        counts = self._neo4j.run_query(count_query)
        if counts:
            stats["total_creatives"] = counts[0].get("creatives", 0)
            stats["total_communities"] = counts[0].get("communities", 0)

        # Check community coverage
        coverage_query = """
        MATCH (c:Creative)-[]->(n)
        OPTIONAL MATCH (n)-[:BELONGS_TO]->(comm:Community)
        WITH c, count(n) as total_nodes, count(comm) as nodes_in_communities
        RETURN 
            count(c) as creatives,
            avg(toFloat(nodes_in_communities) / CASE WHEN total_nodes = 0 THEN 1 ELSE total_nodes END) as avg_coverage
        """
        coverage = self._neo4j.run_query(coverage_query)
        if coverage:
            stats["average_community_coverage"] = coverage[0].get("avg_coverage", 0)

        # Check summary freshness
        freshness_query = """
        MATCH (comm:Community)
        WHERE comm.summary IS NOT NULL
        RETURN 
            count(comm) as with_summaries,
            max(comm.summary_updated_at) as latest_update
        """
        freshness = self._neo4j.run_query(freshness_query)
        if freshness:
            stats["communities_with_summaries"] = freshness[0].get("with_summaries", 0)
            stats["latest_summary_update"] = freshness[0].get("latest_update")

        # Get global search stats
        try:
            stats["embedding_collection"] = await self._global_search.get_collection_stats()
        except Exception:
            stats["embedding_collection"] = {"status": "unknown"}

        return stats


# Singleton instance
_incremental_updater: Optional[IncrementalUpdater] = None


def get_incremental_updater() -> IncrementalUpdater:
    """Get the incremental updater singleton."""
    global _incremental_updater
    if _incremental_updater is None:
        _incremental_updater = IncrementalUpdater()
    return _incremental_updater
