"""
Community Summarization Service using LLM.

Generates natural language summaries for communities in the knowledge graph
to support global search and high-level understanding of patterns.
"""

import asyncio
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.services.community_detector import get_community_detector, CommunityInfo

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


COMMUNITY_SUMMARY_PROMPT = """You are an expert at analyzing advertising creative patterns. Given the following nodes and relationships from a community in a knowledge graph about advertising creatives, generate a concise but comprehensive summary.

## Community Nodes:
{nodes}

## Internal Relationships:
{relationships}

## Community Statistics:
- Total nodes: {total_nodes}
- Node type distribution: {node_type_distribution}
- Level in hierarchy: {level}

Generate a summary that captures:
1. **Main Theme**: What is the primary pattern or theme this community represents?
2. **Key Elements**: What are the most important visual/textual elements in this community?
3. **Common Patterns**: What recurring patterns or techniques are evident?
4. **Marketing Strategy**: What marketing approach does this community suggest?
5. **Typical Use Cases**: What types of ads would benefit from insights in this community?
6. If present, explicitly mention cross-modal alignment patterns (e.g., ALIGNED_TO, MERGED_AS, REFERS_TO) and global image context (ImageGlobal).

Keep the summary focused and actionable (3-5 sentences). Format as a single paragraph without headers.

Summary:"""


@dataclass
class CommunitySummary:
    """Summary for a community."""
    community_id: str
    summary: str
    level: int
    size: int
    key_patterns: List[str]
    main_theme: Optional[str] = None
    generated_at: datetime = None

    def __post_init__(self):
        if self.generated_at is None:
            self.generated_at = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "community_id": self.community_id,
            "summary": self.summary,
            "level": self.level,
            "size": self.size,
            "key_patterns": self.key_patterns,
            "main_theme": self.main_theme,
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
        }


class CommunitySummarizer:
    """
    Generates LLM-based summaries for detected communities.

    Key features:
    - Batch processing for efficiency
    - Summary caching in Neo4j
    - Incremental updates when new creatives are added
    - Hierarchical summary generation
    """

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        model_name: Optional[str] = None,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._model = genai.GenerativeModel(model_name or settings.normalizer_model)
        self._detector = get_community_detector()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    async def summarize_community(
        self,
        community_id: str,
        force_regenerate: bool = False,
    ) -> CommunitySummary:
        """
        Generate LLM summary for a single community.

        Args:
            community_id: The community node ID
            force_regenerate: If True, regenerate even if cached summary exists

        Returns:
            CommunitySummary with the generated summary
        """
        logger.info(f"Summarizing community {community_id}")

        # Check for cached summary unless force regenerate
        if not force_regenerate:
            cached = await self._get_cached_summary(community_id)
            if cached:
                logger.info(f"Using cached summary for {community_id}")
                return cached

        # Get community info from Neo4j
        community_info = await self._get_community_info(community_id)
        if not community_info:
            logger.warning(f"Community {community_id} not found")
            return CommunitySummary(
                community_id=community_id,
                summary="Community not found or has no data.",
                level=0,
                size=0,
                key_patterns=[],
            )

        # Get nodes in the community
        nodes = await self._get_community_nodes(community_id)
        relationships = await self._get_community_relationships(community_id)

        # Build node type distribution
        node_type_dist: Dict[str, int] = {}
        for node in nodes:
            node_type = node.get("node_type", "Unknown")
            node_type_dist[node_type] = node_type_dist.get(node_type, 0) + 1

        # Prepare prompt
        nodes_text = self._format_nodes_for_prompt(nodes[:50])  # Limit to 50 nodes
        relationships_text = self._format_relationships_for_prompt(relationships[:50])

        prompt = COMMUNITY_SUMMARY_PROMPT.format(
            nodes=nodes_text,
            relationships=relationships_text,
            total_nodes=len(nodes),
            node_type_distribution=json.dumps(node_type_dist),
            level=community_info.get("level", 0),
        )

        # Generate summary
        response = self._model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.3,
                max_output_tokens=500,
            ),
        )

        summary_text = response.text.strip()

        # Extract main theme (first sentence or up to first period)
        main_theme = summary_text.split('.')[0] if summary_text else ""

        # Create summary object
        summary = CommunitySummary(
            community_id=community_id,
            summary=summary_text,
            level=community_info.get("level", 0),
            size=community_info.get("size", len(nodes)),
            key_patterns=community_info.get("key_patterns", []),
            main_theme=main_theme,
        )

        # Store in Neo4j
        await self._store_summary(summary)

        logger.info(f"Generated summary for community {community_id}")
        return summary

    async def summarize_all(
        self,
        batch_size: int = 10,
        level: Optional[int] = None,
        force_regenerate: bool = False,
    ) -> Dict[str, CommunitySummary]:
        """
        Summarize all communities (or all at a specific level).

        Args:
            batch_size: Number of communities to process in parallel
            level: Optional - only summarize communities at this level
            force_regenerate: If True, regenerate all summaries

        Returns:
            Dictionary mapping community_id to CommunitySummary
        """
        logger.info(f"Starting batch summarization (level={level}, batch_size={batch_size})")

        # Get all communities
        communities = await self._get_all_communities(level=level)

        if not communities:
            logger.warning("No communities found to summarize")
            return {}

        logger.info(f"Found {len(communities)} communities to summarize")

        summaries: Dict[str, CommunitySummary] = {}

        # Process in batches
        for i in range(0, len(communities), batch_size):
            batch = communities[i:i + batch_size]

            # Process batch in parallel
            tasks = [
                self.summarize_community(c["id"], force_regenerate=force_regenerate)
                for c in batch
            ]

            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for community, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    logger.error(f"Failed to summarize {community['id']}: {result}")
                else:
                    summaries[community["id"]] = result

            logger.info(f"Processed batch {i//batch_size + 1}/{(len(communities) + batch_size - 1)//batch_size}")

        logger.info(f"Completed summarization: {len(summaries)} summaries generated")
        return summaries

    async def get_summary(
        self,
        community_id: str,
    ) -> Optional[CommunitySummary]:
        """
        Get cached summary for a community, or generate if not exists.

        Args:
            community_id: The community node ID

        Returns:
            CommunitySummary or None if community doesn't exist
        """
        # Try cached first
        cached = await self._get_cached_summary(community_id)
        if cached:
            return cached

        # Generate new
        return await self.summarize_community(community_id)

    async def update_summary_for_new_creative(
        self,
        creative_id: str,
    ) -> List[str]:
        """
        Update summaries for communities affected by a new creative.

        When a new creative is added, its nodes may belong to existing
        communities. This method identifies and updates those communities.

        Args:
            creative_id: The new creative's ID

        Returns:
            List of community IDs that were updated
        """
        logger.info(f"Updating summaries for creative {creative_id}")

        # Find communities affected by this creative's nodes
        query = """
        MATCH (c:Creative {id: $creative_id})-[]->(n)
        MATCH (n)-[:BELONGS_TO]->(comm:Community)
        RETURN DISTINCT comm.id as community_id
        """
        results = self._neo4j.run_query(query, {"creative_id": creative_id})

        affected_communities = [r["community_id"] for r in results if r.get("community_id")]

        if not affected_communities:
            logger.info(f"No communities affected by creative {creative_id}")
            return []

        logger.info(f"Found {len(affected_communities)} affected communities")

        # Regenerate summaries for affected communities
        for community_id in affected_communities:
            await self.summarize_community(community_id, force_regenerate=True)

        return affected_communities

    async def get_all_summaries(
        self,
        level: Optional[int] = None,
    ) -> List[CommunitySummary]:
        """
        Get all stored community summaries.

        Args:
            level: Optional - filter by hierarchy level

        Returns:
            List of CommunitySummary objects
        """
        if level is not None:
            query = """
            MATCH (c:Community {level: $level})
            WHERE c.summary IS NOT NULL
            RETURN c.id as id, c.summary as summary, c.level as level,
                   c.size as size, c.key_patterns as key_patterns,
                   c.main_theme as main_theme, c.summary_updated_at as updated_at
            """
            params = {"level": level}
        else:
            query = """
            MATCH (c:Community)
            WHERE c.summary IS NOT NULL
            RETURN c.id as id, c.summary as summary, c.level as level,
                   c.size as size, c.key_patterns as key_patterns,
                   c.main_theme as main_theme, c.summary_updated_at as updated_at
            """
            params = {}

        results = self._neo4j.run_query(query, params)

        return [
            CommunitySummary(
                community_id=r.get("id", ""),
                summary=r.get("summary", ""),
                level=r.get("level", 0),
                size=r.get("size", 0),
                key_patterns=r.get("key_patterns", []),
                main_theme=r.get("main_theme"),
                generated_at=datetime.fromisoformat(r["updated_at"]) if r.get("updated_at") else None,
            )
            for r in results
        ]

    # Private helper methods

    async def _get_cached_summary(
        self,
        community_id: str,
    ) -> Optional[CommunitySummary]:
        """Get cached summary from Neo4j."""
        query = """
        MATCH (c:Community {id: $community_id})
        WHERE c.summary IS NOT NULL
        RETURN c.summary as summary, c.level as level, c.size as size,
               c.key_patterns as key_patterns, c.main_theme as main_theme,
               c.summary_updated_at as updated_at
        """
        results = self._neo4j.run_query(query, {"community_id": community_id})

        if results and results[0].get("summary"):
            r = results[0]
            return CommunitySummary(
                community_id=community_id,
                summary=r.get("summary", ""),
                level=r.get("level", 0),
                size=r.get("size", 0),
                key_patterns=r.get("key_patterns", []),
                main_theme=r.get("main_theme"),
                generated_at=datetime.fromisoformat(r["updated_at"]) if r.get("updated_at") else None,
            )
        return None

    async def _store_summary(self, summary: CommunitySummary) -> None:
        """Store summary in Neo4j."""
        query = """
        MATCH (c:Community {id: $community_id})
        SET c.summary = $summary,
            c.main_theme = $main_theme,
            c.summary_updated_at = $updated_at
        """
        self._neo4j.run_write_query(query, {
            "community_id": summary.community_id,
            "summary": summary.summary,
            "main_theme": summary.main_theme,
            "updated_at": summary.generated_at.isoformat() if summary.generated_at else datetime.now().isoformat(),
        })

    async def _get_community_info(self, community_id: str) -> Optional[Dict[str, Any]]:
        """Get basic community info from Neo4j."""
        query = """
        MATCH (c:Community {id: $community_id})
        RETURN c.level as level, c.size as size, c.key_patterns as key_patterns
        """
        results = self._neo4j.run_query(query, {"community_id": community_id})
        return results[0] if results else None

    async def _get_community_nodes(self, community_id: str) -> List[Dict[str, Any]]:
        """Get all nodes in a community."""
        query = """
        MATCH (n)-[:BELONGS_TO]->(c:Community {id: $community_id})
        RETURN n.id as id, labels(n)[0] as node_type, properties(n) as props
        LIMIT 100
        """
        results = self._neo4j.run_query(query, {"community_id": community_id})

        return [
            {
                "id": r.get("id"),
                "node_type": r.get("node_type"),
                "properties": r.get("props", {}),
            }
            for r in results
        ]

    async def _get_community_relationships(self, community_id: str) -> List[Dict[str, Any]]:
        """Get relationships within a community."""
        query = """
        MATCH (a)-[:BELONGS_TO]->(c:Community {id: $community_id})
        MATCH (b)-[:BELONGS_TO]->(c)
        MATCH (a)-[r]->(b)
        WHERE a <> b
        RETURN a.id as source, type(r) as rel_type, b.id as target
        LIMIT 100
        """
        results = self._neo4j.run_query(query, {"community_id": community_id})

        return [
            {
                "source": r.get("source"),
                "relationship": r.get("rel_type"),
                "target": r.get("target"),
            }
            for r in results
        ]

    async def _get_all_communities(
        self,
        level: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Get all community IDs."""
        if level is not None:
            query = """
            MATCH (c:Community {level: $level})
            RETURN c.id as id, c.level as level, c.size as size
            ORDER BY c.size DESC
            """
            params = {"level": level}
        else:
            query = """
            MATCH (c:Community)
            RETURN c.id as id, c.level as level, c.size as size
            ORDER BY c.level, c.size DESC
            """
            params = {}

        return self._neo4j.run_query(query, params)

    def _format_nodes_for_prompt(self, nodes: List[Dict[str, Any]]) -> str:
        """Format nodes for LLM prompt."""
        if not nodes:
            return "No nodes in this community."

        formatted = []
        for node in nodes:
            props = node.get("properties", {})
            # Extract key properties
            desc = props.get("description", props.get("content", props.get("label", "")))
            if not desc:
                desc = props.get("scene_description", props.get("main_subject", ""))
            node_type = node.get("node_type", "Unknown")

            if desc:
                formatted.append(f"- [{node_type}] {desc[:100]}")
            else:
                formatted.append(f"- [{node_type}] {node.get('id', 'unknown')}")

        return "\n".join(formatted[:30])  # Limit for prompt size

    def _format_relationships_for_prompt(self, relationships: List[Dict[str, Any]]) -> str:
        """Format relationships for LLM prompt."""
        if not relationships:
            return "No internal relationships."

        formatted = []
        for rel in relationships:
            rel_type = rel.get("relationship", "RELATED")
            if rel_type in {"ALIGNED_TO", "MERGED_AS", "REFERS_TO", "GLOBAL_OF"}:
                rel_type = f"{rel_type} (cross-modal/global)"
            formatted.append(
                f"- {rel.get('source', '?')} --[{rel_type}]--> {rel.get('target', '?')}"
            )

        return "\n".join(formatted[:20])  # Limit for prompt size


# Singleton instance
_community_summarizer: Optional[CommunitySummarizer] = None


def get_community_summarizer() -> CommunitySummarizer:
    """Get the community summarizer singleton."""
    global _community_summarizer
    if _community_summarizer is None:
        _community_summarizer = CommunitySummarizer()
    return _community_summarizer
