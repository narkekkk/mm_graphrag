"""
Context Aggregator Service for multi-source context aggregation.

Aggregates context from global search, local search, path reasoning,
and cross-modal links for comprehensive answer generation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import structlog

from src.core.config import get_settings
from src.services.global_search import GlobalContext, CommunityMatch
from src.services.hybrid_search import LocalResult
from src.services.path_retriever import Path
from src.services.path_ranker import RankedPath
from src.services.cross_modal_linker import CrossModalLink

settings = get_settings()
logger = structlog.get_logger()


@dataclass
class AggregatedContext:
    """Aggregated context from all sources."""
    question: str

    # Global context (community summaries)
    global_summaries: List[str] = field(default_factory=list)
    total_creatives_analyzed: int = 0
    dominant_patterns: List[str] = field(default_factory=list)

    # Local context (specific nodes and data)
    local_nodes: List[Dict[str, Any]] = field(default_factory=list)
    local_creative_ids: List[str] = field(default_factory=list)

    # Path-based reasoning
    path_insights: List[str] = field(default_factory=list)
    reasoning_chains: List[str] = field(default_factory=list)

    # Cross-modal insights
    cross_modal_connections: List[Dict[str, Any]] = field(default_factory=list)
    visual_text_alignments: List[str] = field(default_factory=list)

    # Metadata
    sources_used: List[str] = field(default_factory=list)
    confidence: float = 0.0
    coverage_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "global_summaries": self.global_summaries,
            "total_creatives_analyzed": self.total_creatives_analyzed,
            "dominant_patterns": self.dominant_patterns,
            "local_nodes_count": len(self.local_nodes),
            "local_creative_ids": self.local_creative_ids,
            "path_insights": self.path_insights,
            "cross_modal_connections_count": len(self.cross_modal_connections),
            "sources_used": self.sources_used,
            "confidence": self.confidence,
            "coverage_score": self.coverage_score,
        }


class ContextAggregator:
    """
    Aggregates context from multiple sources for answer generation.

    Key features:
    - Merges global and local search results
    - Deduplicates information across sources
    - Resolves conflicts when sources disagree
    - Formats context for LLM consumption
    - Tracks source attribution
    """

    def __init__(
        self,
        max_global_summaries: int = 5,
        max_local_nodes: int = 20,
        max_paths: int = 10,
        max_cross_modal: int = 10,
    ):
        self._max_global = max_global_summaries
        self._max_local = max_local_nodes
        self._max_paths = max_paths
        self._max_cross_modal = max_cross_modal

    async def aggregate(
        self,
        question: str,
        global_context: Optional[GlobalContext] = None,
        local_results: Optional[LocalResult] = None,
        ranked_paths: Optional[List[RankedPath]] = None,
        cross_modal_links: Optional[List[CrossModalLink]] = None,
    ) -> AggregatedContext:
        """
        Aggregate context from all available sources.

        Args:
            question: The user's question
            global_context: Results from global/community search
            local_results: Results from local graph search
            ranked_paths: Ranked reasoning paths
            cross_modal_links: Visual-text cross-modal links

        Returns:
            AggregatedContext with all sources combined
        """
        logger.info("Aggregating context from multiple sources")

        ctx = AggregatedContext(question=question)
        sources_used = []

        # 1. Process global context
        if global_context and global_context.communities:
            self._add_global_context(ctx, global_context)
            sources_used.append("global_communities")

        # 2. Process local results
        if local_results and local_results.nodes:
            self._add_local_context(ctx, local_results)
            sources_used.append("local_graph")

        # 3. Process path insights
        if ranked_paths:
            self._add_path_insights(ctx, ranked_paths)
            sources_used.append("path_reasoning")

        # 4. Process cross-modal links
        if cross_modal_links:
            self._add_cross_modal_context(ctx, cross_modal_links)
            sources_used.append("cross_modal")

        ctx.sources_used = sources_used

        # Calculate confidence and coverage
        ctx.confidence = self._calculate_confidence(ctx)
        ctx.coverage_score = self._calculate_coverage(ctx)

        # Deduplicate across sources
        self._deduplicate(ctx)

        logger.info(
            f"Aggregated context from {len(sources_used)} sources, "
            f"confidence: {ctx.confidence:.2f}"
        )

        return ctx

    def _add_global_context(
        self,
        ctx: AggregatedContext,
        global_context: GlobalContext,
    ) -> None:
        """Add global/community context."""
        # Add community summaries
        for community in global_context.communities[:self._max_global]:
            summary = community.summary
            if community.main_theme:
                summary = f"[{community.main_theme}] {summary}"
            ctx.global_summaries.append(summary)

        ctx.total_creatives_analyzed = global_context.total_creatives_covered
        ctx.dominant_patterns = global_context.dominant_patterns[:10]

    def _add_local_context(
        self,
        ctx: AggregatedContext,
        local_results: LocalResult,
    ) -> None:
        """Add local graph context."""
        # Group nodes by creative for better organization
        by_creative: Dict[str, List[Dict]] = {}

        for node in local_results.nodes[:self._max_local]:
            creative_id = node.get("creative_id", "unknown")
            if creative_id not in by_creative:
                by_creative[creative_id] = []
            by_creative[creative_id].append(node)

        # Flatten back with creative grouping preserved
        for creative_id, nodes in by_creative.items():
            for node in nodes:
                ctx.local_nodes.append({
                    **node,
                    "_creative_id": creative_id,
                })

        ctx.local_creative_ids = local_results.creative_ids[:20]

    def _add_path_insights(
        self,
        ctx: AggregatedContext,
        ranked_paths: List[RankedPath],
    ) -> None:
        """Add path-based reasoning insights."""
        for ranked in ranked_paths[:self._max_paths]:
            # Create insight from path
            path = ranked.path
            path_str = path.to_string()

            # Add explanation if available
            if ranked.explanation:
                insight = f"{path_str} [{ranked.explanation}]"
            else:
                insight = path_str

            ctx.path_insights.append(insight)

            # Build reasoning chain
            chain = self._build_reasoning_chain(ranked)
            if chain:
                ctx.reasoning_chains.append(chain)

    def _build_reasoning_chain(self, ranked: RankedPath) -> str:
        """Build a reasoning chain from a ranked path."""
        path = ranked.path

        if len(path.nodes) < 2:
            return ""

        # Build chain from node types and relationships
        parts = []
        for i, node in enumerate(path.nodes):
            parts.append(node.node_type)
            if i < len(path.relationships):
                rel = path.relationships[i]
                parts.append(f"--{rel.rel_type}-->")

        return " ".join(parts)

    def _add_cross_modal_context(
        self,
        ctx: AggregatedContext,
        links: List[CrossModalLink],
    ) -> None:
        """Add cross-modal visual-text context."""
        for link in links[:self._max_cross_modal]:
            ctx.cross_modal_connections.append({
                "visual": link.visual_node_id,
                "text": link.text_node_id,
                "type": link.link_type,
                "alignment": link.semantic_alignment,
                "description": link.description,
            })

            # Create human-readable alignment
            alignment = (
                f"Visual '{link.visual_node_id}' {link.link_type} "
                f"text content (alignment: {link.semantic_alignment:.2f})"
            )
            ctx.visual_text_alignments.append(alignment)

    def _calculate_confidence(self, ctx: AggregatedContext) -> float:
        """Calculate overall confidence score."""
        scores = []

        # Global context confidence
        if ctx.global_summaries:
            scores.append(0.8)
            if ctx.total_creatives_analyzed > 50:
                scores.append(0.9)

        # Local context confidence
        if ctx.local_nodes:
            node_score = min(1.0, 0.5 + len(ctx.local_nodes) * 0.025)
            scores.append(node_score)

        # Path reasoning confidence
        if ctx.path_insights:
            scores.append(0.75)

        # Cross-modal confidence
        if ctx.cross_modal_connections:
            scores.append(0.7)

        if not scores:
            return 0.0

        return sum(scores) / len(scores)

    def _calculate_coverage(self, ctx: AggregatedContext) -> float:
        """Calculate coverage score (how much data we have)."""
        coverage = 0.0

        if ctx.global_summaries:
            coverage += 0.25
        if ctx.local_nodes:
            coverage += 0.25
        if ctx.path_insights:
            coverage += 0.25
        if ctx.cross_modal_connections:
            coverage += 0.25

        return coverage

    def _deduplicate(self, ctx: AggregatedContext) -> None:
        """Remove duplicate information across sources."""
        # Deduplicate patterns
        ctx.dominant_patterns = list(dict.fromkeys(ctx.dominant_patterns))

        # Deduplicate creative IDs
        ctx.local_creative_ids = list(dict.fromkeys(ctx.local_creative_ids))

        # Deduplicate path insights (by string similarity)
        seen_insights: Set[str] = set()
        unique_insights = []
        for insight in ctx.path_insights:
            normalized = insight.lower().strip()[:100]
            if normalized not in seen_insights:
                seen_insights.add(normalized)
                unique_insights.append(insight)
        ctx.path_insights = unique_insights

    def format_for_llm(
        self,
        ctx: AggregatedContext,
        max_tokens: int = 3000,
    ) -> str:
        """
        Format aggregated context for LLM prompt.

        Args:
            ctx: Aggregated context
            max_tokens: Approximate max tokens for context

        Returns:
            Formatted string for LLM consumption
        """
        sections = []

        # Global patterns section
        if ctx.global_summaries:
            sections.append("## Industry Patterns (Global Analysis)")
            sections.append(f"Based on analysis of {ctx.total_creatives_analyzed} creatives:")
            sections.append("")
            for i, summary in enumerate(ctx.global_summaries[:3]):
                sections.append(f"{i+1}. {summary}")
            sections.append("")
            if ctx.dominant_patterns:
                sections.append(f"Dominant patterns: {', '.join(ctx.dominant_patterns[:5])}")
            sections.append("")

        # Local data section
        if ctx.local_nodes:
            sections.append("## Specific Examples (Local Data)")
            sections.append("")

            # Group by node type for clarity
            by_type: Dict[str, List[Dict]] = {}
            for node in ctx.local_nodes[:15]:
                node_type = node.get("node_type", "Unknown")
                if node_type not in by_type:
                    by_type[node_type] = []
                by_type[node_type].append(node)

            for node_type, nodes in list(by_type.items())[:5]:
                sections.append(f"**{node_type}s:**")
                for node in nodes[:3]:
                    props = node.get("properties", {})
                    desc = props.get("description", props.get("content", ""))
                    if desc:
                        sections.append(f"  - {str(desc)[:100]}")
                sections.append("")

        # Path reasoning section
        if ctx.path_insights:
            sections.append("## Reasoning Paths")
            sections.append("")
            for i, insight in enumerate(ctx.path_insights[:5]):
                sections.append(f"{i+1}. {insight}")
            sections.append("")

        # Cross-modal section
        if ctx.visual_text_alignments:
            sections.append("## Visual-Text Connections")
            sections.append("")
            for alignment in ctx.visual_text_alignments[:5]:
                sections.append(f"- {alignment}")
            sections.append("")

        # Source attribution
        sections.append("---")
        sections.append(f"Sources: {', '.join(ctx.sources_used)}")
        sections.append(f"Confidence: {ctx.confidence:.0%}")

        result = "\n".join(sections)

        # Truncate if too long (rough token estimate)
        if len(result) > max_tokens * 4:
            result = result[:max_tokens * 4] + "\n... [truncated]"

        return result


# Singleton instance
_context_aggregator: Optional[ContextAggregator] = None


def get_context_aggregator() -> ContextAggregator:
    """Get the context aggregator singleton."""
    global _context_aggregator
    if _context_aggregator is None:
        _context_aggregator = ContextAggregator()
    return _context_aggregator
