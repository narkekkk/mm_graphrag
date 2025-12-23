"""GraphRAG adapter implementing the unified RAG interface."""

import time
from typing import Any, Dict, List, Optional

import structlog

from src.services.base_rag import (
    BaseRAGPipeline,
    PipelineType,
    QueryResult,
    QueryMetrics,
)
from src.services.graph_rag import GraphRAGService, get_graph_rag_service
from src.services.graph_builder import GraphBuilder, get_graph_builder
from src.models.asset import ExtractedAssets

logger = structlog.get_logger()


class GraphRAGAdapter(BaseRAGPipeline):
    """
    Adapter wrapping the existing GraphRAG implementation.
    
    Implements the unified BaseRAGPipeline interface for comparison
    with other pipeline implementations (e.g., MMGraphRAG).
    """
    
    def __init__(self):
        self._graph_rag = get_graph_rag_service()
        self._graph_builder = get_graph_builder()
    
    @property
    def pipeline_type(self) -> PipelineType:
        return PipelineType.GRAPH_RAG
    
    async def query(
        self,
        question: str,
        return_reasoning: bool = False,
        return_raw_results: bool = False,
        **kwargs,
    ) -> QueryResult:
        """
        Execute a natural language query using GraphRAG.
        
        The pipeline:
        1. Convert question to Cypher query
        2. Execute against Neo4j
        3. Generate natural language answer
        """
        start_time = time.time()
        
        # Execute the underlying GraphRAG query
        result = await self._graph_rag.query(
            question=question,
            return_cypher=return_reasoning,
            return_raw_results=return_raw_results,
        )
        
        # Build reasoning path from Cypher if available
        reasoning_path = None
        if return_reasoning and result.get("cypher"):
            reasoning_path = [
                f"Generated Cypher: {result['cypher']}",
                f"Executed against Neo4j knowledge graph",
                f"Retrieved {result.get('result_count', 0)} matching records",
            ]
        
        # Create metrics
        metrics = self._create_metrics(
            query=question,
            start_time=start_time,
            nodes_visited=result.get("result_count", 0),
            modalities_used=["text"],  # GraphRAG is text-based
            confidence_score=1.0 if result.get("success") else 0.0,
            reasoning_path=reasoning_path,
        )
        
        return QueryResult(
            answer=result.get("answer", ""),
            success=result.get("success", False),
            pipeline_type=self.pipeline_type.value,
            result_count=result.get("result_count", 0),
            raw_results=result.get("raw_results"),
            reasoning_path=reasoning_path,
            visual_context=None,  # GraphRAG doesn't use visual context
            metrics=metrics.to_dict(),
            cypher=result.get("cypher"),  # Extra field for GraphRAG
        )
    
    async def build_knowledge_graph(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        visual_data: Optional[bytes] = None,
        file_name: str = "",
        media_type: str = "video",
        source: str = "upload",
        competitor_id: Optional[str] = None,
        competitor_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Build knowledge graph from extracted assets.
        
        Note: visual_data is ignored in GraphRAG - it only uses
        the text-based extracted assets.
        """
        if visual_data:
            logger.debug("GraphRAG ignores raw visual_data, using extracted assets only")
        
        stats = await self._graph_builder.build_creative_graph(
            creative_id=creative_id,
            file_name=file_name,
            media_type=media_type,
            source=source,
            extracted=extracted_assets,
            competitor_id=competitor_id,
            competitor_name=competitor_name,
        )
        
        return {
            "pipeline": self.pipeline_type.value,
            "creative_id": creative_id,
            **stats,
        }
    
    async def get_similar_patterns(
        self,
        creative_id: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find creatives with similar patterns using graph structure."""
        result = await self._graph_rag.find_similar_creatives(
            creative_id=creative_id,
            limit=limit,
        )
        
        similar = result.get("similar_creatives", [])
        return [
            {
                "creative_id": item.get("creative_id"),
                "file_name": item.get("file_name"),
                "similarity_score": item.get("similarity", 0),
                "similarity_type": "graph_structure",
                "matching_patterns": [],  # Could be enhanced
            }
            for item in similar
        ]
    
    # Additional GraphRAG-specific methods
    
    async def get_hook_distribution(self, competitor_id: Optional[str] = None) -> Dict:
        """Get distribution of hook types."""
        return await self._graph_rag.get_hook_distribution(competitor_id)
    
    async def get_emotion_patterns(self, competitor_id: Optional[str] = None) -> Dict:
        """Get emotion patterns across creatives."""
        return await self._graph_rag.get_emotion_patterns(competitor_id)
    
    async def get_hook_emotion_correlation(self) -> Dict:
        """Find which hook types correlate with which emotions."""
        return await self._graph_rag.get_hook_emotion_correlation()
    
    async def compare_competitors(self, competitor_ids: List[str]) -> Dict:
        """Compare strategies between competitors."""
        return await self._graph_rag.get_competitor_comparison(competitor_ids)
    
    async def get_trending_patterns(self) -> Dict:
        """Get most common patterns across all creatives."""
        return await self._graph_rag.get_trending_patterns()


# Singleton instance
_graph_rag_adapter: Optional[GraphRAGAdapter] = None


def get_graph_rag_adapter() -> GraphRAGAdapter:
    """Get the GraphRAG adapter singleton."""
    global _graph_rag_adapter
    if _graph_rag_adapter is None:
        _graph_rag_adapter = GraphRAGAdapter()
    return _graph_rag_adapter

