"""Base RAG interface for unified pipeline comparison."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum
import time

from pydantic import BaseModel


class PipelineType(str, Enum):
    """Available RAG pipeline types."""
    GRAPH_RAG = "graph_rag"
    MM_GRAPH_RAG = "mm_graph_rag"


@dataclass
class QueryMetrics:
    """Metrics collected during query execution."""
    pipeline_type: PipelineType
    query: str
    execution_time_ms: float
    graph_traversal_steps: int = 0
    nodes_visited: int = 0
    context_chunks_retrieved: int = 0
    modalities_used: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    answer_grounding_score: float = 0.0
    block_link_rate: float = 0.0
    cmel_alignment_rate: float = 0.0
    multimodal_evidence_usage: float = 0.0
    paper_fallback_rate: float = 0.0
    reasoning_path: Optional[List[str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline_type": self.pipeline_type.value,
            "query": self.query,
            "execution_time_ms": self.execution_time_ms,
            "graph_traversal_steps": self.graph_traversal_steps,
            "nodes_visited": self.nodes_visited,
            "context_chunks_retrieved": self.context_chunks_retrieved,
            "modalities_used": self.modalities_used,
            "confidence_score": self.confidence_score,
            "answer_grounding_score": self.answer_grounding_score,
            "block_link_rate": self.block_link_rate,
            "cmel_alignment_rate": self.cmel_alignment_rate,
            "multimodal_evidence_usage": self.multimodal_evidence_usage,
            "paper_fallback_rate": self.paper_fallback_rate,
            "reasoning_path": self.reasoning_path,
        }


class QueryResult(BaseModel):
    """Unified query result from any pipeline."""
    answer: str
    success: bool
    pipeline_type: str
    result_count: int = 0
    raw_results: Optional[Any] = None
    reasoning_path: Optional[List[str]] = None
    visual_context: Optional[List[Dict]] = None  # For MMGraphRAG
    metrics: Optional[Dict] = None
    
    class Config:
        extra = "allow"


class BaseRAGPipeline(ABC):
    """Abstract base class for RAG pipelines."""
    
    @property
    @abstractmethod
    def pipeline_type(self) -> PipelineType:
        """Return the type of this pipeline."""
        pass
    
    @abstractmethod
    async def query(
        self,
        question: str,
        return_reasoning: bool = False,
        return_raw_results: bool = False,
        **kwargs,
    ) -> QueryResult:
        """
        Execute a natural language query.
        
        Args:
            question: Natural language question
            return_reasoning: Include reasoning/traversal path
            return_raw_results: Include raw query results
            
        Returns:
            QueryResult with answer and metadata
        """
        pass
    
    @abstractmethod
    async def build_knowledge_graph(
        self,
        creative_id: str,
        extracted_assets: Any,
        visual_data: Optional[bytes] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Build knowledge graph from extracted assets.
        
        Args:
            creative_id: ID of the creative
            extracted_assets: Assets extracted from the creative
            visual_data: Raw visual data (for MMGraphRAG scene graph)
            
        Returns:
            Statistics about created nodes/relationships
        """
        pass
    
    @abstractmethod
    async def get_similar_patterns(
        self,
        creative_id: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Find creatives with similar patterns.
        
        Args:
            creative_id: Reference creative ID
            limit: Maximum results
            
        Returns:
            List of similar creatives with similarity info
        """
        pass
    
    def _create_metrics(
        self,
        query: str,
        start_time: float,
        **extra_metrics,
    ) -> QueryMetrics:
        """Create metrics for a query execution."""
        return QueryMetrics(
            pipeline_type=self.pipeline_type,
            query=query,
            execution_time_ms=(time.time() - start_time) * 1000,
            **extra_metrics,
        )


class PipelineComparison(BaseModel):
    """Result of comparing two pipeline outputs."""
    query: str
    graph_rag_result: Optional[QueryResult] = None
    mm_graph_rag_result: Optional[QueryResult] = None
    
    # Comparison metrics
    execution_time_diff_ms: float = 0.0
    answer_similarity: float = 0.0  # Semantic similarity of answers
    result_overlap: float = 0.0  # Overlap in retrieved results
    
    # Qualitative assessment
    graph_rag_unique_insights: List[str] = []
    mm_graph_rag_unique_insights: List[str] = []
    visual_context_contribution: Optional[str] = None
