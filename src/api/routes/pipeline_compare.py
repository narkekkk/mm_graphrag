"""API routes for pipeline comparison and A/B testing."""

from typing import Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field
import structlog

from src.services.base_rag import PipelineType, QueryResult, PipelineComparison
from src.services.pipeline_manager import get_pipeline_manager

router = APIRouter()
logger = structlog.get_logger()


# ============================================================================
# REQUEST/RESPONSE MODELS
# ============================================================================

class PipelineQuery(BaseModel):
    """Query for a specific pipeline."""
    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Natural language question",
        examples=[
            "What visual elements appear most often with high engagement?",
            "How do competitor hooks correlate with emotional responses?",
            "What cross-modal patterns exist between speakers and products?",
        ]
    )
    pipeline: str = Field(
        default="graph_rag",
        description="Pipeline to use: 'graph_rag' or 'mm_graph_rag'"
    )
    return_reasoning: bool = Field(
        default=False,
        description="Include reasoning/traversal path"
    )
    return_raw_results: bool = Field(
        default=False,
        description="Include raw query results"
    )
    creative_id: Optional[UUID] = Field(
        default=None,
        description="Limit query to specific creative"
    )


class CompareQuery(BaseModel):
    """Query for comparing both pipelines."""
    question: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Natural language question to test on both pipelines",
    )
    return_reasoning: bool = Field(
        default=True,
        description="Include reasoning paths from both pipelines"
    )
    return_raw_results: bool = Field(
        default=False,
        description="Include raw results from both pipelines"
    )
    analyze_differences: bool = Field(
        default=True,
        description="Use LLM to analyze differences between answers"
    )
    creative_id: Optional[UUID] = Field(
        default=None,
        description="Limit query to specific creative"
    )


class BatchCompareQuery(BaseModel):
    """Batch of queries for comprehensive comparison."""
    questions: List[str] = Field(
        ...,
        min_items=1,
        max_items=10,
        description="List of questions to test"
    )
    analyze_differences: bool = Field(
        default=True,
        description="Analyze differences for each query"
    )


class ComparisonSummary(BaseModel):
    """Summary of batch comparison results."""
    total_queries: int
    graph_rag_wins: int
    mm_graph_rag_wins: int
    ties: int
    avg_similarity: float
    avg_time_diff_ms: float
    visual_context_valuable_count: int
    recommendations: List[str]


# ============================================================================
# ENDPOINTS
# ============================================================================

@router.post("/pipeline/query", response_model=dict)
async def query_pipeline(query: PipelineQuery):
    """
    Query a specific RAG pipeline.
    
    Choose between:
    - **graph_rag**: Standard GraphRAG using Neo4j knowledge graph
    - **mm_graph_rag**: Multimodal GraphRAG with visual scene understanding
    """
    manager = get_pipeline_manager()
    
    # Validate pipeline type
    try:
        pipeline_type = PipelineType(query.pipeline)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid pipeline: {query.pipeline}. Use 'graph_rag' or 'mm_graph_rag'",
        )
    
    try:
        result = await manager.query(
            question=query.question,
            pipeline_type=pipeline_type,
            return_reasoning=query.return_reasoning,
            return_raw_results=query.return_raw_results,
            creative_id=str(query.creative_id) if query.creative_id else None,
        )
        
        return result.model_dump()
        
    except Exception as e:
        logger.error(f"Pipeline query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}",
        )


@router.post("/pipeline/query-all", response_model=Dict[str, dict])
async def query_all_pipelines(query: PipelineQuery):
    """
    Query ALL available pipelines in parallel.
    
    Returns results from both GraphRAG and MMGraphRAG for comparison.
    """
    manager = get_pipeline_manager()
    
    try:
        results = await manager.query_all(
            question=query.question,
            return_reasoning=query.return_reasoning,
            return_raw_results=query.return_raw_results,
            creative_id=str(query.creative_id) if query.creative_id else None,
        )
        
        return {k: v.model_dump() for k, v in results.items()}
        
    except Exception as e:
        logger.error(f"Query all pipelines failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}",
        )


@router.post("/pipeline/compare", response_model=dict)
async def compare_pipelines(query: CompareQuery):
    """
    Run A/B comparison between GraphRAG and MMGraphRAG.
    
    This endpoint:
    1. Runs the same query on both pipelines in parallel
    2. Compares execution times
    3. Optionally analyzes answer differences using LLM
    4. Returns insights about each pipeline's strengths
    
    Use this to evaluate which pipeline works better for different query types.
    """
    manager = get_pipeline_manager()
    
    try:
        comparison = await manager.compare_pipelines(
            question=query.question,
            return_reasoning=query.return_reasoning,
            return_raw_results=query.return_raw_results,
            analyze_differences=query.analyze_differences,
            creative_id=str(query.creative_id) if query.creative_id else None,
        )
        
        return comparison.model_dump()
        
    except Exception as e:
        logger.error(f"Pipeline comparison failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Comparison failed: {str(e)}",
        )


@router.post("/pipeline/compare-batch", response_model=dict)
async def batch_compare_pipelines(batch: BatchCompareQuery):
    """
    Run batch A/B comparison with multiple questions.
    
    Useful for comprehensive evaluation across different query types:
    - Pattern discovery queries
    - Competitor analysis
    - Visual element queries
    - Cross-modal relationship queries
    
    Returns individual comparisons plus aggregate statistics.
    """
    manager = get_pipeline_manager()
    
    comparisons = []
    
    for question in batch.questions:
        try:
            comparison = await manager.compare_pipelines(
                question=question,
                analyze_differences=batch.analyze_differences,
            )
            comparisons.append(comparison)
        except Exception as e:
            logger.error(f"Failed comparison for '{question}': {e}")
            comparisons.append(PipelineComparison(
                query=question,
                graph_rag_result=None,
                mm_graph_rag_result=None,
            ))
    
    # Calculate summary statistics
    summary = _calculate_comparison_summary(comparisons)
    
    return {
        "comparisons": [c.model_dump() for c in comparisons],
        "summary": summary.model_dump(),
    }


@router.get("/pipeline/metrics")
async def get_pipeline_metrics():
    """
    Get aggregated metrics from all pipeline runs.
    
    Useful for:
    - Performance monitoring
    - Pipeline selection optimization
    - Identifying bottlenecks
    """
    manager = get_pipeline_manager()
    return manager.get_metrics_summary()


@router.post("/pipeline/metrics/clear")
async def clear_pipeline_metrics():
    """Clear accumulated metrics history."""
    manager = get_pipeline_manager()
    manager.clear_metrics()
    return {"status": "success", "message": "Metrics cleared"}


@router.get("/pipeline/available")
async def get_available_pipelines():
    """
    Get list of available pipelines and their capabilities.
    """
    return {
        "pipelines": [
            {
                "id": "graph_rag",
                "name": "GraphRAG",
                "description": "Standard knowledge graph RAG using Neo4j",
                "modalities": ["text"],
                "best_for": [
                    "Structured pattern queries",
                    "Competitor comparison",
                    "Hook/emotion analysis",
                    "Fast responses",
                ],
                "limitations": [
                    "No visual understanding",
                    "Text-only context",
                ],
            },
            {
                "id": "mm_graph_rag",
                "name": "MMGraphRAG",
                "description": "Multimodal GraphRAG with scene graph extraction",
                "modalities": ["text", "visual"],
                "best_for": [
                    "Visual element analysis",
                    "Cross-modal pattern discovery",
                    "Scene composition queries",
                    "Visual-text alignment",
                ],
                "limitations": [
                    "Slower processing (scene extraction)",
                    "Requires visual data for full benefit",
                ],
            },
        ],
        "recommendation": {
            "default": "graph_rag",
            "visual_queries": "mm_graph_rag",
            "comprehensive": "compare",
        },
    }


@router.get("/pipeline/sample-queries")
async def get_sample_comparison_queries():
    """
    Get sample queries optimized for pipeline comparison.
    
    These queries highlight differences between GraphRAG and MMGraphRAG.
    """
    return {
        "queries": [
            {
                "question": "What hook strategies are most effective with female speakers?",
                "expected_difference": "GraphRAG focuses on graph structure; MMGraphRAG adds visual speaker analysis",
                "category": "speaker_analysis",
            },
            {
                "question": "How do visual elements reinforce the CTA message?",
                "expected_difference": "MMGraphRAG will identify visual-text alignment; GraphRAG limited to text",
                "category": "cross_modal",
            },
            {
                "question": "Which competitors use similar product showcase styles?",
                "expected_difference": "MMGraphRAG can compare visual styles; GraphRAG compares metadata only",
                "category": "visual_comparison",
            },
            {
                "question": "What emotional journey do viewers experience through the creative?",
                "expected_difference": "MMGraphRAG tracks visual cues + text; GraphRAG uses text-extracted emotions",
                "category": "emotional_analysis",
            },
            {
                "question": "Compare hook effectiveness across all creatives",
                "expected_difference": "Similar results; GraphRAG may be faster for pure hook analysis",
                "category": "pattern_analysis",
            },
        ],
    }


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def _calculate_comparison_summary(comparisons: List[PipelineComparison]) -> ComparisonSummary:
    """Calculate aggregate statistics from batch comparison."""
    total = len(comparisons)
    graph_wins = 0
    mm_wins = 0
    ties = 0
    similarities = []
    time_diffs = []
    visual_valuable = 0
    
    for comp in comparisons:
        # Determine winner based on similarity and unique insights
        if comp.answer_similarity > 0.9:
            ties += 1
        elif len(comp.mm_graph_rag_unique_insights) > len(comp.graph_rag_unique_insights):
            mm_wins += 1
        elif len(comp.graph_rag_unique_insights) > len(comp.mm_graph_rag_unique_insights):
            graph_wins += 1
        else:
            ties += 1
        
        similarities.append(comp.answer_similarity)
        time_diffs.append(comp.execution_time_diff_ms)
        
        if comp.visual_context_contribution:
            visual_valuable += 1
    
    # Generate recommendations
    recommendations = []
    if mm_wins > graph_wins:
        recommendations.append("MMGraphRAG shows stronger results for this query set")
    elif graph_wins > mm_wins:
        recommendations.append("GraphRAG is sufficient for most queries in this set")
    else:
        recommendations.append("Both pipelines perform similarly; choose based on speed requirements")
    
    if visual_valuable > total / 2:
        recommendations.append("Visual context adds significant value; prefer MMGraphRAG for production")
    
    avg_time_diff = sum(time_diffs) / len(time_diffs) if time_diffs else 0
    if avg_time_diff > 500:
        recommendations.append(f"MMGraphRAG adds ~{avg_time_diff:.0f}ms overhead; consider for critical queries only")
    
    return ComparisonSummary(
        total_queries=total,
        graph_rag_wins=graph_wins,
        mm_graph_rag_wins=mm_wins,
        ties=ties,
        avg_similarity=sum(similarities) / len(similarities) if similarities else 0,
        avg_time_diff_ms=avg_time_diff,
        visual_context_valuable_count=visual_valuable,
        recommendations=recommendations,
    )

