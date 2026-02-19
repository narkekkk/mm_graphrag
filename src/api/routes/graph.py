"""GraphRAG API routes for natural language queries over knowledge graph."""

from typing import Any, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from src.core.config import get_settings
from src.core.dependencies import get_db
from src.db.postgres import Creative
from src.services.graph_rag import get_graph_rag_service
from src.services.mm_graph_rag import get_mm_graph_rag_service
from src.services.graph_builder import get_graph_builder
from src.db.neo4j import get_neo4j_client

router = APIRouter()
logger = structlog.get_logger()
settings = get_settings()


class GraphQuery(BaseModel):
    """Natural language query for the knowledge graph."""
    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Natural language question about creatives",
        examples=[
            "What hook types does competitor X use most?",
            "Which emotions are most common in video creatives?",
            "Compare strategies between competitor A and B",
        ]
    )
    return_cypher: bool = Field(
        default=False,
        description="Include generated Cypher query in response"
    )
    return_raw_results: bool = Field(
        default=False,
        description="Include raw query results in response"
    )
    return_reasoning: bool = Field(
        default=False,
        description="Include reasoning path (for paper MMGraphRAG mode)"
    )


class GraphQueryResponse(BaseModel):
    """Response from GraphRAG query."""
    answer: str
    success: bool
    result_count: Optional[int] = None
    cypher: Optional[str] = None
    raw_results: Optional[Any] = None


class CypherQuery(BaseModel):
    """Direct Cypher query (for advanced users)."""
    cypher: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Cypher query to execute"
    )


class GraphStats(BaseModel):
    """Statistics about the knowledge graph."""
    node_counts: dict
    total_nodes: int
    is_connected: bool


@router.post("/graph/query", response_model=GraphQueryResponse)
async def query_graph(
    query: GraphQuery,
    mode: str = Query(
        default="auto",
        pattern="^(auto|legacy|paper)$",
        description="Query backend mode: auto|legacy|paper",
    ),
    db: AsyncSession = Depends(get_db),
):
    """
    Query the knowledge graph using natural language.
    
    The system will:
    1. Convert your question to a Cypher query
    2. Execute the query against Neo4j
    3. Generate a natural language answer from results
    
    Example questions:
    - "What hook types are most effective?"
    - "Which competitors use fear-based marketing?"
    - "Show me creatives with female speakers using smartphones"
    - "Compare hook strategies between competitor A and B"
    """
    try:
        if mode == "auto":
            auto_policy = (settings.paper_query_auto_policy or "").lower()
            if auto_policy == "paper_first":
                mode = "paper"
            elif auto_policy == "legacy_first":
                mode = "legacy"
            elif auto_policy == "prefer_paper_when_mmkg_indexed":
                indexed_count = await db.scalar(
                    select(func.count(Creative.id)).where(Creative.mmkg_status == "indexed")
                )
                avg_quality_raw = await db.scalar(
                    select(func.avg(Creative.mmkg_quality_score)).where(
                        Creative.mmkg_quality_score.is_not(None)
                    )
                )
                avg_quality = float(avg_quality_raw) if avg_quality_raw is not None else None
                quality_gate = max(0.45, settings.paper_block_link_threshold * 0.8)
                if (indexed_count or 0) > 0 and (avg_quality is None or avg_quality >= quality_gate):
                    mode = "paper"
                else:
                    mode = "legacy"
            else:
                mode = "paper" if (settings.ingestion_pipeline_mode or "").lower() == "paper" else "legacy"

        if mode == "paper":
            mm_graph_rag = get_mm_graph_rag_service()
            result = await mm_graph_rag.query(
                question=query.question,
                return_reasoning=query.return_reasoning,
                return_raw_results=query.return_raw_results,
                use_full_pipeline=True,
            )
            return GraphQueryResponse(
                answer=result.answer,
                success=result.success,
                result_count=result.result_count,
                cypher=None,
                raw_results=result.raw_results,
            )

        graph_rag = get_graph_rag_service()
        legacy_result = await graph_rag.query(
            question=query.question,
            return_cypher=query.return_cypher,
            return_raw_results=query.return_raw_results,
        )
        return GraphQueryResponse(
            answer=legacy_result["answer"],
            success=legacy_result["success"],
            result_count=legacy_result.get("result_count"),
            cypher=legacy_result.get("cypher"),
            raw_results=legacy_result.get("raw_results"),
        )
        
    except Exception as e:
        logger.error(f"GraphRAG query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}",
        )


@router.post("/graph/cypher", response_model=List[dict])
async def execute_cypher(query: CypherQuery):
    """
    Execute a raw Cypher query (for advanced users).
    
    Use this endpoint if you know Cypher and want direct control.
    Results are limited to 100 records.
    """
    neo4j = get_neo4j_client()
    
    # Basic safety check
    cypher_lower = query.cypher.lower()
    if any(keyword in cypher_lower for keyword in ["delete", "remove", "drop", "create", "merge", "set"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Write operations are not allowed through this endpoint",
        )
    
    try:
        results = neo4j.run_query(query.cypher)
        return results[:100]  # Limit results
        
    except Exception as e:
        logger.error(f"Cypher query failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Query failed: {str(e)}",
        )


@router.get("/graph/stats", response_model=GraphStats)
async def get_graph_stats():
    """Get statistics about the knowledge graph."""
    neo4j = get_neo4j_client()
    
    try:
        node_counts = neo4j.get_graph_stats()
        total = sum(node_counts.values())
        
        return GraphStats(
            node_counts=node_counts,
            total_nodes=total,
            is_connected=neo4j.verify_connectivity(),
        )
        
    except Exception as e:
        logger.error(f"Failed to get graph stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get stats: {str(e)}",
        )


@router.get("/graph/hooks/distribution")
async def get_hook_distribution(
    competitor_id: Optional[UUID] = Query(default=None, description="Filter by competitor"),
):
    """Get distribution of hook types across creatives."""
    graph_rag = get_graph_rag_service()
    
    try:
        result = await graph_rag.get_hook_distribution(
            competitor_id=str(competitor_id) if competitor_id else None
        )
        return result
        
    except Exception as e:
        logger.error(f"Failed to get hook distribution: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/graph/emotions/patterns")
async def get_emotion_patterns(
    competitor_id: Optional[UUID] = Query(default=None, description="Filter by competitor"),
):
    """Get emotion patterns across creatives."""
    graph_rag = get_graph_rag_service()
    
    try:
        result = await graph_rag.get_emotion_patterns(
            competitor_id=str(competitor_id) if competitor_id else None
        )
        return result
        
    except Exception as e:
        logger.error(f"Failed to get emotion patterns: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/graph/correlations/hook-emotion")
async def get_hook_emotion_correlation():
    """Find correlations between hook types and emotions."""
    graph_rag = get_graph_rag_service()
    
    try:
        result = await graph_rag.get_hook_emotion_correlation()
        return result
        
    except Exception as e:
        logger.error(f"Failed to get correlations: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/graph/competitors/compare")
async def compare_competitors(
    competitor_ids: List[UUID] = Query(..., description="Competitor IDs to compare"),
):
    """Compare creative strategies between competitors."""
    if len(competitor_ids) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least 2 competitors required for comparison",
        )
    
    graph_rag = get_graph_rag_service()
    
    try:
        result = await graph_rag.get_competitor_comparison(
            competitor_ids=[str(cid) for cid in competitor_ids]
        )
        return result
        
    except Exception as e:
        logger.error(f"Failed to compare competitors: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/graph/creatives/{creative_id}/similar")
async def find_similar_creatives(
    creative_id: UUID,
    limit: int = Query(default=5, ge=1, le=20),
):
    """Find creatives with similar patterns to a given creative."""
    graph_rag = get_graph_rag_service()
    
    try:
        result = await graph_rag.find_similar_creatives(
            creative_id=str(creative_id),
            limit=limit,
        )
        return result
        
    except Exception as e:
        logger.error(f"Failed to find similar creatives: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/graph/creatives/{creative_id}/subgraph")
async def get_creative_subgraph(creative_id: UUID):
    """Get the full knowledge subgraph for a creative."""
    neo4j = get_neo4j_client()
    
    try:
        results = neo4j.get_creative_subgraph(str(creative_id))
        
        if not results:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Creative not found in graph",
            )
        
        return {"subgraph": results}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get creative subgraph: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.get("/graph/trending")
async def get_trending_patterns():
    """Get trending patterns across all creatives."""
    graph_rag = get_graph_rag_service()
    
    try:
        result = await graph_rag.get_trending_patterns()
        return result
        
    except Exception as e:
        logger.error(f"Failed to get trending patterns: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@router.post("/graph/initialize")
async def initialize_graph_schema():
    """Initialize the graph schema (indexes and constraints)."""
    graph_builder = get_graph_builder()
    
    try:
        await graph_builder.initialize()
        return {"status": "success", "message": "Graph schema initialized"}
        
    except Exception as e:
        logger.error(f"Failed to initialize graph: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
