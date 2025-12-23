"""Search API routes for semantic search and asset discovery."""

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from src.core.dependencies import get_db
from src.db.postgres import Asset, Creative
from src.models.asset import AssetResponse, AssetType
from src.services.embedder import get_embedding_service

router = APIRouter()
logger = structlog.get_logger()


class SearchQuery(BaseModel):
    """Search query parameters."""
    query: str = Field(..., min_length=1, max_length=1000, description="Search query text")
    limit: int = Field(default=20, ge=1, le=100, description="Maximum results to return")
    asset_type: Optional[AssetType] = Field(default=None, description="Filter by asset type")
    tags: Optional[List[str]] = Field(default=None, description="Filter by normalized tags")
    score_threshold: Optional[float] = Field(
        default=None, 
        ge=0.0, 
        le=1.0,
        description="Minimum similarity score"
    )
    competitor_id: Optional[UUID] = Field(default=None, description="Filter by competitor")


class SearchResult(BaseModel):
    """A single search result."""
    asset_id: str
    creative_id: str
    asset_type: str
    description: str
    normalized_tags: List[str]
    similarity_score: float
    creative_file_path: Optional[str] = None
    creative_file_name: Optional[str] = None
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None


class SearchResponse(BaseModel):
    """Search response with results and metadata."""
    query: str
    results: List[SearchResult]
    total_results: int
    

class SimilarAssetsRequest(BaseModel):
    """Request for finding similar assets."""
    asset_id: UUID
    limit: int = Field(default=10, ge=1, le=50)
    exclude_same_creative: bool = Field(default=True)


class AssetCluster(BaseModel):
    """A cluster of similar assets."""
    cluster_id: int
    size: int
    representative_description: str
    asset_ids: List[str]
    common_tags: List[str]


@router.post("/search", response_model=SearchResponse)
async def semantic_search(
    search: SearchQuery,
    db: AsyncSession = Depends(get_db),
):
    """
    Perform semantic search across all assets.
    
    Uses embeddings to find semantically similar assets based on the query text.
    Supports filtering by asset type, tags, and minimum similarity score.
    """
    embedding_service = get_embedding_service()
    
    try:
        # Perform vector search
        results = await embedding_service.search_similar(
            query=search.query,
            limit=search.limit,
            asset_type=search.asset_type.value if search.asset_type else None,
            tags=search.tags,
            score_threshold=search.score_threshold,
        )
        
        # Enrich results with creative info
        search_results = []
        for result in results:
            payload = result["payload"]
            creative_id = payload.get("creative_id")
            
            # Get creative info
            creative_info = None
            if creative_id:
                creative_result = await db.execute(
                    select(Creative).where(Creative.id == UUID(creative_id))
                )
                creative = creative_result.scalar_one_or_none()
                if creative:
                    # Apply competitor filter if specified
                    if search.competitor_id and creative.competitor_id != search.competitor_id:
                        continue
                    creative_info = creative
            
            search_results.append(SearchResult(
                asset_id=payload.get("asset_id", ""),
                creative_id=creative_id or "",
                asset_type=payload.get("asset_type", ""),
                description=payload.get("description", ""),
                normalized_tags=payload.get("normalized_tags", []),
                similarity_score=result["score"],
                creative_file_path=creative_info.file_path if creative_info else None,
                creative_file_name=creative_info.file_name if creative_info else None,
                timestamp_start=payload.get("timestamp_start"),
                timestamp_end=payload.get("timestamp_end"),
            ))
        
        return SearchResponse(
            query=search.query,
            results=search_results,
            total_results=len(search_results),
        )
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {str(e)}",
        )


@router.get("/search/quick", response_model=SearchResponse)
async def quick_search(
    q: str = Query(..., min_length=1, max_length=500, description="Search query"),
    limit: int = Query(default=10, ge=1, le=50),
    asset_type: Optional[AssetType] = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    """
    Quick semantic search with GET parameters.
    
    Simpler interface for basic searches.
    """
    search = SearchQuery(
        query=q,
        limit=limit,
        asset_type=asset_type,
    )
    return await semantic_search(search, db)


@router.post("/search/similar", response_model=List[SearchResult])
async def find_similar_assets(
    request: SimilarAssetsRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Find assets similar to a given asset.
    
    Useful for discovering patterns across different creatives.
    """
    embedding_service = get_embedding_service()
    
    try:
        results = await embedding_service.find_similar_assets(
            asset_id=str(request.asset_id),
            limit=request.limit,
            exclude_same_creative=request.exclude_same_creative,
        )
        
        # Enrich results
        search_results = []
        for result in results:
            payload = result["payload"]
            creative_id = payload.get("creative_id")
            
            creative_info = None
            if creative_id:
                creative_result = await db.execute(
                    select(Creative).where(Creative.id == UUID(creative_id))
                )
                creative_info = creative_result.scalar_one_or_none()
            
            search_results.append(SearchResult(
                asset_id=payload.get("asset_id", ""),
                creative_id=creative_id or "",
                asset_type=payload.get("asset_type", ""),
                description=payload.get("description", ""),
                normalized_tags=payload.get("normalized_tags", []),
                similarity_score=result["score"],
                creative_file_path=creative_info.file_path if creative_info else None,
                creative_file_name=creative_info.file_name if creative_info else None,
            ))
        
        return search_results
        
    except Exception as e:
        logger.error(f"Similar search failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Similar search failed: {str(e)}",
        )


@router.get("/assets/{asset_id}", response_model=AssetResponse)
async def get_asset(
    asset_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get a specific asset by ID."""
    result = await db.execute(
        select(Asset).where(Asset.id == asset_id)
    )
    asset = result.scalar_one_or_none()
    
    if not asset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Asset not found",
        )
    
    return AssetResponse(
        id=asset.id,
        creative_id=asset.creative_id,
        asset_type=AssetType(asset.asset_type),
        raw_description=asset.raw_description,
        normalized_tags=asset.normalized_tags,
        embedding_id=asset.embedding_id,
        timestamp_start=asset.timestamp_start,
        timestamp_end=asset.timestamp_end,
        confidence=asset.confidence,
        created_at=asset.created_at,
    )


@router.get("/assets/by-creative/{creative_id}", response_model=List[AssetResponse])
async def get_assets_by_creative(
    creative_id: UUID,
    asset_type: Optional[AssetType] = None,
    db: AsyncSession = Depends(get_db),
):
    """Get all assets for a specific creative."""
    query = select(Asset).where(Asset.creative_id == creative_id)
    
    if asset_type:
        query = query.where(Asset.asset_type == asset_type.value)
    
    query = query.order_by(Asset.timestamp_start.nullsfirst(), Asset.created_at)
    
    result = await db.execute(query)
    assets = result.scalars().all()
    
    return [
        AssetResponse(
            id=asset.id,
            creative_id=asset.creative_id,
            asset_type=AssetType(asset.asset_type),
            raw_description=asset.raw_description,
            normalized_tags=asset.normalized_tags,
            embedding_id=asset.embedding_id,
            timestamp_start=asset.timestamp_start,
            timestamp_end=asset.timestamp_end,
            confidence=asset.confidence,
            created_at=asset.created_at,
        )
        for asset in assets
    ]


@router.get("/assets/by-tag/{tag}", response_model=List[AssetResponse])
async def get_assets_by_tag(
    tag: str,
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    """Get all assets with a specific normalized tag."""
    result = await db.execute(
        select(Asset)
        .where(Asset.normalized_tags.contains([tag]))
        .limit(limit)
    )
    assets = result.scalars().all()
    
    return [
        AssetResponse(
            id=asset.id,
            creative_id=asset.creative_id,
            asset_type=AssetType(asset.asset_type),
            raw_description=asset.raw_description,
            normalized_tags=asset.normalized_tags,
            embedding_id=asset.embedding_id,
            timestamp_start=asset.timestamp_start,
            timestamp_end=asset.timestamp_end,
            confidence=asset.confidence,
            created_at=asset.created_at,
        )
        for asset in assets
    ]


@router.get("/tags/popular", response_model=List[dict])
async def get_popular_tags(
    asset_type: Optional[AssetType] = None,
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """
    Get most popular normalized tags.
    
    Useful for understanding common patterns across creatives.
    """
    from sqlalchemy import func, text
    
    # Use unnest to expand array and count occurrences
    query = text("""
        SELECT tag, COUNT(*) as count
        FROM assets, unnest(normalized_tags) as tag
        WHERE (:asset_type IS NULL OR asset_type = :asset_type)
        GROUP BY tag
        ORDER BY count DESC
        LIMIT :limit
    """)
    
    result = await db.execute(
        query,
        {
            "asset_type": asset_type.value if asset_type else None,
            "limit": limit,
        }
    )
    
    return [
        {"tag": row[0], "count": row[1]}
        for row in result.fetchall()
    ]

