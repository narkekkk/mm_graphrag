"""Analytics API routes for insights and pattern discovery."""

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from src.core.dependencies import get_db
from src.db.postgres import Asset, Creative, Competitor
from src.models.asset import AssetType
from src.services.clustering import get_clustering_service

router = APIRouter()
logger = structlog.get_logger()


class ClusterInfo(BaseModel):
    """Information about a discovered cluster."""
    cluster_id: int
    size: int
    creative_count: int
    common_tags: List[str]
    representative_descriptions: List[str]
    insight: Optional[str] = None


class ClusteringResponse(BaseModel):
    """Response from clustering operation."""
    clusters: List[ClusterInfo]
    total_clusters: int
    noise_count: int
    total_assets: int
    asset_type: Optional[str]


class InsightResponse(BaseModel):
    """A generated insight."""
    insight_id: str
    title: str
    description: str
    evidence: List[str]
    confidence: float
    insight_type: str


class OverviewStats(BaseModel):
    """Overview statistics for the dashboard."""
    total_creatives: int
    total_assets: int
    creatives_by_status: Dict[str, int]
    creatives_by_media_type: Dict[str, int]
    assets_by_type: Dict[str, int]
    top_tags: List[Dict[str, Any]]
    competitors_count: int


class TagAnalysis(BaseModel):
    """Analysis of tag usage."""
    tag: str
    count: int
    percentage: float
    asset_types: List[str]
    example_descriptions: List[str]


@router.get("/analytics/overview", response_model=OverviewStats)
async def get_overview_stats(
    db: AsyncSession = Depends(get_db),
):
    """
    Get overview statistics for the dashboard.
    
    Provides high-level metrics about creatives, assets, and patterns.
    """
    # Total creatives
    total_creatives = await db.scalar(select(func.count(Creative.id)))
    
    # Total assets
    total_assets = await db.scalar(select(func.count(Asset.id)))
    
    # Creatives by status
    status_query = select(
        Creative.status,
        func.count(Creative.id)
    ).group_by(Creative.status)
    status_result = await db.execute(status_query)
    creatives_by_status = {row[0]: row[1] for row in status_result.fetchall()}
    
    # Creatives by media type
    media_query = select(
        Creative.media_type,
        func.count(Creative.id)
    ).group_by(Creative.media_type)
    media_result = await db.execute(media_query)
    creatives_by_media_type = {row[0]: row[1] for row in media_result.fetchall()}
    
    # Assets by type
    asset_type_query = select(
        Asset.asset_type,
        func.count(Asset.id)
    ).group_by(Asset.asset_type)
    asset_type_result = await db.execute(asset_type_query)
    assets_by_type = {row[0]: row[1] for row in asset_type_result.fetchall()}
    
    # Top tags
    top_tags_query = text("""
        SELECT tag, COUNT(*) as count
        FROM assets, unnest(normalized_tags) as tag
        GROUP BY tag
        ORDER BY count DESC
        LIMIT 10
    """)
    top_tags_result = await db.execute(top_tags_query)
    top_tags = [{"tag": row[0], "count": row[1]} for row in top_tags_result.fetchall()]
    
    # Competitors count
    competitors_count = await db.scalar(select(func.count(Competitor.id)))
    
    return OverviewStats(
        total_creatives=total_creatives or 0,
        total_assets=total_assets or 0,
        creatives_by_status=creatives_by_status,
        creatives_by_media_type=creatives_by_media_type,
        assets_by_type=assets_by_type,
        top_tags=top_tags,
        competitors_count=competitors_count or 0,
    )


@router.post("/analytics/cluster", response_model=ClusteringResponse)
async def run_clustering(
    asset_type: Optional[AssetType] = Query(default=None, description="Filter by asset type"),
    min_cluster_size: int = Query(default=3, ge=2, le=50),
    generate_insights: bool = Query(default=True),
    db: AsyncSession = Depends(get_db),
):
    """
    Run clustering analysis on assets.
    
    Discovers patterns and groups similar assets together.
    """
    clustering_service = get_clustering_service()
    
    try:
        # Run clustering
        result = await clustering_service.cluster_assets(
            asset_type=asset_type.value if asset_type else None,
            min_cluster_size=min_cluster_size,
        )
        
        # Convert to response format
        clusters = []
        for cluster in result.clusters:
            insight = None
            if generate_insights:
                try:
                    insight = await clustering_service.generate_cluster_insight(
                        cluster,
                        asset_type.value if asset_type else "asset",
                    )
                except Exception as e:
                    logger.warning(f"Failed to generate insight for cluster {cluster.cluster_id}: {e}")
            
            clusters.append(ClusterInfo(
                cluster_id=cluster.cluster_id,
                size=cluster.size,
                creative_count=len(cluster.creative_ids),
                common_tags=cluster.common_tags,
                representative_descriptions=cluster.representative_descriptions[:3],
                insight=insight,
            ))
        
        return ClusteringResponse(
            clusters=clusters,
            total_clusters=len(clusters),
            noise_count=result.noise_count,
            total_assets=result.total_assets,
            asset_type=asset_type.value if asset_type else None,
        )
        
    except Exception as e:
        logger.error(f"Clustering failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Clustering failed: {str(e)}",
        )


@router.get("/analytics/insights", response_model=List[InsightResponse])
async def get_insights(
    asset_type: Optional[AssetType] = Query(default=None),
    top_n: int = Query(default=5, ge=1, le=20),
    db: AsyncSession = Depends(get_db),
):
    """
    Generate insights from pattern analysis.
    
    Analyzes clusters and generates actionable insights.
    """
    clustering_service = get_clustering_service()
    
    try:
        # Run clustering
        result = await clustering_service.cluster_assets(
            asset_type=asset_type.value if asset_type else None,
        )
        
        # Generate insights
        insights = await clustering_service.generate_insights_report(result, top_n=top_n)
        
        return [
            InsightResponse(
                insight_id=insight.insight_id,
                title=insight.title,
                description=insight.description,
                evidence=insight.evidence,
                confidence=insight.confidence,
                insight_type=insight.insight_type,
            )
            for insight in insights
        ]
        
    except Exception as e:
        logger.error(f"Insight generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Insight generation failed: {str(e)}",
        )


@router.get("/analytics/tag/{tag}", response_model=TagAnalysis)
async def analyze_tag(
    tag: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Get detailed analysis for a specific tag.
    
    Shows usage patterns and example creatives.
    """
    # Count occurrences
    count_query = text("""
        SELECT COUNT(*) FROM assets 
        WHERE :tag = ANY(normalized_tags)
    """)
    count = await db.scalar(count_query, {"tag": tag})
    
    if not count:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Tag '{tag}' not found",
        )
    
    # Total assets for percentage
    total_assets = await db.scalar(select(func.count(Asset.id)))
    percentage = round((count / total_assets) * 100, 2) if total_assets else 0
    
    # Asset types using this tag
    asset_types_query = text("""
        SELECT DISTINCT asset_type FROM assets 
        WHERE :tag = ANY(normalized_tags)
    """)
    asset_types_result = await db.execute(asset_types_query, {"tag": tag})
    asset_types = [row[0] for row in asset_types_result.fetchall()]
    
    # Example descriptions
    examples_query = select(Asset.raw_description).where(
        Asset.normalized_tags.contains([tag])
    ).limit(5)
    examples_result = await db.execute(examples_query)
    examples = [row[0] for row in examples_result.fetchall()]
    
    return TagAnalysis(
        tag=tag,
        count=count,
        percentage=percentage,
        asset_types=asset_types,
        example_descriptions=examples,
    )


@router.get("/analytics/anomalies")
async def detect_anomalies(
    asset_type: Optional[AssetType] = Query(default=None),
):
    """
    Detect anomalous assets that don't fit common patterns.
    
    These could represent innovative approaches worth investigating.
    """
    clustering_service = get_clustering_service()
    
    try:
        result = await clustering_service.detect_anomalies(
            asset_type=asset_type.value if asset_type else None,
        )
        return result
        
    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Anomaly detection failed: {str(e)}",
        )


@router.get("/analytics/competitor-comparison")
async def compare_competitors(
    competitor_ids: List[UUID] = Query(..., description="Competitor IDs to compare"),
    asset_type: Optional[AssetType] = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    """
    Compare creative patterns between competitors.
    
    Identifies differences and similarities in their approaches.
    """
    # Get stats for each competitor
    comparisons = []
    
    for comp_id in competitor_ids:
        # Get competitor info
        comp_result = await db.execute(
            select(Competitor).where(Competitor.id == comp_id)
        )
        competitor = comp_result.scalar_one_or_none()
        
        if not competitor:
            continue
        
        # Count creatives
        creative_count = await db.scalar(
            select(func.count(Creative.id)).where(Creative.competitor_id == comp_id)
        )
        
        # Count assets
        asset_count_query = text("""
            SELECT COUNT(a.id) FROM assets a
            JOIN creatives c ON a.creative_id = c.id
            WHERE c.competitor_id = :comp_id
        """)
        asset_count = await db.scalar(asset_count_query, {"comp_id": str(comp_id)})
        
        # Top tags for this competitor
        top_tags_query = text("""
            SELECT tag, COUNT(*) as count
            FROM assets a
            JOIN creatives c ON a.creative_id = c.id,
            unnest(a.normalized_tags) as tag
            WHERE c.competitor_id = :comp_id
            GROUP BY tag
            ORDER BY count DESC
            LIMIT 5
        """)
        top_tags_result = await db.execute(top_tags_query, {"comp_id": str(comp_id)})
        top_tags = [{"tag": row[0], "count": row[1]} for row in top_tags_result.fetchall()]
        
        comparisons.append({
            "competitor_id": str(comp_id),
            "competitor_name": competitor.name,
            "creative_count": creative_count or 0,
            "asset_count": asset_count or 0,
            "top_tags": top_tags,
        })
    
    return {
        "competitors": comparisons,
        "total_compared": len(comparisons),
    }


@router.get("/analytics/hooks-analysis")
async def analyze_hooks(
    competitor_id: Optional[UUID] = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    """
    Specialized analysis of hook patterns.
    
    Hooks are critical for ad performance - this provides detailed analysis.
    """
    # Base query for hooks
    query = select(Asset).where(Asset.asset_type == AssetType.HOOK.value)
    
    if competitor_id:
        query = query.join(Creative).where(Creative.competitor_id == competitor_id)
    
    query = query.limit(limit)
    
    result = await db.execute(query)
    hooks = result.scalars().all()
    
    # Analyze hook types from tags
    hook_types = {}
    for hook in hooks:
        for tag in hook.normalized_tags:
            if tag.startswith("HOOK_"):
                hook_types[tag] = hook_types.get(tag, 0) + 1
    
    # Sort by frequency
    sorted_types = sorted(hook_types.items(), key=lambda x: x[1], reverse=True)
    
    return {
        "total_hooks": len(hooks),
        "hook_type_distribution": [
            {"type": t, "count": c, "percentage": round(c / len(hooks) * 100, 1)}
            for t, c in sorted_types
        ] if hooks else [],
        "sample_hooks": [
            {
                "description": h.raw_description[:200],
                "tags": h.normalized_tags,
                "confidence": h.confidence,
            }
            for h in hooks[:5]
        ],
    }

