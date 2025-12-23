"""Competitors API routes."""

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from src.core.dependencies import get_db
from src.db.postgres import Competitor, Creative
from src.models.creative import CompetitorCreate, CompetitorResponse

router = APIRouter()
logger = structlog.get_logger()


@router.post("/competitors", response_model=CompetitorResponse, status_code=status.HTTP_201_CREATED)
async def create_competitor(
    competitor: CompetitorCreate,
    db: AsyncSession = Depends(get_db),
):
    """Create a new competitor."""
    db_competitor = Competitor(
        name=competitor.name,
        description=competitor.description,
        website=competitor.website,
    )
    
    db.add(db_competitor)
    await db.commit()
    await db.refresh(db_competitor)
    
    logger.info(f"Created competitor: {db_competitor.id}")
    
    return CompetitorResponse(
        id=db_competitor.id,
        name=db_competitor.name,
        description=db_competitor.description,
        website=db_competitor.website,
        created_at=db_competitor.created_at,
        creatives_count=0,
    )


@router.get("/competitors", response_model=List[CompetitorResponse])
async def list_competitors(
    db: AsyncSession = Depends(get_db),
):
    """List all competitors."""
    result = await db.execute(
        select(Competitor).order_by(Competitor.name)
    )
    competitors = result.scalars().all()
    
    items = []
    for competitor in competitors:
        # Get creative count
        count_query = select(func.count(Creative.id)).where(
            Creative.competitor_id == competitor.id
        )
        creatives_count = await db.scalar(count_query)
        
        items.append(CompetitorResponse(
            id=competitor.id,
            name=competitor.name,
            description=competitor.description,
            website=competitor.website,
            created_at=competitor.created_at,
            creatives_count=creatives_count or 0,
        ))
    
    return items


@router.get("/competitors/{competitor_id}", response_model=CompetitorResponse)
async def get_competitor(
    competitor_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get a specific competitor by ID."""
    result = await db.execute(
        select(Competitor).where(Competitor.id == competitor_id)
    )
    competitor = result.scalar_one_or_none()
    
    if not competitor:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Competitor not found",
        )
    
    # Get creative count
    count_query = select(func.count(Creative.id)).where(
        Creative.competitor_id == competitor.id
    )
    creatives_count = await db.scalar(count_query)
    
    return CompetitorResponse(
        id=competitor.id,
        name=competitor.name,
        description=competitor.description,
        website=competitor.website,
        created_at=competitor.created_at,
        creatives_count=creatives_count or 0,
    )


@router.put("/competitors/{competitor_id}", response_model=CompetitorResponse)
async def update_competitor(
    competitor_id: UUID,
    competitor_update: CompetitorCreate,
    db: AsyncSession = Depends(get_db),
):
    """Update a competitor."""
    result = await db.execute(
        select(Competitor).where(Competitor.id == competitor_id)
    )
    competitor = result.scalar_one_or_none()
    
    if not competitor:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Competitor not found",
        )
    
    competitor.name = competitor_update.name
    competitor.description = competitor_update.description
    competitor.website = competitor_update.website
    
    await db.commit()
    await db.refresh(competitor)
    
    # Get creative count
    count_query = select(func.count(Creative.id)).where(
        Creative.competitor_id == competitor.id
    )
    creatives_count = await db.scalar(count_query)
    
    return CompetitorResponse(
        id=competitor.id,
        name=competitor.name,
        description=competitor.description,
        website=competitor.website,
        created_at=competitor.created_at,
        creatives_count=creatives_count or 0,
    )


@router.delete("/competitors/{competitor_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_competitor(
    competitor_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Delete a competitor (creatives will have competitor_id set to NULL)."""
    result = await db.execute(
        select(Competitor).where(Competitor.id == competitor_id)
    )
    competitor = result.scalar_one_or_none()
    
    if not competitor:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Competitor not found",
        )
    
    await db.delete(competitor)
    await db.commit()
    
    logger.info(f"Deleted competitor: {competitor_id}")

