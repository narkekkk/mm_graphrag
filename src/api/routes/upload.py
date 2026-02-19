"""Upload API routes for creative files."""

import os
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
import structlog

from src.core.dependencies import get_db
from src.db.postgres import Creative, Asset, ProcessingStatus, MediaType
from src.models.creative import (
    CreativeCreate,
    CreativeResponse,
    CreativeListResponse,
    CreativeSource,
)
from src.services.storage import get_storage_service
from src.workers.tasks import process_creative_task

router = APIRouter()
logger = structlog.get_logger()

# Supported file types
SUPPORTED_VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.webm', '.mkv'}
SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
SUPPORTED_EXTENSIONS = SUPPORTED_VIDEO_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB


def get_media_type(filename: str) -> str:
    """Determine media type from filename."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in SUPPORTED_VIDEO_EXTENSIONS:
        return MediaType.VIDEO.value
    elif ext in SUPPORTED_IMAGE_EXTENSIONS:
        return MediaType.IMAGE.value
    raise ValueError(f"Unsupported file type: {ext}")


@router.post("/creatives/upload", response_model=CreativeResponse, status_code=status.HTTP_201_CREATED)
async def upload_creative(
    file: UploadFile = File(...),
    source: CreativeSource = Form(default=CreativeSource.MANUAL),
    source_url: Optional[str] = Form(default=None),
    competitor_id: Optional[UUID] = Form(default=None),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a creative file (video or image) for analysis.
    
    The file will be stored in S3/MinIO and queued for processing.
    """
    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )
    
    # Validate file size
    file_content = await file.read()
    file_size = len(file_content)
    
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File too large. Maximum size: {MAX_FILE_SIZE / 1024 / 1024}MB",
        )
    
    # Reset file position
    await file.seek(0)
    
    # Upload to storage
    storage = get_storage_service()
    try:
        file_path, unique_filename = await storage.upload_file(
            file_content=file.file,
            original_filename=file.filename,
            content_type=file.content_type or "application/octet-stream",
        )
    except Exception as e:
        logger.error(f"Failed to upload file: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage",
        )
    
    # Determine media type
    try:
        media_type = get_media_type(file.filename)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    
    # Create creative record
    creative = Creative(
        source=source.value,
        source_url=source_url,
        file_path=file_path,
        file_name=unique_filename,
        media_type=media_type,
        file_size_bytes=file_size,
        status=ProcessingStatus.PENDING.value,
        competitor_id=competitor_id,
    )
    
    db.add(creative)
    await db.commit()
    await db.refresh(creative)
    
    logger.info(f"Created creative: {creative.id}")
    
    # Queue for processing
    try:
        process_creative_task.delay(str(creative.id))
        logger.info(f"Queued creative for processing: {creative.id}")
    except Exception as e:
        logger.warning(f"Failed to queue task (Celery may not be running): {e}")
    
    return CreativeResponse(
        id=creative.id,
        source=CreativeSource(creative.source),
        source_url=creative.source_url,
        file_path=creative.file_path,
        file_name=creative.file_name,
        media_type=MediaType(creative.media_type),
        status=ProcessingStatus(creative.status),
        file_size_bytes=creative.file_size_bytes,
        created_at=creative.created_at,
        competitor_id=creative.competitor_id,
        assets_count=0,
        pipeline_version=creative.pipeline_version,
        mmkg_status=creative.mmkg_status,
        mmkg_indexed_at=creative.mmkg_indexed_at,
        mmkg_quality_score=creative.mmkg_quality_score,
    )


@router.post("/creatives/upload-batch", response_model=List[CreativeResponse], status_code=status.HTTP_201_CREATED)
async def upload_creatives_batch(
    files: List[UploadFile] = File(...),
    source: CreativeSource = Form(default=CreativeSource.MANUAL),
    competitor_id: Optional[UUID] = Form(default=None),
    db: AsyncSession = Depends(get_db),
):
    """Upload multiple creative files at once."""
    results = []
    storage = get_storage_service()
    
    for file in files:
        # Validate file extension
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            logger.warning(f"Skipping unsupported file: {file.filename}")
            continue
        
        # Read and validate size
        file_content = await file.read()
        file_size = len(file_content)
        
        if file_size > MAX_FILE_SIZE:
            logger.warning(f"Skipping oversized file: {file.filename}")
            continue
        
        await file.seek(0)
        
        try:
            # Upload to storage
            file_path, unique_filename = await storage.upload_file(
                file_content=file.file,
                original_filename=file.filename,
                content_type=file.content_type or "application/octet-stream",
            )
            
            # Determine media type
            media_type = get_media_type(file.filename)
            
            # Create creative record
            creative = Creative(
                source=source.value,
                file_path=file_path,
                file_name=unique_filename,
                media_type=media_type,
                file_size_bytes=file_size,
                status=ProcessingStatus.PENDING.value,
                competitor_id=competitor_id,
            )
            
            db.add(creative)
            await db.flush()
            
            # Queue for processing
            try:
                process_creative_task.delay(str(creative.id))
            except Exception as e:
                logger.warning(f"Failed to queue task: {e}")
            
            results.append(CreativeResponse(
                id=creative.id,
                source=CreativeSource(creative.source),
                source_url=creative.source_url,
                file_path=creative.file_path,
                file_name=creative.file_name,
                media_type=MediaType(creative.media_type),
                status=ProcessingStatus(creative.status),
                file_size_bytes=creative.file_size_bytes,
                created_at=creative.created_at,
                competitor_id=creative.competitor_id,
                assets_count=0,
                pipeline_version=creative.pipeline_version,
                mmkg_status=creative.mmkg_status,
                mmkg_indexed_at=creative.mmkg_indexed_at,
                mmkg_quality_score=creative.mmkg_quality_score,
            ))
            
        except Exception as e:
            logger.error(f"Failed to process file {file.filename}: {e}")
            continue
    
    await db.commit()
    
    return results


@router.get("/creatives", response_model=CreativeListResponse)
async def list_creatives(
    page: int = 1,
    page_size: int = 20,
    status: Optional[ProcessingStatus] = None,
    media_type: Optional[MediaType] = None,
    competitor_id: Optional[UUID] = None,
    db: AsyncSession = Depends(get_db),
):
    """List all creatives with pagination and filtering."""
    # Build query
    query = select(Creative)
    count_query = select(func.count(Creative.id))
    
    if status:
        query = query.where(Creative.status == status.value)
        count_query = count_query.where(Creative.status == status.value)
    
    if media_type:
        query = query.where(Creative.media_type == media_type.value)
        count_query = count_query.where(Creative.media_type == media_type.value)
    
    if competitor_id:
        query = query.where(Creative.competitor_id == competitor_id)
        count_query = count_query.where(Creative.competitor_id == competitor_id)
    
    # Get total count
    total = await db.scalar(count_query)
    
    # Apply pagination
    offset = (page - 1) * page_size
    query = query.order_by(Creative.created_at.desc()).offset(offset).limit(page_size)
    
    result = await db.execute(query)
    creatives = result.scalars().all()
    
    # Get asset counts
    items = []
    for creative in creatives:
        asset_count_query = select(func.count(Asset.id)).where(Asset.creative_id == creative.id)
        assets_count = await db.scalar(asset_count_query)
        
        items.append(CreativeResponse(
            id=creative.id,
            source=CreativeSource(creative.source),
            source_url=creative.source_url,
            file_path=creative.file_path,
            file_name=creative.file_name,
            media_type=MediaType(creative.media_type),
            status=ProcessingStatus(creative.status),
            error_message=creative.error_message,
            duration_seconds=creative.duration_seconds,
            width=creative.width,
            height=creative.height,
            file_size_bytes=creative.file_size_bytes,
            created_at=creative.created_at,
            processed_at=creative.processed_at,
            competitor_id=creative.competitor_id,
            assets_count=assets_count or 0,
            pipeline_version=creative.pipeline_version,
            mmkg_status=creative.mmkg_status,
            mmkg_indexed_at=creative.mmkg_indexed_at,
            mmkg_quality_score=creative.mmkg_quality_score,
        ))
    
    pages = (total + page_size - 1) // page_size if total else 0
    
    return CreativeListResponse(
        items=items,
        total=total or 0,
        page=page,
        page_size=page_size,
        pages=pages,
    )


@router.get("/creatives/{creative_id}", response_model=CreativeResponse)
async def get_creative(
    creative_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get a specific creative by ID."""
    result = await db.execute(
        select(Creative).where(Creative.id == creative_id)
    )
    creative = result.scalar_one_or_none()
    
    if not creative:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Creative not found",
        )
    
    # Get asset count
    asset_count_query = select(func.count(Asset.id)).where(Asset.creative_id == creative.id)
    assets_count = await db.scalar(asset_count_query)
    
    return CreativeResponse(
        id=creative.id,
        source=CreativeSource(creative.source),
        source_url=creative.source_url,
        file_path=creative.file_path,
        file_name=creative.file_name,
        media_type=MediaType(creative.media_type),
        status=ProcessingStatus(creative.status),
        error_message=creative.error_message,
        duration_seconds=creative.duration_seconds,
        width=creative.width,
        height=creative.height,
        file_size_bytes=creative.file_size_bytes,
        created_at=creative.created_at,
        processed_at=creative.processed_at,
        competitor_id=creative.competitor_id,
        assets_count=assets_count or 0,
        pipeline_version=creative.pipeline_version,
        mmkg_status=creative.mmkg_status,
        mmkg_indexed_at=creative.mmkg_indexed_at,
        mmkg_quality_score=creative.mmkg_quality_score,
    )


@router.delete("/creatives/{creative_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_creative(
    creative_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Delete a creative and its associated assets."""
    result = await db.execute(
        select(Creative).where(Creative.id == creative_id)
    )
    creative = result.scalar_one_or_none()
    
    if not creative:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Creative not found",
        )
    
    # Delete file from storage
    storage = get_storage_service()
    try:
        await storage.delete_file(creative.file_path)
    except Exception as e:
        logger.warning(f"Failed to delete file from storage: {e}")
    
    # Delete from Qdrant
    from src.db.qdrant import get_qdrant_client
    try:
        qdrant = get_qdrant_client()
        await qdrant.delete_by_creative_id(str(creative_id))
        await qdrant.delete_by_creative_id(
            str(creative_id),
            collection_name=qdrant.mmkg_collection_name,
        )
        await qdrant.delete_by_creative_id(
            str(creative_id),
            collection_name=qdrant.community_collection_name,
        )
    except Exception as e:
        logger.warning(f"Failed to delete vectors from Qdrant: {e}")
    
    # Delete creative (cascades to assets)
    await db.delete(creative)
    await db.commit()
    
    logger.info(f"Deleted creative: {creative_id}")


@router.post("/creatives/{creative_id}/reprocess", response_model=CreativeResponse)
async def reprocess_creative(
    creative_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Reprocess a creative (useful after errors or taxonomy updates)."""
    result = await db.execute(
        select(Creative).where(Creative.id == creative_id)
    )
    creative = result.scalar_one_or_none()
    
    if not creative:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Creative not found",
        )
    
    # Reset status
    creative.status = ProcessingStatus.PENDING.value
    creative.error_message = None
    creative.processed_at = None
    
    await db.commit()
    await db.refresh(creative)
    
    # Queue for processing
    try:
        process_creative_task.delay(str(creative.id))
        logger.info(f"Queued creative for reprocessing: {creative.id}")
    except Exception as e:
        logger.warning(f"Failed to queue task: {e}")
    
    # Get asset count
    asset_count_query = select(func.count(Asset.id)).where(Asset.creative_id == creative.id)
    assets_count = await db.scalar(asset_count_query)
    
    return CreativeResponse(
        id=creative.id,
        source=CreativeSource(creative.source),
        source_url=creative.source_url,
        file_path=creative.file_path,
        file_name=creative.file_name,
        media_type=MediaType(creative.media_type),
        status=ProcessingStatus(creative.status),
        created_at=creative.created_at,
        competitor_id=creative.competitor_id,
        assets_count=assets_count or 0,
        pipeline_version=creative.pipeline_version,
        mmkg_status=creative.mmkg_status,
        mmkg_indexed_at=creative.mmkg_indexed_at,
        mmkg_quality_score=creative.mmkg_quality_score,
    )
