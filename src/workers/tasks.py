"""Celery tasks for async processing of creatives."""

import asyncio
from datetime import datetime
from typing import Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session
import structlog

from src.workers.celery_app import celery_app
from src.core.config import get_settings
from src.db.postgres import (
    sync_engine,
    Creative,
    Asset,
    ProcessingStatus,
    TaxonomySuggestion,
)
from src.services.vision_analyzer import get_vision_analyzer
from src.services.video_processor import get_video_processor
from src.services.normalizer import get_normalizer
from src.services.embedder import get_embedding_service
from src.services.graph_builder import get_graph_builder
from src.models.asset import AssetType, ExtractedAssets

settings = get_settings()
logger = structlog.get_logger()


def run_async(coro):
    """Run async coroutine in sync context."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


@celery_app.task(bind=True, max_retries=3)
def process_creative_task(self, creative_id: str):
    """
    Main task for processing a creative.
    
    Pipeline:
    1. Download file from storage
    2. Extract metadata (for videos)
    3. Analyze with Vision LLM (Gemini 3 Pro)
    4. Normalize tags (Gemini 2.5 Flash)
    5. Generate embeddings (gemini-embedding-001)
    6. Store in PostgreSQL and Qdrant
    """
    logger.info(f"Processing creative: {creative_id}")
    
    with Session(sync_engine) as db:
        try:
            # Get creative
            creative = db.execute(
                select(Creative).where(Creative.id == UUID(creative_id))
            ).scalar_one_or_none()
            
            if not creative:
                logger.error(f"Creative not found: {creative_id}")
                return {"status": "error", "message": "Creative not found"}
            
            # Update status
            creative.status = ProcessingStatus.PROCESSING.value
            db.commit()
            
            # Process based on media type
            if creative.media_type == "video":
                result = run_async(_process_video(creative_id, creative.file_path, db))
            else:
                result = run_async(_process_image(creative_id, creative.file_path, db))
            
            # Build knowledge graph
            try:
                run_async(_build_graph(
                    creative_id=creative_id,
                    file_name=creative.file_name,
                    media_type=creative.media_type,
                    source=creative.source,
                    extracted=result.get("extracted"),
                    competitor_id=str(creative.competitor_id) if creative.competitor_id else None,
                ))
            except Exception as e:
                logger.warning(f"Failed to build graph for {creative_id}: {e}")
            
            # Update creative with results
            creative.status = ProcessingStatus.DONE.value
            creative.processed_at = datetime.utcnow()
            
            if result.get("metadata"):
                metadata = result["metadata"]
                creative.duration_seconds = metadata.get("duration_seconds")
                creative.width = metadata.get("width")
                creative.height = metadata.get("height")
            
            db.commit()
            
            logger.info(f"Successfully processed creative: {creative_id}")
            return {
                "status": "success",
                "creative_id": creative_id,
                "assets_created": result.get("assets_created", 0),
            }
            
        except Exception as e:
            logger.error(f"Failed to process creative {creative_id}: {e}")
            
            # Update status to error
            creative = db.execute(
                select(Creative).where(Creative.id == UUID(creative_id))
            ).scalar_one_or_none()
            
            if creative:
                creative.status = ProcessingStatus.ERROR.value
                creative.error_message = str(e)[:1000]
                db.commit()
            
            # Retry if possible
            raise self.retry(exc=e, countdown=60 * (self.request.retries + 1))


async def _process_video(creative_id: str, file_path: str, db: Session) -> dict:
    """Process a video creative."""
    video_processor = get_video_processor()
    vision_analyzer = get_vision_analyzer()
    
    # Get video metadata
    from src.services.storage import get_storage_service
    storage = get_storage_service()
    video_data = await storage.download_file(file_path)
    
    metadata = await video_processor.get_metadata(video_data)
    
    # Analyze with Vision LLM
    extracted = await vision_analyzer.analyze_video(video_data)
    
    # Process extracted assets
    assets_created = await _save_assets(creative_id, extracted, db)
    
    return {
        "metadata": {
            "duration_seconds": metadata.duration_seconds,
            "width": metadata.width,
            "height": metadata.height,
            "fps": metadata.fps,
        },
        "assets_created": assets_created,
        "extracted": extracted,  # Pass for graph building
    }


async def _process_image(creative_id: str, file_path: str, db: Session) -> dict:
    """Process an image creative."""
    vision_analyzer = get_vision_analyzer()
    
    # Download and analyze
    from src.services.storage import get_storage_service
    storage = get_storage_service()
    image_data = await storage.download_file(file_path)
    
    # Determine MIME type
    from pathlib import Path
    ext = Path(file_path).suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    mime_type = mime_types.get(ext, "image/jpeg")
    
    # Analyze with Vision LLM
    extracted = await vision_analyzer.analyze_image(image_data, mime_type)
    
    # Process extracted assets
    assets_created = await _save_assets(creative_id, extracted, db)
    
    return {
        "metadata": None,
        "assets_created": assets_created,
        "extracted": extracted,  # Pass for graph building
    }


async def _save_assets(creative_id: str, extracted: ExtractedAssets, db: Session) -> int:
    """Save extracted assets to database and vector store."""
    normalizer = get_normalizer()
    embedding_service = get_embedding_service()
    
    assets_to_embed = []
    assets_created = 0
    
    # Process each asset type
    for asset_type, asset_data in extracted.get_all_assets():
        try:
            # Normalize tags
            normalized_tags = await normalizer.normalize_asset_description(
                asset_type.value,
                asset_data.description,
            )
            
            # Create asset record
            asset = Asset(
                creative_id=UUID(creative_id),
                asset_type=asset_type.value,
                raw_description=asset_data.description,
                normalized_tags=normalized_tags,
                timestamp_start=getattr(asset_data, 'timestamp_start', None),
                timestamp_end=getattr(asset_data, 'timestamp_end', None),
                confidence=getattr(asset_data, 'confidence', 1.0),
            )
            
            db.add(asset)
            db.flush()  # Get the ID
            
            # Queue for embedding
            assets_to_embed.append({
                "asset_id": str(asset.id),
                "creative_id": creative_id,
                "asset_type": asset_type.value,
                "description": asset_data.description,
                "normalized_tags": normalized_tags,
                "metadata": {
                    "timestamp_start": getattr(asset_data, 'timestamp_start', None),
                    "timestamp_end": getattr(asset_data, 'timestamp_end', None),
                },
            })
            
            assets_created += 1
            
        except Exception as e:
            logger.warning(f"Failed to process asset: {e}")
            continue
    
    # Batch embed and store
    if assets_to_embed:
        try:
            point_ids = await embedding_service.embed_and_store_assets_batch(assets_to_embed)
            
            # Update assets with embedding IDs
            for asset_data, point_id in zip(assets_to_embed, point_ids):
                db.execute(
                    Asset.__table__.update()
                    .where(Asset.id == UUID(asset_data["asset_id"]))
                    .values(embedding_id=point_id)
                )
            
        except Exception as e:
            logger.error(f"Failed to embed assets: {e}")
    
    db.commit()
    
    return assets_created


async def _build_graph(
    creative_id: str,
    file_name: str,
    media_type: str,
    source: str,
    extracted: Optional[ExtractedAssets],
    competitor_id: Optional[str] = None,
) -> None:
    """Build knowledge graph for a creative."""
    if not extracted:
        logger.warning(f"No extracted data for graph building: {creative_id}")
        return
    
    graph_builder = get_graph_builder()
    
    # Get competitor name if ID provided
    competitor_name = None
    if competitor_id:
        from src.db.postgres import Competitor
        with Session(sync_engine) as db:
            comp = db.execute(
                select(Competitor).where(Competitor.id == UUID(competitor_id))
            ).scalar_one_or_none()
            if comp:
                competitor_name = comp.name
    
    await graph_builder.build_creative_graph(
        creative_id=creative_id,
        file_name=file_name,
        media_type=media_type,
        source=source,
        extracted=extracted,
        competitor_id=competitor_id,
        competitor_name=competitor_name,
    )


@celery_app.task
def reprocess_all_creatives():
    """Reprocess all creatives (useful after taxonomy updates)."""
    logger.info("Starting reprocessing of all creatives")
    
    with Session(sync_engine) as db:
        creatives = db.execute(
            select(Creative).where(Creative.status == ProcessingStatus.DONE.value)
        ).scalars().all()
        
        for creative in creatives:
            # Reset status and queue
            creative.status = ProcessingStatus.PENDING.value
            creative.processed_at = None
            db.commit()
            
            process_creative_task.delay(str(creative.id))
        
        logger.info(f"Queued {len(creatives)} creatives for reprocessing")
        return {"queued": len(creatives)}


@celery_app.task
def cleanup_failed_creatives(max_age_hours: int = 24):
    """Clean up creatives stuck in processing state."""
    from datetime import timedelta
    
    logger.info("Cleaning up failed creatives")
    
    with Session(sync_engine) as db:
        cutoff = datetime.utcnow() - timedelta(hours=max_age_hours)
        
        # Find stuck creatives
        stuck = db.execute(
            select(Creative)
            .where(Creative.status == ProcessingStatus.PROCESSING.value)
            .where(Creative.created_at < cutoff)
        ).scalars().all()
        
        for creative in stuck:
            creative.status = ProcessingStatus.ERROR.value
            creative.error_message = "Processing timed out"
        
        db.commit()
        
        logger.info(f"Marked {len(stuck)} creatives as failed")
        return {"cleaned": len(stuck)}


@celery_app.task
def run_clustering_job(asset_type: Optional[str] = None):
    """Background job to run clustering and update insights."""
    logger.info(f"Running clustering job for asset_type={asset_type}")
    
    from src.services.clustering import get_clustering_service
    clustering_service = get_clustering_service()
    
    result = run_async(clustering_service.cluster_assets(asset_type=asset_type))
    
    logger.info(f"Clustering complete: {len(result.clusters)} clusters found")
    
    return {
        "clusters": len(result.clusters),
        "noise": result.noise_count,
        "total": result.total_assets,
    }

