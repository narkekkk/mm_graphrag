#!/usr/bin/env python3
"""Backfill script for paper-style MMKG indexing.

Usage examples:
  python scripts/reindex_paper_mmkg.py --limit 100
  python scripts/reindex_paper_mmkg.py --creative-id <uuid>
  python scripts/reindex_paper_mmkg.py --creative-id <uuid1> --creative-id <uuid2> --dry-run
"""

import argparse
import asyncio
import mimetypes
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.db.postgres import Creative, ProcessingStatus, sync_engine
from src.services.pipeline_manager import get_pipeline_manager
from src.services.storage import get_storage_service
from src.services.vision_analyzer import get_vision_analyzer


settings = get_settings()


@dataclass
class ReindexStats:
    total: int = 0
    processed: int = 0
    skipped: int = 0
    failed: int = 0


def _guess_mime(file_name: str, media_type: str) -> str:
    guessed, _ = mimetypes.guess_type(file_name)
    if guessed:
        return guessed
    return "video/mp4" if media_type == "video" else "image/jpeg"


async def _process_creative(creative_id: str, dry_run: bool = False) -> dict:
    with Session(sync_engine) as db:
        creative = db.execute(
            select(Creative).where(Creative.id == UUID(creative_id))
        ).scalar_one_or_none()

        if creative is None:
            return {"status": "skipped", "reason": "creative_not_found"}

        if creative.status != ProcessingStatus.DONE.value:
            return {"status": "skipped", "reason": f"status_{creative.status}"}

        mime_type = _guess_mime(creative.file_name, creative.media_type)

    if dry_run:
        return {"status": "dry_run", "creative_id": creative_id, "mime_type": mime_type}

    storage = get_storage_service()
    vision = get_vision_analyzer()
    manager = get_pipeline_manager()

    visual_data = await storage.download_file(creative.file_path)

    if creative.media_type == "video":
        if settings.yolo_enabled:
            extracted_assets, _ = await vision.analyze_video_with_yolo(visual_data, mime_type)
        else:
            extracted_assets = await vision.analyze_video(visual_data, mime_type)
    else:
        extracted_assets = await vision.analyze_image(visual_data, mime_type)

    result = await manager.build_paper_mmkg(
        creative_id=creative_id,
        extracted_assets=extracted_assets,
        visual_data=visual_data,
        mime_type=mime_type,
        file_name=creative.file_name,
        media_type=creative.media_type,
        source=creative.source,
        competitor_id=str(creative.competitor_id) if creative.competitor_id else None,
    )

    # Validation gate for backfill status
    text_entities = int(result.get("text_entities", 0))
    image_entities = int(result.get("image_entities", 0))
    fusion_edges = int(result.get("cmel_aligned", 0))
    quality_score = float(result.get("mmkg_quality_score", 0.0))
    alignment_rate = float(result.get("cmel_alignment_rate", 0.0))
    block_link_rate = float(result.get("block_link_rate", 0.0))
    evidence_usage = float(result.get("multimodal_evidence_usage", 0.0))
    valid_mmkg = (
        text_entities > 0
        and image_entities > 0
        and quality_score >= 0.45
        and alignment_rate >= max(settings.paper_relation_min_conf, 0.25)
        and block_link_rate >= max(settings.paper_block_link_threshold * 0.7, 0.3)
        and evidence_usage >= 0.2
    )

    with Session(sync_engine) as db:
        creative = db.execute(
            select(Creative).where(Creative.id == UUID(creative_id))
        ).scalar_one_or_none()
        if creative:
            creative.pipeline_version = settings.mm_indexing_mode
            creative.mmkg_status = "indexed" if valid_mmkg else "partial"
            creative.mmkg_indexed_at = datetime.utcnow()
            creative.mmkg_quality_score = quality_score
            db.commit()

    return {
        "status": "ok" if valid_mmkg else "partial",
        "creative_id": creative_id,
        "text_entities": text_entities,
        "image_entities": image_entities,
        "cmel_aligned": fusion_edges,
        "mmkg_quality_score": quality_score,
        "cmel_alignment_rate": alignment_rate,
        "block_link_rate": block_link_rate,
        "multimodal_evidence_usage": evidence_usage,
    }


async def run_reindex(
    creative_ids: Optional[List[str]] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
) -> ReindexStats:
    stats = ReindexStats()

    with Session(sync_engine) as db:
        query = select(Creative).where(Creative.status == ProcessingStatus.DONE.value)
        if creative_ids:
            uuid_ids = [UUID(cid) for cid in creative_ids]
            query = query.where(Creative.id.in_(uuid_ids))
        query = query.order_by(Creative.processed_at.desc().nullslast(), Creative.created_at.desc())
        if limit:
            query = query.limit(limit)
        creatives = db.execute(query).scalars().all()

    stats.total = len(creatives)
    if stats.total == 0:
        print("No creatives to reindex")
        return stats

    print(f"Reindex start: total={stats.total}, dry_run={dry_run}")

    for creative in creatives:
        cid = str(creative.id)
        try:
            result = await _process_creative(cid, dry_run=dry_run)
            status = result.get("status")
            if status in {"ok", "partial", "dry_run"}:
                stats.processed += 1
            elif status == "skipped":
                stats.skipped += 1
            else:
                stats.failed += 1
            print(result)
        except Exception as exc:
            stats.failed += 1
            print({"status": "error", "creative_id": cid, "error": str(exc)})

    print(
        "Reindex finished: "
        f"processed={stats.processed}, skipped={stats.skipped}, failed={stats.failed}, total={stats.total}"
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill paper MMKG for done creatives")
    parser.add_argument("--creative-id", action="append", dest="creative_ids", help="Specific creative UUID (repeatable)")
    parser.add_argument("--limit", type=int, default=None, help="Max number of creatives")
    parser.add_argument("--dry-run", action="store_true", help="Do not build graphs, only preview targets")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(
        run_reindex(
            creative_ids=args.creative_ids,
            limit=args.limit,
            dry_run=args.dry_run,
        )
    )


if __name__ == "__main__":
    main()
