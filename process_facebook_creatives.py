#!/usr/bin/env python3
"""
Batch process Facebook creatives through MMGraphRAG pipeline.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import structlog
from src.services.mm_graph_rag import get_mm_graph_rag_service
from src.services.vision_analyzer import get_vision_analyzer
from src.models.asset import ExtractedAssets

logger = structlog.get_logger()


async def process_creative(
    creative_path: Path,
    ad_id: str,
    ad_metadata: Dict[str, Any],
    mm_rag_service,
    vision_analyzer,
) -> Dict[str, Any]:
    """Process a single creative through MMGraphRAG."""
    
    # Read video file
    with open(creative_path, "rb") as f:
        video_data = f.read()
    
    mime_type = "video/mp4"
    
    # First, extract basic assets using vision analyzer (correct method)
    try:
        extracted_assets = await vision_analyzer.analyze_video(video_data, mime_type)
    except Exception as e:
        logger.warning(f"Vision analysis failed for {ad_id}: {e}")
        # Create empty ExtractedAssets with required fields
        extracted_assets = ExtractedAssets(
            overall_summary=f"Facebook ad creative from {ad_metadata.get('advertiserName', 'Unknown')}",
            target_audience=None,
            marketing_angle=None,
        )
    
    # Build knowledge graph with MMGraphRAG
    result = await mm_rag_service.build_knowledge_graph(
        creative_id=ad_id,
        extracted_assets=extracted_assets,
        visual_data=video_data,
        mime_type=mime_type,
        file_name=creative_path.name,
        media_type="video",
        source="facebook",
        competitor_id=ad_metadata.get("advertiserId"),
        competitor_name=ad_metadata.get("advertiserName", "Guru Apps"),
    )
    
    return result


async def main():
    # Paths
    scrapers_dir = Path(__file__).parent / "scrapers"  # Now integrated within the project
    manifest_path = scrapers_dir / "output-test" / "creatives" / "manifest.json"
    ads_json_path = scrapers_dir / "output-test" / "ads-2025-12-09T12-46-59.json"
    videos_dir = scrapers_dir / "output-test" / "creatives" / "videos"
    
    # Load manifest
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    # Load ads metadata
    with open(ads_json_path) as f:
        ads_data = json.load(f)
    
    ads_by_id = {ad["adId"]: ad for ad in ads_data}
    
    logger.info(f"Loaded manifest with {len(manifest['files'])} files")
    logger.info(f"Loaded {len(ads_data)} ads metadata")
    
    # Initialize services
    mm_rag_service = get_mm_graph_rag_service()
    vision_analyzer = get_vision_analyzer()
    
    # Process creatives
    total = len(manifest["files"])
    processed = 0
    failed = 0
    
    # Process in batches
    batch_size = 5  # Process 5 at a time due to API limits
    files = manifest["files"]
    
    # Limit to first N for testing
    max_process = int(os.environ.get("MAX_CREATIVES", 10))
    files = files[:max_process]
    total = len(files)
    
    logger.info(f"Processing {total} creatives (limit: {max_process})")
    
    start_time = time.time()
    
    for i in range(0, total, batch_size):
        batch = files[i:i + batch_size]
        
        tasks = []
        for file_info in batch:
            ad_id = file_info["adId"]
            local_path = file_info["localPath"]
            
            # Fix path if relative
            if local_path.startswith("output-test"):
                video_path = scrapers_dir / local_path
            else:
                video_path = Path(local_path)
            
            if not video_path.exists():
                logger.warning(f"Video not found: {video_path}")
                failed += 1
                continue
            
            ad_metadata = ads_by_id.get(ad_id, {})
            
            task = process_creative(
                creative_path=video_path,
                ad_id=ad_id,
                ad_metadata=ad_metadata,
                mm_rag_service=mm_rag_service,
                vision_analyzer=vision_analyzer,
            )
            tasks.append((ad_id, task))
        
        # Process batch
        for ad_id, task in tasks:
            try:
                result = await task
                processed += 1
                logger.info(f"[{processed}/{total}] Processed {ad_id}: {result.get('scene_nodes', 0)} scene nodes, {result.get('text_nodes', 0)} text nodes")
            except Exception as e:
                failed += 1
                logger.error(f"Failed to process {ad_id}: {e}")
        
        # Brief pause between batches to avoid rate limits
        if i + batch_size < total:
            await asyncio.sleep(2)
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("              MMGraphRAG PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total creatives: {total}")
    print(f"Processed: {processed}")
    print(f"Failed: {failed}")
    print(f"Time: {elapsed:.1f}s ({elapsed/max(processed, 1):.1f}s per creative)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())








