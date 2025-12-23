#!/usr/bin/env python3
"""
Batch process Coursiv (Headway) creatives through MMGraphRAG pipeline.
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
    
    # First, extract basic assets using vision analyzer
    try:
        extracted_assets = await vision_analyzer.analyze_video(video_data, mime_type)
    except Exception as e:
        logger.warning(f"Vision analysis failed for {ad_id}: {e}")
        # Create empty ExtractedAssets with required fields
        extracted_assets = ExtractedAssets(
            overall_summary=f"Coursiv ad creative - AI education platform",
            target_audience=None,
            marketing_angle=None,
        )
    
    # Build knowledge graph using MMGraphRAG
    logger.info(f"Building MMGraphRAG knowledge graph for creative {ad_id}")
    
    kg_result = await mm_rag_service.build_knowledge_graph(
        creative_id=ad_id,
        visual_data=video_data,  # Fixed: was video_data, should be visual_data
        mime_type=mime_type,
        metadata={
            "advertiser": ad_metadata.get("advertiserName", "Coursiv"),
            "platform": "facebook",
            "headline": ad_metadata.get("headline"),
            "description": ad_metadata.get("description"),
            "cta": ad_metadata.get("callToAction"),
            "landing_page": ad_metadata.get("landingPageUrl"),
        },
        extracted_assets=extracted_assets,
    )
    
    return {
        "ad_id": ad_id,
        "scene_nodes": kg_result.get("scene_nodes", 0),
        "text_nodes": kg_result.get("text_nodes", 0),
        "success": True,
    }


async def main():
    # Configuration
    MANIFEST_PATH = Path("/Users/narekkarapetyan/creative proto/scrapers/output-headway/creatives/manifest.json")
    CREATIVES_DIR = Path("/Users/narekkarapetyan/creative proto/scrapers/output-headway/creatives")
    MAX_CREATIVES = int(os.environ.get("MAX_CREATIVES", 200))
    
    # Load manifest
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    
    logger.info(f"Loaded manifest with {len(manifest['files'])} files")
    
    # Get services
    mm_rag_service = get_mm_graph_rag_service()
    vision_analyzer = get_vision_analyzer()
    
    # Process creatives
    files_to_process = manifest["files"][:MAX_CREATIVES]
    logger.info(f"Processing {len(files_to_process)} creatives (limit: {MAX_CREATIVES})")
    
    results = []
    failed = 0
    start_time = time.time()
    
    for i, file_info in enumerate(files_to_process):
        ad_id = file_info["adId"]
        filename = file_info["filename"]
        creative_path = CREATIVES_DIR / filename
        
        if not creative_path.exists():
            logger.warning(f"Creative file not found: {creative_path}")
            failed += 1
            continue
        
        ad_metadata = manifest["ads"].get(ad_id, {})
        
        try:
            result = await process_creative(
                creative_path=creative_path,
                ad_id=ad_id,
                ad_metadata=ad_metadata,
                mm_rag_service=mm_rag_service,
                vision_analyzer=vision_analyzer,
            )
            results.append(result)
            logger.info(f"[{i+1}/{len(files_to_process)}] Processed {ad_id}: {result['scene_nodes']} scene nodes, {result['text_nodes']} text nodes")
            
            # Run incremental update for communities
            try:
                await mm_rag_service.incremental_update(ad_id)
            except Exception as e:
                logger.warning(f"Incremental update failed for {ad_id}: {e}")
                
        except Exception as e:
            logger.error(f"Failed to process {ad_id}: {e}")
            failed += 1
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("              MMGraphRAG PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total creatives: {len(files_to_process)}")
    print(f"Processed: {len(results)}")
    print(f"Failed: {failed}")
    print(f"Time: {elapsed:.1f}s ({elapsed/max(len(results), 1):.1f}s per creative)")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())








