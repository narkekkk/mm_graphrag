#!/usr/bin/env python3
"""
Batch process all creatives from test creatives folder.

Optimized version with:
- Reduced frame extraction (1 frame per 2 seconds instead of 0.3s)
- Rate limiting delays between API calls
- Automatic retry with exponential backoff
"""

import os
import sys
import asyncio
import time
from pathlib import Path

# Load API key from .env
from dotenv import load_dotenv
load_dotenv(override=True)
# Override frame extraction interval to reduce API load
os.environ['FRAME_EXTRACTION_INTERVAL'] = '2.0'  # 1 frame per 2 seconds

sys.path.insert(0, str(Path(__file__).parent))

from test_pipeline import process_creative

# Rate limiting settings
MIN_DELAY_BETWEEN_CREATIVES = 30  # seconds between creatives
RETRY_DELAY_ON_QUOTA = 60  # seconds to wait on quota errors


async def process_with_retry(video_file: Path, max_retries: int = 3) -> tuple:
    """Process a creative with automatic retry on rate limit errors."""
    for attempt in range(max_retries):
        try:
            creative_id = await process_creative(str(video_file))
            if creative_id:
                return (video_file.name, creative_id, "✅ Success")
            else:
                return (video_file.name, None, "❌ Failed")
        except Exception as e:
            error_str = str(e)
            
            # Check if it's a rate limit error
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str or "503" in error_str:
                if attempt < max_retries - 1:
                    wait_time = RETRY_DELAY_ON_QUOTA * (attempt + 1)
                    print(f"   ⏳ Rate limited. Waiting {wait_time}s before retry {attempt + 2}/{max_retries}...")
                    await asyncio.sleep(wait_time)
                    continue
            
            return (video_file.name, None, f"❌ Error: {error_str[:100]}")
    
    return (video_file.name, None, "❌ Max retries exceeded")


async def main():
    test_folder = Path("test creatvives")
    if not test_folder.exists():
        print(f"❌ Folder not found: {test_folder}")
        return
    
    video_files = list(test_folder.glob("*.mp4"))
    if not video_files:
        print(f"❌ No MP4 files found in {test_folder}")
        return
    
    print(f"\n📁 Found {len(video_files)} video files to process")
    print(f"⚙️  Settings:")
    print(f"   - Frame extraction: 1 frame per 2 seconds (reduced API load)")
    print(f"   - Delay between creatives: {MIN_DELAY_BETWEEN_CREATIVES}s")
    print(f"   - Retry delay on quota: {RETRY_DELAY_ON_QUOTA}s\n")
    
    results = []
    start_time = time.time()
    
    for i, video_file in enumerate(video_files, 1):
        print(f"\n{'='*70}")
        print(f"[{i}/{len(video_files)}] Processing: {video_file.name}")
        print(f"{'='*70}\n")
        
        result = await process_with_retry(video_file)
        results.append(result)
        
        print(f"\n   Result: {result[2]}")
        
        # Wait between creatives to avoid rate limiting
        if i < len(video_files):
            print(f"\n⏳ Waiting {MIN_DELAY_BETWEEN_CREATIVES}s before next creative...")
            await asyncio.sleep(MIN_DELAY_BETWEEN_CREATIVES)
    
    elapsed = time.time() - start_time
    
    # Summary
    print(f"\n{'='*70}")
    print("📊 PROCESSING SUMMARY")
    print(f"{'='*70}\n")
    
    for filename, creative_id, status in results:
        print(f"{status} {filename}")
        if creative_id:
            print(f"   Creative ID: {creative_id}")
    
    successful = sum(1 for _, _, status in results if "✅" in status)
    print(f"\n✅ Successfully processed: {successful}/{len(results)}")
    print(f"⏱️  Total time: {elapsed:.1f}s")

if __name__ == "__main__":
    asyncio.run(main())
