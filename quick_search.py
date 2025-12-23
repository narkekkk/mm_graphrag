#!/usr/bin/env python3
"""
Quick search for specific text/element in video creatives using Gemini Vision.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import google.generativeai as genai

# Configure Gemini
genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))

SEARCH_PROMPT = """Analyze this video advertisement carefully.

QUESTION: Does this video contain the text "{query}" anywhere on screen?

Look for:
- On-screen text overlays
- UI elements showing this text
- Any appearance of this exact text or very similar

Response format:
- If YES: respond with "FOUND: [timestamp or description where you see it]"
- If NO: respond with "NOT_FOUND"

Be precise - only say FOUND if you actually see "{query}" or very close match."""


async def search_in_video(video_path: Path, query: str, model) -> dict:
    """Search for query in a single video."""
    try:
        # Read video
        with open(video_path, "rb") as f:
            video_data = f.read()
        
        # Upload to Gemini
        video_file = genai.upload_file(
            path=str(video_path),
            mime_type="video/mp4"
        )
        
        # Wait for processing
        while video_file.state.name == "PROCESSING":
            await asyncio.sleep(1)
            video_file = genai.get_file(video_file.name)
        
        if video_file.state.name == "FAILED":
            return {"status": "error", "error": "Video processing failed"}
        
        # Search
        prompt = SEARCH_PROMPT.format(query=query)
        response = model.generate_content([video_file, prompt])
        
        result_text = response.text.strip()
        
        # Cleanup uploaded file
        try:
            genai.delete_file(video_file.name)
        except:
            pass
        
        if "FOUND" in result_text.upper():
            return {"status": "found", "details": result_text}
        else:
            return {"status": "not_found"}
            
    except Exception as e:
        return {"status": "error", "error": str(e)}


async def main():
    query = os.environ.get("SEARCH_QUERY", "96.4GB")
    max_videos = int(os.environ.get("MAX_VIDEOS", 50))
    
    print(f"\n🔍 Searching for: '{query}'")
    print(f"📁 Max videos to scan: {max_videos}\n")
    
    # Paths
    scrapers_dir = Path(__file__).parent.parent / "scrapers"
    manifest_path = scrapers_dir / "output-test" / "creatives" / "manifest.json"
    videos_dir = scrapers_dir / "output-test" / "creatives" / "videos"
    
    # Load manifest
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    # Filter only videos
    video_files = [f for f in manifest["files"] if f["type"] == "video"][:max_videos]
    
    print(f"📹 Scanning {len(video_files)} videos...\n")
    
    # Initialize Gemini model
    model = genai.GenerativeModel("gemini-2.0-flash-exp")
    
    found_creatives = []
    start_time = time.time()
    
    for i, file_info in enumerate(video_files):
        ad_id = file_info["adId"]
        local_path = file_info["localPath"]
        
        if local_path.startswith("output-test"):
            video_path = scrapers_dir / local_path
        else:
            video_path = Path(local_path)
        
        if not video_path.exists():
            print(f"  [{i+1}/{len(video_files)}] ⚠️  {ad_id} - file not found")
            continue
        
        print(f"  [{i+1}/{len(video_files)}] 🔄 Scanning {ad_id}...", end=" ", flush=True)
        
        result = await search_in_video(video_path, query, model)
        
        if result["status"] == "found":
            print(f"✅ FOUND!")
            print(f"      → {result['details']}")
            found_creatives.append({
                "ad_id": ad_id,
                "path": str(video_path),
                "details": result["details"]
            })
        elif result["status"] == "error":
            print(f"❌ Error: {result['error'][:50]}")
        else:
            print("❌ Not found")
        
        # Rate limit protection
        await asyncio.sleep(1)
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print(f"🔍 SEARCH RESULTS FOR: '{query}'")
    print("=" * 60)
    
    if found_creatives:
        print(f"\n✅ Found in {len(found_creatives)} creative(s):\n")
        for creative in found_creatives:
            print(f"  📹 Ad ID: {creative['ad_id']}")
            print(f"     Path: {creative['path']}")
            print(f"     Details: {creative['details']}\n")
    else:
        print(f"\n❌ Text '{query}' not found in {len(video_files)} scanned videos")
    
    print(f"\n⏱️  Total time: {elapsed:.1f}s ({elapsed/len(video_files):.1f}s per video)")
    print("=" * 60 + "\n")
    
    # Save results
    results_path = Path(__file__).parent / f"search_results_{query.replace(' ', '_')}.json"
    with open(results_path, "w") as f:
        json.dump({
            "query": query,
            "scanned": len(video_files),
            "found": found_creatives,
            "time_seconds": elapsed
        }, f, indent=2)
    print(f"💾 Results saved to: {results_path}")


if __name__ == "__main__":
    asyncio.run(main())
