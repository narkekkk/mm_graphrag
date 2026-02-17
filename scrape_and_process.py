#!/usr/bin/env python3
"""
Orchestration script to scrape Facebook Ads and process them through MMGraphRAG pipeline.

Usage:
    # Scrape from a Facebook Page by ID
    python3 scrape_and_process.py --page-id 102120057962217 --max-ads 100

    # Scrape from a full URL
    python3 scrape_and_process.py --url "https://www.facebook.com/ads/library/?..." --max-ads 100

    # Process already downloaded creatives
    python3 scrape_and_process.py --process-only --input-dir ./scraped_creatives
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
import urllib.request
import urllib.error
import ssl
import hashlib

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.core.config import get_settings
from src.services.vision_analyzer import get_vision_analyzer
from src.services.pipeline_manager import get_pipeline_manager
from src.db.neo4j import get_neo4j_client
from src.db.qdrant import get_qdrant_client

settings = get_settings()

# Paths
SCRAPERS_DIR = Path(__file__).parent / "scrapers"  # Now integrated within the project
OUTPUT_DIR = Path(__file__).parent / "scraped_creatives"
PROCESSED_DIR = OUTPUT_DIR / "processed"


class FacebookScraper:
    """Wrapper for the Node.js Facebook Ads scraper."""

    def __init__(self, scrapers_dir: Path):
        self.scrapers_dir = scrapers_dir
        self.output_dir = OUTPUT_DIR / "raw"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def scrape(
        self,
        page_id: Optional[str] = None,
        url: Optional[str] = None,
        max_pages: int = 50,
        headless: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Run the Facebook Ads scraper.

        Returns list of scraped ad data.
        """
        print(f"\n{'='*60}")
        print("STEP 1: Scraping Facebook Ads Library")
        print(f"{'='*60}\n")

        # Build command
        cmd = [
            "npx", "tsx", "src/cli/runScraper.ts",
            "--platform", "facebook",
            "--max-pages", str(max_pages),
            "--output-dir", str(self.output_dir),
            "--output", "json",
            "--no-persist",  # Don't need DB for this
        ]

        if page_id:
            cmd.extend(["--facebook-page-id", page_id])
            print(f"Scraping ads from Facebook Page ID: {page_id}")
        elif url:
            cmd.extend(["--query", url])
            print(f"Scraping ads from URL: {url}")

        if headless:
            cmd.append("--headless")
        else:
            cmd.append("--headed")

        print(f"Command: {' '.join(cmd)}\n")

        # Run scraper
        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.scrapers_dir),
                capture_output=True,
                text=True,
                timeout=600,  # 10 minute timeout
            )

            if result.returncode != 0:
                print(f"Scraper stderr: {result.stderr}")
                raise RuntimeError(f"Scraper failed with code {result.returncode}")

            print(result.stdout)

        except subprocess.TimeoutExpired:
            print("Warning: Scraper timed out, checking for partial results...")
        except FileNotFoundError:
            print("Error: Node.js/npx not found. Make sure Node.js is installed.")
            print("Checking for existing scraped data...")

        # Load results from output JSON
        ads = self._load_scraped_ads()
        print(f"\nLoaded {len(ads)} ads from scraper output")

        return ads

    def _load_scraped_ads(self) -> List[Dict[str, Any]]:
        """Load ads from the most recent scraper output."""
        json_files = list(self.output_dir.glob("*.json"))

        if not json_files:
            print("No JSON files found in output directory")
            return []

        # Get the most recent file
        latest_file = max(json_files, key=lambda f: f.stat().st_mtime)
        print(f"Loading ads from: {latest_file}")

        with open(latest_file) as f:
            data = json.load(f)

        # Handle both array and object formats
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "ads" in data:
            return data["ads"]
        elif isinstance(data, dict):
            return [data]

        return []


class CreativeDownloader:
    """Download creative files (videos/images) from scraped ads."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.videos_dir = output_dir / "videos"
        self.images_dir = output_dir / "images"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        # Create SSL context that doesn't verify certificates (for CDN URLs)
        self.ssl_context = ssl.create_default_context()
        self.ssl_context.check_hostname = False
        self.ssl_context.verify_mode = ssl.CERT_NONE

    def download_all(
        self,
        ads: List[Dict[str, Any]],
        max_ads: int = 100,
        concurrency: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Download creatives from ads.

        Returns list of ads with local file paths.
        """
        print(f"\n{'='*60}")
        print("STEP 2: Downloading Creative Files")
        print(f"{'='*60}\n")

        # Filter ads with media URLs
        ads_with_media = []
        for ad in ads[:max_ads]:
            assets = ad.get("assets", {})
            if assets.get("videoUrl") or assets.get("imageUrl"):
                ads_with_media.append(ad)

        print(f"Found {len(ads_with_media)} ads with downloadable media (max: {max_ads})")

        downloaded = []
        failed = 0
        skipped = 0

        for i, ad in enumerate(ads_with_media, 1):
            ad_id = ad.get("adId", str(uuid4())[:8])
            assets = ad.get("assets", {})

            # Try video first, then image
            video_url = assets.get("videoUrl")
            image_url = assets.get("imageUrl")
            thumbnail_url = assets.get("thumbnailUrl")

            result = None

            if video_url:
                result = self._download_file(video_url, ad_id, "video")

            if not result and image_url:
                result = self._download_file(image_url, ad_id, "image")

            if not result and thumbnail_url:
                result = self._download_file(thumbnail_url, ad_id, "image")

            if result:
                ad["local_path"] = result["path"]
                ad["media_type"] = result["type"]
                downloaded.append(ad)
                print(f"[{i}/{len(ads_with_media)}] Downloaded: {ad_id} ({result['type']})")
            else:
                failed += 1
                print(f"[{i}/{len(ads_with_media)}] Failed: {ad_id}")

            # Progress every 10 ads
            if i % 10 == 0:
                print(f"\nProgress: {i}/{len(ads_with_media)} ({len(downloaded)} downloaded, {failed} failed)\n")

        print(f"\nDownload complete: {len(downloaded)} success, {failed} failed, {skipped} skipped")

        # Save metadata
        metadata_path = self.output_dir / "download_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump({
                "timestamp": datetime.utcnow().isoformat(),
                "total_ads": len(ads),
                "downloaded": len(downloaded),
                "failed": failed,
                "ads": downloaded,
            }, f, indent=2)

        return downloaded

    def _download_file(
        self,
        url: str,
        ad_id: str,
        media_type: str,
    ) -> Optional[Dict[str, Any]]:
        """Download a single file."""
        if not url or not url.startswith("http"):
            return None

        # Determine output path
        if media_type == "video":
            ext = "mp4"
            output_path = self.videos_dir / f"{ad_id}.{ext}"
        else:
            ext = self._get_image_ext(url)
            output_path = self.images_dir / f"{ad_id}.{ext}"

        # Skip if already exists
        if output_path.exists() and output_path.stat().st_size > 1000:
            return {"path": str(output_path), "type": media_type}

        # Download
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                "Accept": "*/*",
                "Referer": "https://www.facebook.com/ads/library/",
            }

            request = urllib.request.Request(url, headers=headers)

            with urllib.request.urlopen(request, timeout=30, context=self.ssl_context) as response:
                data = response.read()

                if len(data) < 1000:
                    return None

                with open(output_path, "wb") as f:
                    f.write(data)

                return {"path": str(output_path), "type": media_type}

        except Exception as e:
            # Try without SSL verification
            try:
                with urllib.request.urlopen(url, timeout=30, context=self.ssl_context) as response:
                    data = response.read()
                    if len(data) > 1000:
                        with open(output_path, "wb") as f:
                            f.write(data)
                        return {"path": str(output_path), "type": media_type}
            except:
                pass
            return None

    def _get_image_ext(self, url: str) -> str:
        """Get image extension from URL."""
        url_lower = url.lower()
        if ".png" in url_lower:
            return "png"
        elif ".gif" in url_lower:
            return "gif"
        elif ".webp" in url_lower:
            return "webp"
        return "jpg"


class PipelineProcessor:
    """Process downloaded creatives through MMGraphRAG pipeline."""

    def __init__(self):
        self.vision_analyzer = None
        self.pipeline_manager = None
        self.processed_dir = PROCESSED_DIR
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    async def initialize(self):
        """Initialize the pipeline services."""
        print(f"\n{'='*60}")
        print("STEP 3: Processing Creatives through MMGraphRAG")
        print(f"{'='*60}\n")

        print("Initializing services...")

        # Initialize Qdrant
        try:
            qdrant = get_qdrant_client()
            await qdrant.ensure_collection()
            print("  - Qdrant: OK")
        except Exception as e:
            print(f"  - Qdrant: Failed ({e})")

        # Check Neo4j
        try:
            neo4j = get_neo4j_client()
            if neo4j.verify_connectivity():
                print("  - Neo4j: OK")
            else:
                print("  - Neo4j: Not connected (graph features limited)")
        except Exception as e:
            print(f"  - Neo4j: Failed ({e})")

        # Initialize analyzers
        self.vision_analyzer = get_vision_analyzer()
        self.pipeline_manager = get_pipeline_manager()
        print("  - Vision Analyzer: OK")
        print("  - Pipeline Manager: OK")

    async def process_all(
        self,
        ads: List[Dict[str, Any]],
        competitor_name: str = "Facebook Advertiser",
    ) -> List[Dict[str, Any]]:
        """Process all downloaded creatives."""
        await self.initialize()

        results = []
        failed = 0

        print(f"\nProcessing {len(ads)} creatives...\n")

        for i, ad in enumerate(ads, 1):
            local_path = ad.get("local_path")
            if not local_path or not Path(local_path).exists():
                print(f"[{i}/{len(ads)}] Skipped (no file): {ad.get('adId', 'unknown')}")
                failed += 1
                continue

            try:
                result = await self._process_single(
                    ad=ad,
                    file_path=local_path,
                    competitor_name=competitor_name,
                )
                results.append(result)
                print(f"[{i}/{len(ads)}] Processed: {ad.get('adId', 'unknown')}")

                # Show extracted elements
                if result.get("extracted"):
                    ext = result["extracted"]
                    print(f"           Hooks: {len(ext.get('hooks', []))}, "
                          f"Speakers: {len(ext.get('speakers', []))}, "
                          f"Objects: {len(ext.get('objects', []))}, "
                          f"CTAs: {len(ext.get('ctas', []))}")

            except Exception as e:
                print(f"[{i}/{len(ads)}] Failed: {ad.get('adId', 'unknown')} - {str(e)[:50]}")
                failed += 1

            # Progress every 10
            if i % 10 == 0:
                print(f"\nProgress: {i}/{len(ads)} ({len(results)} processed, {failed} failed)\n")

        print(f"\nProcessing complete: {len(results)} success, {failed} failed")

        # Save results
        results_path = self.processed_dir / "processing_results.json"
        with open(results_path, "w") as f:
            json.dump({
                "timestamp": datetime.utcnow().isoformat(),
                "total": len(ads),
                "processed": len(results),
                "failed": failed,
                "results": results,
            }, f, indent=2, default=str)

        print(f"Results saved to: {results_path}")

        return results

    async def _process_single(
        self,
        ad: Dict[str, Any],
        file_path: str,
        competitor_name: str,
    ) -> Dict[str, Any]:
        """Process a single creative."""
        path = Path(file_path)
        media_type = ad.get("media_type", "image")

        # Read file
        with open(path, "rb") as f:
            visual_data = f.read()

        # Determine MIME type
        if media_type == "video":
            mime_type = "video/mp4"
        elif path.suffix.lower() == ".png":
            mime_type = "image/png"
        elif path.suffix.lower() in [".gif"]:
            mime_type = "image/gif"
        else:
            mime_type = "image/jpeg"

        # Analyze with Vision LLM
        if media_type == "video":
            extracted = await self.vision_analyzer.analyze_video(visual_data, mime_type)
        else:
            extracted = await self.vision_analyzer.analyze_image(visual_data, mime_type)

        # Generate creative ID
        creative_id = str(uuid4())

        # Build knowledge graph
        graph_results = await self.pipeline_manager.build_knowledge_graph(
            creative_id=creative_id,
            extracted_assets=extracted,
            visual_data=visual_data,
            mime_type=mime_type,
            file_name=path.name,
            media_type=media_type,
            source="facebook_ads",
            competitor_name=competitor_name,
            build_both=True,
        )

        return {
            "creative_id": creative_id,
            "ad_id": ad.get("adId"),
            "advertiser": ad.get("advertiserName", competitor_name),
            "local_path": file_path,
            "media_type": media_type,
            "extracted": {
                "hooks": len(extracted.hooks),
                "speakers": len(extracted.speakers),
                "objects": len(extracted.objects),
                "emotions": len(extracted.emotions),
                "ctas": len(extracted.ctas),
                "scenarios": len(extracted.scenarios),
                "contexts": len(extracted.contexts),
                "summary": extracted.overall_summary[:200] if extracted.overall_summary else None,
            },
            "graph_results": graph_results,
        }


async def main():
    parser = argparse.ArgumentParser(
        description="Scrape Facebook Ads and process through MMGraphRAG pipeline"
    )

    # Scraping options
    parser.add_argument(
        "--page-id",
        help="Facebook Page ID to scrape ads from",
    )
    parser.add_argument(
        "--url",
        help="Full Facebook Ads Library URL to scrape from",
    )
    parser.add_argument(
        "--max-ads",
        type=int,
        default=100,
        help="Maximum number of ads to process (default: 100)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=50,
        help="Maximum scroll pages for scraper (default: 50)",
    )

    # Processing options
    parser.add_argument(
        "--process-only",
        action="store_true",
        help="Skip scraping, only process already downloaded creatives",
    )
    parser.add_argument(
        "--scrape-only",
        action="store_true",
        help="Only scrape and download, skip processing",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Input directory for process-only mode",
    )
    parser.add_argument(
        "--competitor-name",
        default="Facebook Advertiser",
        help="Name to use for the competitor in the knowledge graph",
    )

    # Browser options
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Run browser in headed mode (visible)",
    )

    args = parser.parse_args()

    print("\n" + "="*60)
    print("Facebook Ads -> MMGraphRAG Pipeline")
    print("="*60)
    print(f"Timestamp: {datetime.utcnow().isoformat()}")
    print(f"Max ads: {args.max_ads}")
    print("="*60 + "\n")

    ads_with_files = []

    # Step 1 & 2: Scrape and Download
    if not args.process_only:
        if not args.page_id and not args.url:
            # Use the default page ID from the user's URL
            args.page_id = "102120057962217"
            print(f"Using default page ID: {args.page_id}")

        # Scrape
        scraper = FacebookScraper(SCRAPERS_DIR)
        ads = scraper.scrape(
            page_id=args.page_id,
            url=args.url,
            max_pages=args.max_pages,
            headless=not args.headed,
        )

        if not ads:
            print("\nNo ads scraped. Exiting.")
            return

        # Download
        downloader = CreativeDownloader(OUTPUT_DIR)
        ads_with_files = downloader.download_all(
            ads=ads,
            max_ads=args.max_ads,
        )
    else:
        # Load from existing downloads
        input_dir = args.input_dir or OUTPUT_DIR
        metadata_path = input_dir / "download_metadata.json"

        if metadata_path.exists():
            with open(metadata_path) as f:
                data = json.load(f)
                ads_with_files = data.get("ads", [])
            print(f"Loaded {len(ads_with_files)} ads from {metadata_path}")
        else:
            # Scan directories for files
            videos_dir = input_dir / "videos"
            images_dir = input_dir / "images"

            for video_file in videos_dir.glob("*.mp4"):
                ads_with_files.append({
                    "adId": video_file.stem,
                    "local_path": str(video_file),
                    "media_type": "video",
                })

            for image_file in images_dir.glob("*"):
                if image_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".gif", ".webp"]:
                    ads_with_files.append({
                        "adId": image_file.stem,
                        "local_path": str(image_file),
                        "media_type": "image",
                    })

            print(f"Found {len(ads_with_files)} files in {input_dir}")

    if not ads_with_files:
        print("\nNo creatives to process. Exiting.")
        return

    # Step 3: Process through pipeline
    if not args.scrape_only:
        processor = PipelineProcessor()
        results = await processor.process_all(
            ads=ads_with_files[:args.max_ads],
            competitor_name=args.competitor_name,
        )

        # Summary
        print(f"\n{'='*60}")
        print("PIPELINE COMPLETE")
        print(f"{'='*60}")
        print(f"Total creatives processed: {len(results)}")

        # Aggregate stats
        total_hooks = sum(r["extracted"]["hooks"] for r in results)
        total_ctas = sum(r["extracted"]["ctas"] for r in results)
        total_speakers = sum(r["extracted"]["speakers"] for r in results)

        print(f"Total hooks extracted: {total_hooks}")
        print(f"Total CTAs extracted: {total_ctas}")
        print(f"Total speakers identified: {total_speakers}")
        print(f"\nResults saved to: {PROCESSED_DIR}")
        print("\nYou can now query the knowledge graph:")
        print('  python3 test_pipeline.py compare "What hooks are most effective?"')
        print('  python3 test_pipeline.py query mm_graph_rag "What CTAs are used?"')
    else:
        print(f"\nScraping complete. Downloaded {len(ads_with_files)} creatives.")
        print(f"Files saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
