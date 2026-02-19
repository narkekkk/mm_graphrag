#!/usr/bin/env python3
"""
Batch process all creatives from test creative folders.

Usage:
    python3 batch_process_test_creatives.py
"""

import os
import sys
import asyncio
import json
import time
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(override=True)

sys.path.insert(0, str(Path(__file__).parent))

from test_pipeline import process_creative

DELAY_BETWEEN_CREATIVES = 15
RETRY_DELAY_ON_QUOTA = 60

TEST_FOLDERS = [
    "test creatives 1",
    "test creatives 2",
    "test creatives 3",
]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".webm", ".mkv"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}


def collect_files() -> list[Path]:
    files = []
    for folder_name in TEST_FOLDERS:
        folder = Path(folder_name)
        if not folder.exists():
            print(f"  WARNING: Folder not found: {folder_name}")
            continue
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS:
                files.append(f)
    return files


async def process_with_retry(video_file: Path, index: int, total: int, max_retries: int = 3) -> dict:
    result = {
        "file": str(video_file),
        "folder": video_file.parent.name,
        "filename": video_file.name,
        "creative_id": None,
        "status": "pending",
        "error": None,
        "duration_s": 0,
    }

    for attempt in range(max_retries):
        t0 = time.time()
        try:
            creative_id = await process_creative(str(video_file))
            result["duration_s"] = round(time.time() - t0, 1)
            if creative_id:
                result["creative_id"] = creative_id
                result["status"] = "success"
            else:
                result["status"] = "failed"
            return result

        except Exception as e:
            result["duration_s"] = round(time.time() - t0, 1)
            error_str = str(e)

            if any(code in error_str for code in ("429", "RESOURCE_EXHAUSTED", "503")):
                if attempt < max_retries - 1:
                    wait = RETRY_DELAY_ON_QUOTA * (attempt + 1)
                    print(f"   Rate limited. Waiting {wait}s before retry {attempt + 2}/{max_retries}...")
                    await asyncio.sleep(wait)
                    continue

            result["status"] = "error"
            result["error"] = error_str[:200]
            return result

    result["status"] = "error"
    result["error"] = "Max retries exceeded"
    return result


async def main():
    print(f"\n{'='*70}")
    print("  BATCH CREATIVE PROCESSING")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*70}\n")

    files = collect_files()
    if not files:
        print("No creative files found.")
        return

    print(f"Found {len(files)} files across {len(TEST_FOLDERS)} folders:\n")
    for i, f in enumerate(files, 1):
        size_mb = f.stat().st_size / 1024 / 1024
        print(f"  {i:2d}. [{f.parent.name}] {f.name} ({size_mb:.1f} MB)")

    print(f"\nSettings:")
    print(f"  Delay between creatives: {DELAY_BETWEEN_CREATIVES}s")
    print(f"  Retry delay on quota:    {RETRY_DELAY_ON_QUOTA}s\n")

    results = []
    start_time = time.time()

    for i, f in enumerate(files, 1):
        print(f"\n{'='*70}")
        print(f"  [{i}/{len(files)}] {f.parent.name}/{f.name}")
        print(f"{'='*70}\n")

        result = await process_with_retry(f, i, len(files))
        results.append(result)

        status_icon = "OK" if result["status"] == "success" else "FAIL"
        print(f"\n  >> {status_icon} ({result['duration_s']}s)")

        if i < len(files):
            print(f"\n  Waiting {DELAY_BETWEEN_CREATIVES}s before next...")
            await asyncio.sleep(DELAY_BETWEEN_CREATIVES)

    elapsed = time.time() - start_time

    print(f"\n{'='*70}")
    print("  PROCESSING SUMMARY")
    print(f"{'='*70}\n")

    success_count = 0
    for r in results:
        icon = "OK  " if r["status"] == "success" else "FAIL"
        line = f"  {icon} [{r['folder']}] {r['filename']}"
        if r["creative_id"]:
            line += f"  ->  {r['creative_id']}"
            success_count += 1
        if r["error"]:
            line += f"  ERROR: {r['error'][:80]}"
        print(line)

    print(f"\n  Processed: {success_count}/{len(results)} successful")
    print(f"  Total time: {elapsed:.0f}s ({elapsed/60:.1f} min)\n")

    report_path = Path("processing_results_batch.json")
    with open(report_path, "w") as fp:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_files": len(results),
            "successful": success_count,
            "elapsed_seconds": round(elapsed, 1),
            "results": results,
        }, fp, indent=2)
    print(f"  Report saved: {report_path}\n")


if __name__ == "__main__":
    asyncio.run(main())
