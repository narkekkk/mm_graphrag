#!/usr/bin/env python3
"""Test the super-detailed video analysis prompt."""

import sys
import time
import base64
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import google.generativeai as genai
from src.core.config import get_settings
from prompts.video_analysis_prompt import VIDEO_ANALYSIS_PROMPT

settings = get_settings()
genai.configure(api_key=settings.google_api_key)


def analyze_video_detailed(video_path: Path):
    """Analyze video with super-detailed prompt."""
    
    print(f"\n{'='*70}")
    print(f"🎬 DETAILED VIDEO ANALYSIS")
    print(f"{'='*70}")
    print(f"File: {video_path.name}")
    print(f"Size: {video_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"Model: {settings.vision_model}")
    print(f"{'='*70}\n")
    
    # Read video
    with open(video_path, "rb") as f:
        video_data = f.read()
    
    # Initialize model
    model = genai.GenerativeModel(settings.vision_model)
    
    print("📹 Sending video to Gemini...")
    start_time = time.time()
    
    video_part = {
        "mime_type": "video/mp4",
        "data": base64.b64encode(video_data).decode("utf-8"),
    }
    
    response = model.generate_content(
        [VIDEO_ANALYSIS_PROMPT, video_part],
        generation_config=genai.GenerationConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    
    elapsed = time.time() - start_time
    print(f"✅ Analysis complete in {elapsed:.1f}s\n")
    
    # Parse result
    try:
        result = json.loads(response.text)
    except json.JSONDecodeError:
        print("❌ Failed to parse JSON, raw response:")
        print(response.text[:2000])
        return None
    
    # Save full result
    output_file = video_path.parent / f"{video_path.stem}_analysis.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"💾 Full analysis saved: {output_file}\n")
    
    # Print summary
    print_summary(result)
    
    return result


def print_summary(result):
    """Print a summary of the analysis."""
    
    print("=" * 70)
    print("📊 ANALYSIS SUMMARY")
    print("=" * 70)
    
    # Video metadata
    meta = result.get('video_metadata', {})
    print(f"\n📹 Video: {meta.get('estimated_duration_seconds', '?')}s, {meta.get('aspect_ratio', '?')}")
    
    # Scenes
    scenes = result.get('scenes', [])
    print(f"\n🎬 Scenes: {len(scenes)}")
    
    total_elements = 0
    total_people = 0
    total_text = 0
    total_audio = 0
    
    for i, scene in enumerate(scenes, 1):
        scene_type = scene.get('scene_type', 'unknown')
        ts_start = scene.get('timestamp_start', 0)
        ts_end = scene.get('timestamp_end', 0)
        
        visual_elems = scene.get('visual_elements', [])
        people = scene.get('people', [])
        texts = scene.get('text_overlays', [])
        audio = scene.get('audio_elements', [])
        
        total_elements += len(visual_elems)
        total_people += len(people)
        total_text += len(texts)
        total_audio += len(audio)
        
        print(f"\n  Scene {i}: {scene_type.upper()} ({ts_start}s - {ts_end}s)")
        print(f"    Visual elements: {len(visual_elems)}")
        print(f"    People: {len(people)}")
        print(f"    Text overlays: {len(texts)}")
        
        # Show text content
        for text in texts[:3]:
            content = text.get('content', '')[:50]
            text_type = text.get('text_type', '')
            print(f"      📝 [{text_type}] \"{content}\"")
    
    # Hooks
    hooks = result.get('hooks_analysis', {})
    primary_hook = hooks.get('primary_hook', {})
    print(f"\n🎣 Primary Hook: {primary_hook.get('type', 'unknown')}")
    print(f"   \"{primary_hook.get('hook_text', 'N/A')[:60]}\"")
    
    # CTA
    cta = result.get('cta_analysis', {})
    primary_cta = cta.get('primary_cta', {})
    print(f"\n🎯 CTA: \"{primary_cta.get('text', 'N/A')}\"")
    print(f"   Type: {primary_cta.get('type', 'unknown')}")
    
    # Target audience
    audience = result.get('target_audience_signals', {})
    print(f"\n👥 Target Audience:")
    print(f"   Age: {audience.get('age_range', 'unknown')}")
    print(f"   Gender: {audience.get('gender_focus', 'unknown')}")
    print(f"   Pain points: {audience.get('pain_points', [])}")
    
    # Marketing psychology
    psych = result.get('marketing_psychology', {})
    print(f"\n🧠 Psychology:")
    print(f"   Primary emotion: {psych.get('primary_emotion_target', 'unknown')}")
    print(f"   Techniques: {psych.get('persuasion_techniques', [])[:5]}")
    
    # Transcript
    transcript = result.get('transcript', {})
    if transcript.get('full_text'):
        print(f"\n📜 Transcript ({transcript.get('word_count', 0)} words):")
        print(f"   \"{transcript.get('full_text', '')[:200]}...\"")
    
    # Unique assets
    assets = result.get('unique_assets', {}).get('reusable_elements', [])
    if assets:
        print(f"\n💎 Reusable Assets: {len(assets)}")
        for asset in assets[:5]:
            print(f"   - {asset.get('asset_type')}: {asset.get('description', '')[:50]}")
    
    # Performance predictions
    perf = result.get('performance_predictions', {})
    print(f"\n⚡ Performance Predictions:")
    print(f"   Hook strength: {perf.get('hook_strength', 'unknown')}")
    print(f"   Scroll-stopping: {perf.get('scroll_stopping_potential', '?')}/10")
    print(f"   Watch time: {perf.get('watch_time_prediction', 'unknown')}")
    
    # Totals
    print(f"\n{'='*70}")
    print(f"📈 TOTALS:")
    print(f"   Scenes: {len(scenes)}")
    print(f"   Visual elements: {total_elements}")
    print(f"   People detected: {total_people}")
    print(f"   Text overlays: {total_text}")
    print(f"   Audio elements: {total_audio}")
    print(f"{'='*70}\n")


def main():
    creatives_dir = Path(__file__).parent / "creatives"
    videos = sorted(creatives_dir.glob("*.mp4"))
    
    if not videos:
        print("No videos found")
        return
    
    # Use a specific video or first one
    video_path = videos[0]
    
    result = analyze_video_detailed(video_path)
    
    if result:
        print("✅ Analysis complete!")
    else:
        print("❌ Analysis failed")


if __name__ == "__main__":
    main()
