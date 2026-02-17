#!/usr/bin/env python3
"""
Test direct video analysis with Gemini API.
Compares video input vs frame extraction approach.
"""

import sys
import time
import base64
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import google.generativeai as genai
from src.core.config import get_settings

settings = get_settings()
genai.configure(api_key=settings.google_api_key)


SCENE_GRAPH_PROMPT = """Analyze this video advertisement and extract a detailed scene graph.

For EACH distinct scene/moment in the video, create nodes with timestamps.

Return JSON:
{
  "scenes": [
    {
      "timestamp_start": 0.0,
      "timestamp_end": 3.5,
      "scene_type": "hook|testimonial|demo|cta|transition",
      "elements": [
        {
          "id": "unique_id",
          "type": "person|object|text|graphic|background|audio_cue",
          "label": "descriptive label",
          "visual_features": "color, position, action",
          "prominence": "high|medium|low"
        }
      ]
    }
  ],
  "total_duration": 40.0,
  "scene_count": 5,
  "key_messages": ["message1", "message2"],
  "visual_style": "description",
  "target_emotion": "curiosity|excitement|trust|urgency"
}

Be thorough - identify ALL visual elements in each scene segment.
Return ONLY valid JSON."""


def test_video_analysis(video_path: Path):
    """Test direct video analysis."""
    
    print(f"\n{'='*60}")
    print(f"Testing: {video_path.name}")
    print(f"Size: {video_path.stat().st_size / 1024 / 1024:.2f} MB")
    print(f"{'='*60}\n")
    
    # Read video
    with open(video_path, "rb") as f:
        video_data = f.read()
    
    # Initialize model
    model = genai.GenerativeModel(settings.vision_model)
    
    # Method 1: Direct video input
    print("📹 Testing DIRECT VIDEO input...")
    start_time = time.time()
    
    try:
        video_part = {
            "mime_type": "video/mp4",
            "data": base64.b64encode(video_data).decode("utf-8"),
        }
        
        response = model.generate_content(
            [SCENE_GRAPH_PROMPT, video_part],
            generation_config=genai.GenerationConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        
        elapsed = time.time() - start_time
        
        print(f"✅ Success! Time: {elapsed:.2f}s")
        print(f"\nResponse preview:")
        print("-" * 40)
        
        # Parse and show summary
        import json
        try:
            result = json.loads(response.text)
            scenes = result.get("scenes", [])
            print(f"Scenes detected: {len(scenes)}")
            print(f"Total duration: {result.get('total_duration', 'N/A')}s")
            print(f"Key messages: {result.get('key_messages', [])}")
            
            total_elements = 0
            for scene in scenes:
                elements = scene.get("elements", [])
                total_elements += len(elements)
                print(f"\n  Scene {scene.get('timestamp_start', 0)}-{scene.get('timestamp_end', 0)}s ({scene.get('scene_type', 'unknown')}):")
                for elem in elements[:3]:  # Show first 3
                    print(f"    - {elem.get('type')}: {elem.get('label')}")
                if len(elements) > 3:
                    print(f"    ... and {len(elements) - 3} more elements")
            
            print(f"\n📊 Total elements extracted: {total_elements}")
            
        except json.JSONDecodeError:
            print(response.text[:500])
        
        return {
            "success": True,
            "time": elapsed,
            "response": response.text,
        }
        
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ Failed: {e}")
        return {
            "success": False,
            "time": elapsed,
            "error": str(e),
        }


def main():
    # Find a test video
    creatives_dir = Path(__file__).parent / "creatives"
    videos = list(creatives_dir.glob("*.mp4"))[:1]
    
    if not videos:
        print("No videos found in creatives/")
        return
    
    print("\n" + "=" * 60)
    print("🎬 GEMINI DIRECT VIDEO ANALYSIS TEST")
    print("=" * 60)
    print(f"Model: {settings.vision_model}")
    print(f"Videos to test: {len(videos)}")
    
    for video_path in videos:
        result = test_video_analysis(video_path)
        
        if result["success"]:
            print(f"\n✅ Video analysis successful!")
        else:
            print(f"\n❌ Video analysis failed: {result.get('error')}")


if __name__ == "__main__":
    main()
