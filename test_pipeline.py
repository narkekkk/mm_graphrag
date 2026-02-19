#!/usr/bin/env python3
"""
Test script for comparing GraphRAG and MMGraphRAG pipelines.

Usage:
    # Process a local image/video and build knowledge graphs
    python3 test_pipeline.py process path/to/creative.mp4
    
    # Process with YOLO pre-detection (detects objects first, then LLM analyzes each)
    python3 test_pipeline.py process-yolo path/to/creative.mp4
    
    # Run YOLO detection only (no LLM, just see what YOLO finds)
    python3 test_pipeline.py yolo-detect path/to/creative.mp4
    
    # Compare pipelines with a query
    python3 test_pipeline.py compare "What hook strategies are most effective?"
    
    # Query specific pipeline
    python3 test_pipeline.py query graph_rag "What emotions are common?"
    python3 test_pipeline.py query mm_graph_rag "How do visuals support CTAs?"
"""

import os
import asyncio
import sys
import json
from pathlib import Path
from uuid import uuid4

# Load API key from .env before importing modules that use it
from dotenv import load_dotenv
load_dotenv(override=True)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.core.config import get_settings
from src.services.vision_analyzer import get_vision_analyzer
from src.services.graph_builder import get_graph_builder
from src.services.pipeline_manager import get_pipeline_manager, PipelineType
from src.services.graph_rag_adapter import get_graph_rag_adapter
from src.services.mm_graph_rag import get_mm_graph_rag_service


settings = get_settings()


async def process_creative(file_path: str):
    """Process a creative file and build knowledge graphs with both pipelines."""
    path = Path(file_path)
    
    if not path.exists():
        print(f"❌ File not found: {file_path}")
        return
    
    # Determine media type
    ext = path.suffix.lower()
    if ext in {'.mp4', '.mov', '.avi', '.webm', '.mkv'}:
        media_type = "video"
        mime_type = "video/mp4"
    elif ext in {'.jpg', '.jpeg', '.png', '.gif', '.webp'}:
        media_type = "image"
        mime_type = f"image/{ext[1:]}" if ext != '.jpg' else "image/jpeg"
    else:
        print(f"❌ Unsupported file type: {ext}")
        return
    
    print(f"\n📁 Processing: {path.name}")
    print(f"   Type: {media_type}")
    print(f"   Size: {path.stat().st_size / 1024 / 1024:.2f} MB\n")
    
    # Read file
    with open(path, "rb") as f:
        visual_data = f.read()
    
    # Generate creative ID
    creative_id = str(uuid4())
    print(f"📝 Creative ID: {creative_id}\n")
    
    # Step 1: Analyze with Vision LLM
    print("🔍 Analyzing creative with Gemini Vision...")
    vision_analyzer = get_vision_analyzer()
    
    try:
        if media_type == "video":
            extracted = await vision_analyzer.analyze_video(visual_data, mime_type)
        else:
            extracted = await vision_analyzer.analyze_image(visual_data, mime_type)
        
        print(f"   ✅ Extracted:")
        print(f"      - Hooks: {len(extracted.hooks)}")
        print(f"      - Speakers: {len(extracted.speakers)}")
        print(f"      - Objects: {len(extracted.objects)}")
        print(f"      - Emotions: {len(extracted.emotions)}")
        print(f"      - CTAs: {len(extracted.ctas)}")
        print(f"      - Scenarios: {len(extracted.scenarios)}")
        print(f"      - Contexts: {len(extracted.contexts)}")
        print(f"\n   Summary: {extracted.overall_summary[:200]}...\n")
        
    except Exception as e:
        print(f"   ❌ Vision analysis failed: {e}")
        return
    
    # Step 2: Build knowledge graphs with both pipelines
    manager = get_pipeline_manager()
    
    print("🔨 Building knowledge graphs...")
    
    results = await manager.build_knowledge_graph(
        creative_id=creative_id,
        extracted_assets=extracted,
        visual_data=visual_data,
        mime_type=mime_type,
        file_name=path.name,
        media_type=media_type,
        source="test_upload",
        build_both=True,
    )
    
    for pipeline, stats in results.items():
        print(f"\n   📊 {pipeline}:")
        if "error" in stats:
            print(f"      ❌ Error: {stats['error']}")
        else:
            for key, value in stats.items():
                if key not in ["pipeline", "creative_id", "scene_summary", "narrative_structure"]:
                    print(f"      - {key}: {value}")
    
    print(f"\n✅ Creative processed! ID: {creative_id}")
    print(f"\n💡 Now you can query both pipelines:")
    print(f'   python3 test_pipeline.py compare "What hooks are used in this creative?"')
    
    return creative_id


async def process_creative_yolo(file_path: str):
    """Process a creative file using YOLO pre-detection + per-crop LLM analysis."""
    path = Path(file_path)
    
    if not path.exists():
        print(f"❌ File not found: {file_path}")
        return
    
    ext = path.suffix.lower()
    if ext not in {'.mp4', '.mov', '.avi', '.webm', '.mkv'}:
        print(f"❌ YOLO mode requires video files, got: {ext}")
        return
    
    print(f"\n📁 Processing with YOLO: {path.name}")
    print(f"   Size: {path.stat().st_size / 1024 / 1024:.2f} MB\n")
    
    with open(path, "rb") as f:
        video_data = f.read()
    
    creative_id = str(uuid4())
    print(f"📝 Creative ID: {creative_id}\n")
    
    # Step 1: YOLO-enhanced analysis
    print("🔍 Running YOLO pre-detection + LLM crop analysis...")
    vision_analyzer = get_vision_analyzer()
    
    try:
        extracted, yolo_result = await vision_analyzer.analyze_video_with_yolo(
            video_data, "video/mp4"
        )
        
        print(f"\n   🎯 YOLO Detection Results:")
        print(f"      - Frames analyzed: {len(yolo_result.frame_results)}")
        print(f"      - Total detections: {yolo_result.total_detections}")
        print(f"      - Unique tracked objects: {yolo_result.unique_objects}")
        print(f"      - Classes: {yolo_result.class_counts}")
        
        print(f"\n   🧠 LLM Analysis Results:")
        print(f"      - Hooks: {len(extracted.hooks)}")
        print(f"      - Speakers: {len(extracted.speakers)}")
        print(f"      - Objects: {len(extracted.objects)}")
        print(f"      - Emotions: {len(extracted.emotions)}")
        print(f"      - CTAs: {len(extracted.ctas)}")
        print(f"      - Scenarios: {len(extracted.scenarios)}")
        print(f"      - Contexts: {len(extracted.contexts)}")
        
        print(f"\n   Summary: {extracted.overall_summary[:200]}...")
        
        # Print tracked object details
        print(f"\n   📋 Tracked Objects:")
        for obj in yolo_result.tracked_objects[:10]:
            print(
                f"      - [{obj.track_id}] {obj.class_name} "
                f"(conf: {obj.avg_confidence:.0%}, "
                f"frames: {obj.frame_count}, "
                f"time: {obj.first_seen:.1f}s-{obj.last_seen:.1f}s)"
            )
        
    except Exception as e:
        print(f"   ❌ YOLO analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 2: Build knowledge graph with YOLO mode
    print("\n🔨 Building YOLO-enhanced knowledge graph...")
    mm_service = get_mm_graph_rag_service()
    
    try:
        result = await mm_service.build_semantic_graph(
            creative_id=creative_id,
            video_data=video_data,
            mime_type="video/mp4",
            file_name=path.name,
            media_type="video",
            source="test_upload",
            use_yolo=True,
        )
        
        print(f"\n   📊 Knowledge Graph:")
        for key, value in result.items():
            if key not in ["pipeline", "creative_id", "summary"]:
                print(f"      - {key}: {value}")
        
    except Exception as e:
        print(f"   ❌ Graph building failed: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n✅ YOLO-enhanced processing complete! ID: {creative_id}")
    return creative_id


async def yolo_detect_only(file_path: str):
    """Run YOLO detection only (no LLM) to see what gets detected."""
    path = Path(file_path)
    
    if not path.exists():
        print(f"❌ File not found: {file_path}")
        return
    
    print(f"\n📁 YOLO Detection Only: {path.name}")
    print(f"   Size: {path.stat().st_size / 1024 / 1024:.2f} MB\n")
    
    with open(path, "rb") as f:
        video_data = f.read()
    
    from src.services.yolo_detector import get_yolo_detector
    
    print("🎯 Running YOLOv8 detection...")
    yolo = get_yolo_detector()
    result = yolo.analyze_video(video_data)
    
    print(f"\n📊 Results:")
    print(f"   Frames analyzed: {len(result.frame_results)}")
    print(f"   Total detections: {result.total_detections}")
    print(f"   Unique tracked objects: {result.unique_objects}")
    print(f"   Class distribution: {result.class_counts}")
    
    print(f"\n📋 Tracked Objects:")
    for obj in result.tracked_objects:
        det = obj.best_detection
        pos = det.relative_position if det else "?"
        size = det.relative_size if det else "?"
        print(
            f"   [{obj.track_id}] {obj.class_name}: "
            f"conf={obj.avg_confidence:.0%}, "
            f"frames={obj.frame_count}, "
            f"time={obj.first_seen:.1f}s-{obj.last_seen:.1f}s, "
            f"pos={pos}, size={size}"
        )
    
    print(f"\n📋 Per-Frame Breakdown:")
    for fr in result.frame_results:
        classes = [d.class_name for d in fr.detections]
        print(f"   Frame at {fr.timestamp:.1f}s: {len(fr.detections)} objects ({', '.join(classes) or 'none'})")
    
    return result


async def compare_pipelines(question: str):
    """Compare both pipelines with the same question."""
    print(f"\n🔄 Comparing pipelines for:")
    print(f"   \"{question}\"\n")
    
    manager = get_pipeline_manager()
    
    comparison = await manager.compare_pipelines(
        question=question,
        return_reasoning=True,
        analyze_differences=True,
    )
    
    print("=" * 60)
    print("📊 GraphRAG Result:")
    print("=" * 60)
    if comparison.graph_rag_result:
        result = comparison.graph_rag_result
        print(f"Success: {result.success}")
        print(f"Answer:\n{result.answer[:500]}...")
        if result.metrics:
            print(f"\nExecution time: {result.metrics.get('execution_time_ms', 0):.2f}ms")
    
    print("\n" + "=" * 60)
    print("🎯 MMGraphRAG Result (Multimodal):")
    print("=" * 60)
    if comparison.mm_graph_rag_result:
        result = comparison.mm_graph_rag_result
        print(f"Success: {result.success}")
        print(f"Answer:\n{result.answer[:500]}...")
        if result.metrics:
            print(f"\nExecution time: {result.metrics.get('execution_time_ms', 0):.2f}ms")
            print(f"Modalities used: {result.metrics.get('modalities_used', [])}")
    
    print("\n" + "=" * 60)
    print("📈 Comparison Analysis:")
    print("=" * 60)
    print(f"Answer similarity: {comparison.answer_similarity:.2%}")
    print(f"Time difference: {comparison.execution_time_diff_ms:.2f}ms")
    
    if comparison.graph_rag_unique_insights:
        print(f"\nGraphRAG unique insights:")
        for insight in comparison.graph_rag_unique_insights[:3]:
            print(f"  - {insight}")
    
    if comparison.mm_graph_rag_unique_insights:
        print(f"\nMMGraphRAG unique insights:")
        for insight in comparison.mm_graph_rag_unique_insights[:3]:
            print(f"  - {insight}")
    
    if comparison.visual_context_contribution:
        print(f"\nVisual context contribution:")
        print(f"  {comparison.visual_context_contribution}")


async def query_pipeline(pipeline_type: str, question: str):
    """Query a specific pipeline."""
    print(f"\n🔍 Querying {pipeline_type}:")
    print(f"   \"{question}\"\n")
    
    manager = get_pipeline_manager()
    
    try:
        ptype = PipelineType(pipeline_type)
    except ValueError:
        print(f"❌ Invalid pipeline type. Use 'graph_rag' or 'mm_graph_rag'")
        return
    
    result = await manager.query(
        question=question,
        pipeline_type=ptype,
        return_reasoning=True,
    )
    
    print("=" * 60)
    print(f"Pipeline: {result.pipeline_type}")
    print(f"Success: {result.success}")
    print("=" * 60)
    print(f"\nAnswer:\n{result.answer}")
    
    if result.reasoning_path:
        print(f"\n📝 Reasoning path:")
        for step in result.reasoning_path:
            print(f"  → {step}")
    
    if result.metrics:
        print(f"\n⏱️ Metrics:")
        print(f"  - Execution time: {result.metrics.get('execution_time_ms', 0):.2f}ms")
        print(f"  - Modalities: {result.metrics.get('modalities_used', [])}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    
    command = sys.argv[1]
    
    if command == "process" and len(sys.argv) >= 3:
        file_path = sys.argv[2]
        asyncio.run(process_creative(file_path))
    
    elif command == "process-yolo" and len(sys.argv) >= 3:
        file_path = sys.argv[2]
        asyncio.run(process_creative_yolo(file_path))
    
    elif command == "yolo-detect" and len(sys.argv) >= 3:
        file_path = sys.argv[2]
        asyncio.run(yolo_detect_only(file_path))
        
    elif command == "compare" and len(sys.argv) >= 3:
        question = " ".join(sys.argv[2:])
        asyncio.run(compare_pipelines(question))
        
    elif command == "query" and len(sys.argv) >= 4:
        pipeline_type = sys.argv[2]
        question = " ".join(sys.argv[3:])
        asyncio.run(query_pipeline(pipeline_type, question))
        
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

