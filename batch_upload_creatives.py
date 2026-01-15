#!/usr/bin/env python3
"""
Масове завантаження креативів з локальної папки в MMGraphRAG.

Usage:
    python batch_upload_creatives.py --input-dir /path/to/your/creatives --max 50
    
    # Обробити всі креативи
    python batch_upload_creatives.py --input-dir ./my_creatives --all
"""

import asyncio
import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from uuid import uuid4

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

import structlog
from src.services.mm_graph_rag import get_mm_graph_rag_service
from src.services.vision_analyzer import get_vision_analyzer
from src.models.asset import ExtractedAssets

logger = structlog.get_logger()

# Підтримувані формати
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}


def scan_creatives_directory(directory: Path) -> List[Dict[str, Any]]:
    """Сканує директорію і знаходить всі креативи."""
    creatives = []
    
    if not directory.exists():
        logger.error(f"Directory not found: {directory}")
        return []
    
    # Шукаємо відео
    for ext in VIDEO_EXTENSIONS:
        for file_path in directory.rglob(f"*{ext}"):
            if file_path.is_file():
                creatives.append({
                    'path': file_path,
                    'type': 'video',
                    'name': file_path.stem,
                    'size': file_path.stat().st_size,
                })
    
    # Шукаємо зображення
    for ext in IMAGE_EXTENSIONS:
        for file_path in directory.rglob(f"*{ext}"):
            if file_path.is_file():
                creatives.append({
                    'path': file_path,
                    'type': 'image',
                    'name': file_path.stem,
                    'size': file_path.stat().st_size,
                })
    
    # Сортуємо за назвою
    creatives.sort(key=lambda x: x['name'])
    
    return creatives


def get_mime_type(creative_type: str, file_path: Path) -> str:
    """Визначає MIME тип файлу."""
    if creative_type == 'video':
        ext = file_path.suffix.lower()
        mime_map = {
            '.mp4': 'video/mp4',
            '.mov': 'video/quicktime',
            '.avi': 'video/x-msvideo',
            '.mkv': 'video/x-matroska',
            '.webm': 'video/webm',
        }
        return mime_map.get(ext, 'video/mp4')
    else:
        ext = file_path.suffix.lower()
        mime_map = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp',
        }
        return mime_map.get(ext, 'image/jpeg')


async def process_creative(
    creative: Dict[str, Any],
    mm_rag_service,
    vision_analyzer,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Обробляє один креатив через MMGraphRAG."""
    
    file_path = creative['path']
    creative_type = creative['type']
    creative_name = creative['name']
    
    logger.info(f"Processing: {creative_name} ({creative_type})")
    
    # Читаємо файл
    with open(file_path, "rb") as f:
        visual_data = f.read()
    
    mime_type = get_mime_type(creative_type, file_path)
    
    # Аналізуємо візуальний контент
    try:
        if creative_type == 'video':
            extracted_assets = await vision_analyzer.analyze_video(visual_data, mime_type)
        else:
            extracted_assets = await vision_analyzer.analyze_image(visual_data, mime_type)
    except Exception as e:
        logger.warning(f"Vision analysis failed for {creative_name}: {e}")
        extracted_assets = ExtractedAssets(
            overall_summary=f"Creative: {creative_name}",
            target_audience=None,
            marketing_angle=None,
        )
    
    # Генеруємо ID для креативу
    creative_id = metadata.get('creative_id', creative_name) if metadata else creative_name
    
    # Будуємо knowledge graph
    logger.info(f"Building knowledge graph for: {creative_name}")
    
    kg_metadata = {
        "file_name": file_path.name,
        "file_size": creative['size'],
        "media_type": creative_type,
        "source": "local_upload",
    }
    
    # Додаємо додаткові метадані якщо є
    if metadata:
        kg_metadata.update(metadata)
    
    kg_result = await mm_rag_service.build_knowledge_graph(
        creative_id=creative_id,
        visual_data=visual_data,
        mime_type=mime_type,
        metadata=kg_metadata,
        extracted_assets=extracted_assets,
    )
    
    return {
        "creative_id": creative_id,
        "name": creative_name,
        "type": creative_type,
        "file_path": str(file_path),
        "scene_nodes": kg_result.get("scene_nodes", 0),
        "text_nodes": kg_result.get("text_nodes", 0),
        "success": True,
        "extracted": {
            "hooks": len(extracted_assets.hooks) if extracted_assets.hooks else 0,
            "speakers": len(extracted_assets.speakers) if extracted_assets.speakers else 0,
            "objects": len(extracted_assets.objects) if extracted_assets.objects else 0,
            "ctas": len(extracted_assets.ctas) if extracted_assets.ctas else 0,
        }
    }


async def main():
    parser = argparse.ArgumentParser(
        description="Масове завантаження креативів в MMGraphRAG"
    )
    
    parser.add_argument(
        '--input-dir',
        type=Path,
        required=True,
        help='Папка з креативами (відео/зображення)',
    )
    
    parser.add_argument(
        '--max',
        type=int,
        default=None,
        help='Максимальна кількість креативів для обробки',
    )
    
    parser.add_argument(
        '--all',
        action='store_true',
        help='Обробити всі знайдені креативи',
    )
    
    parser.add_argument(
        '--competitor-name',
        type=str,
        default='Local Creatives',
        help='Назва конкурента/джерела',
    )
    
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Пропустити вже оброблені креативи',
    )
    
    parser.add_argument(
        '--output',
        type=Path,
        default=Path('./processing_results.json'),
        help='Файл для збереження результатів',
    )
    
    args = parser.parse_args()
    
    # Сканування директорії
    print("\n" + "=" * 70)
    print("🎬  МАСОВЕ ЗАВАНТАЖЕННЯ КРЕАТИВІВ В MMGRAPHRAG")
    print("=" * 70)
    print(f"Папка: {args.input_dir}")
    print(f"Конкурент: {args.competitor_name}")
    print("=" * 70 + "\n")
    
    print("📂 Сканування директорії...")
    creatives = scan_creatives_directory(args.input_dir)
    
    if not creatives:
        print("❌ Креативи не знайдено!")
        print(f"   Підтримувані формати:")
        print(f"   Відео: {', '.join(VIDEO_EXTENSIONS)}")
        print(f"   Зображення: {', '.join(IMAGE_EXTENSIONS)}")
        return
    
    videos = [c for c in creatives if c['type'] == 'video']
    images = [c for c in creatives if c['type'] == 'image']
    
    print(f"✅ Знайдено креативів: {len(creatives)}")
    print(f"   📹 Відео: {len(videos)}")
    print(f"   🖼️  Зображення: {len(images)}")
    
    # Визначаємо скільки обробляти
    if args.all:
        to_process = creatives
    elif args.max:
        to_process = creatives[:args.max]
    else:
        # За замовчуванням - перші 10
        to_process = creatives[:10]
        print(f"\n⚠️  Буде оброблено лише {len(to_process)} креативів.")
        print(f"   Використайте --all для обробки всіх або --max N для обробки N креативів")
    
    print(f"\n🚀 Початок обробки: {len(to_process)} креативів\n")
    
    # Ініціалізація сервісів
    print("🔧 Ініціалізація сервісів...")
    mm_rag_service = get_mm_graph_rag_service()
    vision_analyzer = get_vision_analyzer()
    print("✅ Сервіси готові\n")
    
    # Обробка
    results = []
    failed = 0
    skipped = 0
    start_time = time.time()
    
    for i, creative in enumerate(to_process, 1):
        print(f"[{i}/{len(to_process)}] {creative['name']} ({creative['type']})...")
        
        try:
            result = await process_creative(
                creative=creative,
                mm_rag_service=mm_rag_service,
                vision_analyzer=vision_analyzer,
                metadata={
                    'competitor_name': args.competitor_name,
                    'creative_id': creative['name'],
                }
            )
            results.append(result)
            
            # Показуємо що знайдено
            ext = result['extracted']
            print(f"   ✅ Успішно!")
            print(f"      Hooks: {ext['hooks']}, Speakers: {ext['speakers']}, "
                  f"Objects: {ext['objects']}, CTAs: {ext['ctas']}")
            print(f"      Nodes: {result['scene_nodes']} scenes, {result['text_nodes']} text\n")
            
            # Інкрементальне оновлення
            try:
                await mm_rag_service.incremental_update(result['creative_id'])
            except Exception as e:
                logger.warning(f"Incremental update failed: {e}")
                
        except Exception as e:
            failed += 1
            logger.error(f"Failed to process {creative['name']}: {e}")
            print(f"   ❌ Помилка: {str(e)[:100]}\n")
        
        # Затримка між запитами щоб не перевантажити API
        if i < len(to_process):
            await asyncio.sleep(1)
    
    elapsed = time.time() - start_time
    
    # Збереження результатів
    if results:
        output_data = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'input_dir': str(args.input_dir),
            'competitor_name': args.competitor_name,
            'total_found': len(creatives),
            'processed': len(results),
            'failed': failed,
            'skipped': skipped,
            'elapsed_seconds': elapsed,
            'results': results,
        }
        
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    # Підсумок
    print("\n" + "=" * 70)
    print("📊  РЕЗУЛЬТАТИ ОБРОБКИ")
    print("=" * 70)
    print(f"Знайдено креативів: {len(creatives)}")
    print(f"✅ Оброблено успішно: {len(results)}")
    print(f"❌ Помилок: {failed}")
    if skipped:
        print(f"⏭️  Пропущено: {skipped}")
    print(f"⏱️  Час: {elapsed:.1f}s ({elapsed/max(len(results), 1):.1f}s на креатив)")
    
    if results:
        # Агрегована статистика
        total_hooks = sum(r['extracted']['hooks'] for r in results)
        total_ctas = sum(r['extracted']['ctas'] for r in results)
        total_speakers = sum(r['extracted']['speakers'] for r in results)
        total_objects = sum(r['extracted']['objects'] for r in results)
        
        print(f"\n📈 Знайдено елементів:")
        print(f"   🎣 Hooks: {total_hooks}")
        print(f"   🎯 CTAs: {total_ctas}")
        print(f"   👤 Speakers: {total_speakers}")
        print(f"   📦 Objects: {total_objects}")
        
        print(f"\n💾 Результати збережено: {args.output}")
    
    print("=" * 70)
    print("\n🎉 Готово! Тепер можете робити запити:")
    print("   python quick_search.py 'Які hooks найефективніші?'")
    print("   python test_pipeline.py query mm_graph_rag 'What CTAs are used?'\n")


if __name__ == "__main__":
    asyncio.run(main())
