#!/usr/bin/env python3
"""Перегляд збережених креативів та їх вмісту."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from src.db.neo4j import get_neo4j_client

def main():
    client = get_neo4j_client()
    
    if not client.verify_connectivity():
        print("❌ Не вдалося з'єднатися з Neo4j")
        return
    
    print("\n" + "="*70)
    print("📹 КРЕАТИВИ В БАЗІ")
    print("="*70 + "\n")
    
    # Список всіх креативів
    creatives_query = """
    MATCH (c:Creative)
    RETURN c.id as id, c.file_name as file_name
    ORDER BY c.created_at DESC
    """
    creatives = client.run_query(creatives_query)
    
    if not creatives:
        print("❌ Немає креативів в базі")
        return
    
    print(f"Знайдено креативів: {len(creatives)}\n")
    
    for i, creative in enumerate(creatives, 1):
        creative_id = creative['id']
        file_name = creative.get('file_name', 'N/A')
        
        print(f"\n{'='*70}")
        print(f"📹 КРЕАТИВ #{i}: {creative_id}")
        print(f"   Файл: {file_name}")
        print(f"{'='*70}\n")
        
        # Візуальні ноди (SceneNode)
        scene_query = """
        MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE]->(s:SceneNode)
        RETURN s.id as id, 
               s.type as type,
               s.label as label,
               s.content as content,
               s.properties as props
        LIMIT 10
        """
        scenes = client.run_query(scene_query, {"creative_id": creative_id})
        
        if scenes:
            print(f"🎬 Візуальні сцени ({len(scenes)}):")
            for scene in scenes[:5]:
                print(f"\n  • {scene.get('label', 'Scene')}")
                print(f"    Тип: {scene.get('type', 'N/A')}")
                content = scene.get('content', '')
                if content:
                    print(f"    {content[:150]}...")
        
        # Текстові ноди (TextNode)
        text_query = """
        MATCH (c:Creative {id: $creative_id})-[:HAS_TEXT]->(t:TextNode)
        RETURN t.id as id,
               t.type as type, 
               t.label as label,
               t.content as content
        LIMIT 10
        """
        texts = client.run_query(text_query, {"creative_id": creative_id})
        
        if texts:
            print(f"\n\n📝 Текстові елементи ({len(texts)}):")
            for text in texts[:5]:
                print(f"\n  • {text.get('label', 'Text')}")
                print(f"    Тип: {text.get('type', 'N/A')}")
                content = text.get('content', '')
                if content:
                    print(f"    {content[:150]}...")
        
        # Знайти що в properties
        props_query = """
        MATCH (c:Creative {id: $creative_id})-[]->(n)
        WHERE n:SceneNode OR n:TextNode
        WITH n
        LIMIT 5
        RETURN properties(n) as all_props
        """
        props_results = client.run_query(props_query, {"creative_id": creative_id})
        
        if props_results:
            print(f"\n\n🔍 Приклади властивостей нод:")
            for prop in props_results[:2]:
                all_props = prop.get('all_props', {})
                print(f"\n  Доступні поля: {list(all_props.keys())}")
    
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
