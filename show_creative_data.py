#!/usr/bin/env python3
"""Показати дані з креативів."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from src.db.neo4j import get_neo4j_client

def main():
    client = get_neo4j_client()
    
    creative_id = "1016315194050518"
    
    print("\n" + "="*70)
    print(f"📹 КРЕАТИВ: {creative_id}")
    print("="*70 + "\n")
    
    # Scene nodes
    query = """
    MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
    RETURN s.type as type, s.content as content, properties(s) as props
    LIMIT 15
    """
    scenes = client.run_query(query, {"creative_id": creative_id})
    
    print("🎬 Візуальні елементи:\n")
    for i, s in enumerate(scenes, 1):
        s_type = s.get('type', 'unknown')
        content = s.get('content') or ''
        props = s.get('props', {})
        
        print(f"{i}. [{s_type}]")
        if content:
            print(f"   {content[:250]}")
        
        # Додаткові поля
        if 'sentiment' in props:
            print(f"   Sentiment: {props['sentiment']}")
        if 'persuasion_technique' in props:
            print(f"   Persuasion: {props['persuasion_technique']}")
        print()
    
    # Text nodes  
    query2 = """
    MATCH (c:Creative {id: $creative_id})-[:HAS_TEXT_ELEMENT]->(t:TextNode)
    RETURN t.type as type, t.content as content, properties(t) as props
    LIMIT 15
    """
    texts = client.run_query(query2, {"creative_id": creative_id})
    
    print("\n📝 Текстові елементи:\n")
    for i, t in enumerate(texts, 1):
        t_type = t.get('type', 'unknown')
        content = t.get('content') or ''
        props = t.get('props', {})
        
        print(f"{i}. [{t_type}]")
        if content:
            print(f"   {content[:250]}")
        
        # Додаткові поля
        if 'sentiment' in props:
            print(f"   Sentiment: {props['sentiment']}")
        if 'persuasion_technique' in props:
            print(f"   Persuasion: {props['persuasion_technique']}")
        print()
    
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
