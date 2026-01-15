#!/usr/bin/env python3
"""Знайти всі бренди та додатки в креативах."""

import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from src.db.neo4j import get_neo4j_client

def main():
    client = get_neo4j_client()
    
    print("\n" + "="*70)
    print("📱 БРЕНДИ ТА ДОДАТКИ В КРЕАТИВАХ")
    print("="*70 + "\n")
    
    # Знайти всі brand mentions в TextNode
    query = """
    MATCH (c:Creative)-[:HAS_TEXT_ELEMENT]->(t:TextNode)
    WHERE t.type = 'brand_mention' OR t.content CONTAINS 'ChatGPT' 
       OR t.content CONTAINS 'Canva' OR t.content CONTAINS 'AI'
       OR t.content CONTAINS 'app' OR t.content CONTAINS 'App'
    RETURN c.id as creative_id, t.type as type, t.content as content
    ORDER BY c.id
    """
    
    results = client.run_query(query)
    
    if not results:
        print("❌ Не знайдено brand mentions")
        print("\nПошук в усіх TextNodes...")
        
        # Альтернативний запит - всі текстові ноди
        query2 = """
        MATCH (c:Creative)-[:HAS_TEXT_ELEMENT]->(t:TextNode)
        RETURN c.id as creative_id, t.type as type, t.content as content
        LIMIT 100
        """
        results = client.run_query(query2)
    
    # Збираємо бренди
    brands = []
    creative_brands = {}
    
    print("🔍 Знайдені згадки брендів:\n")
    
    for r in results:
        creative_id = r['creative_id']
        content = r.get('content', '')
        node_type = r.get('type', '')
        
        if content:
            # Показуємо якщо це brand_mention
            if node_type == 'brand_mention':
                print(f"📹 {creative_id}")
                print(f"   {content}\n")
                brands.append(content)
                
                if creative_id not in creative_brands:
                    creative_brands[creative_id] = []
                creative_brands[creative_id].append(content)
    
    print("\n" + "="*70)
    print("📊 СТАТИСТИКА")
    print("="*70 + "\n")
    
    if brands:
        # Підрахунок
        brand_counts = Counter(brands)
        
        print(f"Всього унікальних згадок: {len(brand_counts)}")
        print(f"Креативів з брендами: {len(creative_brands)}")
        print(f"\nТоп бренди:\n")
        
        for brand, count in brand_counts.most_common(15):
            print(f"  {count}x - {brand}")
    else:
        print("⚠️  Brand mentions не знайдено")
        print("\nПоказую типи всіх TextNodes:\n")
        
        # Показати типи нод
        type_query = """
        MATCH (t:TextNode)
        RETURN t.type as type, count(*) as count
        ORDER BY count DESC
        """
        types = client.run_query(type_query)
        
        for t in types:
            print(f"  {t['type']}: {t['count']}")
        
        print("\n\nПриклади контенту:\n")
        
        # Показати приклади
        example_query = """
        MATCH (c:Creative)-[:HAS_TEXT_ELEMENT]->(t:TextNode)
        RETURN c.id as creative_id, t.type as type, t.content as content
        LIMIT 20
        """
        examples = client.run_query(example_query)
        
        for ex in examples[:10]:
            print(f"[{ex['type']}] {ex['content'][:100]}")
    
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
