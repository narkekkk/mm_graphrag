#!/usr/bin/env python3
"""Простий запит до Neo4j для перегляду даних."""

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
    print("📊 ДАНІ В БАЗІ NEO4J")
    print("="*70 + "\n")
    
    # Статистика по нодам
    stats_query = """
    MATCH (n)
    RETURN labels(n)[0] as type, count(*) as count
    ORDER BY count DESC
    """
    results = client.run_query(stats_query)
    
    print("📈 Типи нод:")
    for record in results:
        print(f"  - {record['type']}: {record['count']}")
    
    # Знайти всі об'єкти/продукти
    objects_query = """
    MATCH (o:Object)
    RETURN o.description as description, 
           o.object_type as type,
           o.category as category,
           o.brand as brand
    LIMIT 20
    """
    print("\n📦 Об'єкти/Продукти:")
    results = client.run_query(objects_query)
    
    if results:
        for i, record in enumerate(results, 1):
            desc = record.get('description', 'N/A')
            obj_type = record.get('type', 'N/A')
            category = record.get('category', 'N/A')
            brand = record.get('brand', 'N/A')
            print(f"\n  {i}. {desc}")
            print(f"     Тип: {obj_type}, Категорія: {category}")
            if brand:
                print(f"     Бренд: {brand}")
    else:
        print("  Немає даних")
    
    # Hooks
    hooks_query = """
    MATCH (h:Hook)
    RETURN h.description as description, h.hook_type as type
    LIMIT 10
    """
    print("\n\n🎣 Hooks:")
    results = client.run_query(hooks_query)
    
    if results:
        for i, record in enumerate(results, 1):
            desc = record.get('description', 'N/A')
            hook_type = record.get('type', 'N/A')
            print(f"\n  {i}. {desc}")
            print(f"     Тип: {hook_type}")
    else:
        print("  Немає даних")
    
    # Speakers
    speakers_query = """
    MATCH (s:Speaker)
    RETURN s.description as description, 
           s.gender as gender,
           s.age_range as age_range,
           s.role as role
    LIMIT 10
    """
    print("\n\n👤 Speakers:")
    results = client.run_query(speakers_query)
    
    if results:
        for i, record in enumerate(results, 1):
            desc = record.get('description', 'N/A')
            gender = record.get('gender', 'N/A')
            age = record.get('age_range', 'N/A')
            role = record.get('role', 'N/A')
            print(f"\n  {i}. {desc}")
            print(f"     {gender}, {age}, {role}")
    else:
        print("  Немає даних")
    
    # CTAs
    ctas_query = """
    MATCH (c:CTA)
    RETURN c.description as description, c.cta_type as type
    LIMIT 10
    """
    print("\n\n🎯 CTAs:")
    results = client.run_query(ctas_query)
    
    if results:
        for i, record in enumerate(results, 1):
            desc = record.get('description', 'N/A')
            cta_type = record.get('type', 'N/A')
            print(f"\n  {i}. {desc}")
            print(f"     Тип: {cta_type}")
    else:
        print("  Немає даних")
    
    print("\n" + "="*70 + "\n")

if __name__ == "__main__":
    main()
