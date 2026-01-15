#!/usr/bin/env python3
"""Підрахунок оброблених креативів."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from src.db.neo4j import get_neo4j_client

def main():
    client = get_neo4j_client()
    
    # Загальна кількість
    query = """
    MATCH (c:Creative)
    RETURN count(c) as total
    """
    result = client.run_query(query)
    total = result[0]['total'] if result else 0
    
    print('\n📊 СТАТИСТИКА ОБРОБКИ\n')
    print('='*60)
    print(f'Всього креативів в базі: {total}')
    
    # Список з деталями
    query2 = """
    MATCH (c:Creative)
    OPTIONAL MATCH (c)-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
    OPTIONAL MATCH (c)-[:HAS_TEXT_ELEMENT]->(t:TextNode)
    WITH c, count(DISTINCT s) as scenes, count(DISTINCT t) as texts
    RETURN c.id as id, scenes, texts
    ORDER BY c.id
    """
    creatives = client.run_query(query2)
    
    print('\n📹 Деталі по кожному креативу:')
    print('='*60 + '\n')
    
    completed = 0
    for i, cr in enumerate(creatives, 1):
        creative_id = cr['id']
        scenes = cr['scenes']
        texts = cr['texts']
        
        has_data = scenes > 0 or texts > 0
        status = '✅' if has_data else '⚠️ '
        
        if has_data:
            completed += 1
        
        print(f'{i}. {status} {creative_id}')
        print(f'   Візуальні ноди: {scenes}')
        print(f'   Текстові ноди: {texts}')
        print()
    
    print('='*60)
    print(f'✅ Повністю оброблено: {completed}/{total}')
    print(f'⚠️  Без даних: {total - completed}/{total}')
    print('='*60 + '\n')

if __name__ == "__main__":
    main()
