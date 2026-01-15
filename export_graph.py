#!/usr/bin/env python3
"""Експорт графа для візуалізації."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(override=True)

from src.db.neo4j import get_neo4j_client

def main():
    client = get_neo4j_client()
    
    print("\n🎨 Експортую граф для візуалізації...\n")
    
    # Витягнути всі ноди та зв'язки для першого креативу
    creative_id = "1016315194050518"
    
    # Ноди
    nodes_query = """
    MATCH (c:Creative {id: $creative_id})
    OPTIONAL MATCH (c)-[r1:HAS_SCENE_ELEMENT]->(s:SceneNode)
    OPTIONAL MATCH (c)-[r2:HAS_TEXT_ELEMENT]->(t:TextNode)
    OPTIONAL MATCH (s)-[r3]-(s2:SceneNode)
    OPTIONAL MATCH (t)-[r4]-(t2:TextNode)
    WITH COLLECT(DISTINCT c) + COLLECT(DISTINCT s) + COLLECT(DISTINCT t) as nodes
    UNWIND nodes as n
    RETURN DISTINCT 
        id(n) as id,
        labels(n)[0] as label,
        properties(n) as props
    """
    
    nodes_result = client.run_query(nodes_query, {"creative_id": creative_id})
    
    # Зв'язки
    edges_query = """
    MATCH (c:Creative {id: $creative_id})-[r]->(n)
    WHERE n:SceneNode OR n:TextNode
    RETURN id(startNode(r)) as source,
           id(endNode(r)) as target,
           type(r) as type
    UNION
    MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s1:SceneNode)-[r]->(s2:SceneNode)
    RETURN id(s1) as source,
           id(s2) as target,
           type(r) as type
    UNION
    MATCH (c:Creative {id: $creative_id})-[:HAS_TEXT_ELEMENT]->(t1:TextNode)-[r]->(t2:TextNode)
    RETURN id(t1) as source,
           id(t2) as target,
           type(r) as type
    """
    
    edges_result = client.run_query(edges_query, {"creative_id": creative_id})
    
    # Форматувати для візуалізації
    nodes = []
    for n in nodes_result:
        node_id = n['id']
        label = n['label']
        props = n['props']
        
        # Короткий опис
        title = props.get('content', props.get('id', str(node_id)))[:100]
        node_type = props.get('type', label)
        
        nodes.append({
            'id': node_id,
            'label': label,
            'type': node_type,
            'title': title,
            'properties': props
        })
    
    edges = []
    for e in edges_result:
        edges.append({
            'source': e['source'],
            'target': e['target'],
            'type': e['type']
        })
    
    # Зберегти як JSON
    graph_data = {
        'creative_id': creative_id,
        'nodes': nodes,
        'edges': edges,
        'stats': {
            'total_nodes': len(nodes),
            'total_edges': len(edges),
            'node_types': {}
        }
    }
    
    # Підрахувати типи
    for node in nodes:
        label = node['label']
        graph_data['stats']['node_types'][label] = graph_data['stats']['node_types'].get(label, 0) + 1
    
    output_file = Path(__file__).parent / f"graph_{creative_id}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Граф експортовано: {output_file}")
    print(f"\n📊 Статистика:")
    print(f"   Нод: {len(nodes)}")
    print(f"   Зв'язків: {len(edges)}")
    print(f"\n   Типи нод:")
    for node_type, count in graph_data['stats']['node_types'].items():
        print(f"   - {node_type}: {count}")
    
    # Створити HTML візуалізацію
    create_html_visualization(graph_data, creative_id)
    
    print(f"\n🌐 Відкрийте у браузері:")
    print(f"   file://{Path(__file__).parent}/graph_{creative_id}.html")
    print()

def create_html_visualization(graph_data, creative_id):
    """Створити HTML візуалізацію з vis.js."""
    
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Graph Visualization - {creative_id}</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
        }}
        #mynetwork {{
            width: 100%;
            height: 800px;
            border: 1px solid #ddd;
        }}
        h1 {{
            margin-top: 0;
        }}
        .info {{
            margin-bottom: 20px;
            padding: 10px;
            background: #f5f5f5;
            border-radius: 5px;
        }}
    </style>
</head>
<body>
    <h1>🎬 Creative Graph: {creative_id}</h1>
    <div class="info">
        <strong>Nodes:</strong> {graph_data['stats']['total_nodes']} | 
        <strong>Edges:</strong> {graph_data['stats']['total_edges']}
    </div>
    
    <div id="mynetwork"></div>
    
    <script type="text/javascript">
        const graphData = {json.dumps(graph_data, ensure_ascii=False)};
        
        // Кольори для різних типів нод
        const colors = {{
            'Creative': '#FF6B6B',
            'SceneNode': '#4ECDC4',
            'TextNode': '#95E1D3',
        }};
        
        const shapes = {{
            'Creative': 'diamond',
            'SceneNode': 'box',
            'TextNode': 'ellipse',
        }};
        
        // Підготувати ноди
        const nodes = graphData.nodes.map(n => ({{
            id: n.id,
            label: n.type || n.label,
            title: n.title,
            color: colors[n.label] || '#CCCCCC',
            shape: shapes[n.label] || 'dot',
            font: {{ size: 12 }}
        }}));
        
        // Підготувати зв'язки
        const edges = graphData.edges.map(e => ({{
            from: e.source,
            to: e.target,
            label: e.type,
            arrows: 'to',
            font: {{ size: 10, align: 'middle' }}
        }}));
        
        // Створити мережу
        const container = document.getElementById('mynetwork');
        const data = {{
            nodes: new vis.DataSet(nodes),
            edges: new vis.DataSet(edges)
        }};
        
        const options = {{
            physics: {{
                enabled: true,
                barnesHut: {{
                    gravitationalConstant: -2000,
                    centralGravity: 0.3,
                    springLength: 150
                }}
            }},
            interaction: {{
                hover: true,
                tooltipDelay: 100
            }},
            nodes: {{
                borderWidth: 2,
                size: 25,
                shadow: true
            }},
            edges: {{
                width: 2,
                smooth: {{
                    type: 'continuous'
                }}
            }}
        }};
        
        const network = new vis.Network(container, data, options);
        
        // Клік на ноді
        network.on('click', function(params) {{
            if (params.nodes.length > 0) {{
                const nodeId = params.nodes[0];
                const node = graphData.nodes.find(n => n.id === nodeId);
                if (node) {{
                    console.log('Node details:', node);
                    alert('Node: ' + node.label + '\\n\\n' + 
                          'Type: ' + node.type + '\\n\\n' +
                          'Content: ' + (node.properties.content || 'N/A').substring(0, 200));
                }}
            }}
        }});
    </script>
</body>
</html>"""
    
    output_file = Path(__file__).parent / f"graph_{creative_id}.html"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)

if __name__ == "__main__":
    main()
