#!/usr/bin/env python3
"""
Експорт графа для візуалізації.

Показує всі креативи як кластери з SceneNode нодами.
Включає SIMILAR_TO зв'язки між нодами різних креативів.
TextNode ноди виключені з візуалізації.
"""

import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))


class DateTimeEncoder(json.JSONEncoder):
    """JSON encoder that handles Neo4j DateTime objects."""
    def default(self, obj):
        if hasattr(obj, 'isoformat'):
            return obj.isoformat()
        if hasattr(obj, 'iso_format'):
            return obj.iso_format()
        return super().default(obj)

from dotenv import load_dotenv
load_dotenv(override=True)

from src.db.neo4j import get_neo4j_client


def main(creative_id: Optional[str] = None, limit_creatives: int = 50):
    """
    Export graph for visualization.
    
    Args:
        creative_id: If provided, export only this creative. Otherwise export all.
        limit_creatives: Max number of creatives to export (default 50)
    """
    client = get_neo4j_client()
    
    print("\n🎨 Експортую граф для візуалізації...\n")
    
    if creative_id:
        # Export single creative
        nodes, edges, stats = export_single_creative(client, creative_id)
        output_name = f"graph_{creative_id}"
    else:
        # Export all creatives with cross-creative links
        nodes, edges, stats = export_all_creatives(client, limit_creatives)
        output_name = "graph_all_creatives"
    
    # Build graph data
    graph_data = {
        'creative_id': creative_id or 'all',
        'nodes': nodes,
        'edges': edges,
        'stats': stats
    }
    
    # Save as JSON
    output_file = Path(__file__).parent / f"{output_name}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False, cls=DateTimeEncoder)
    
    print(f"✅ Граф експортовано: {output_file}")
    print(f"\n📊 Статистика:")
    print(f"   Креативів: {stats.get('creatives', 0)}")
    print(f"   SceneNode: {stats.get('scene_nodes', 0)}")
    print(f"   Зв'язків: {stats.get('total_edges', 0)}")
    print(f"   SIMILAR_TO зв'язків: {stats.get('similar_to_edges', 0)}")
    
    # Create HTML visualization
    create_html_visualization(graph_data, output_name)
    
    print(f"\n🌐 Відкрийте у браузері:")
    print(f"   file://{Path(__file__).parent}/{output_name}.html")
    print()


def export_single_creative(client, creative_id: str):
    """Export a single creative with its SceneNodes."""
    
    # Get creative and scene nodes only (no TextNodes)
    nodes_query = """
    MATCH (c:Creative {id: $creative_id})
    OPTIONAL MATCH (c)-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
    WITH COLLECT(DISTINCT c) + COLLECT(DISTINCT s) as nodes
    UNWIND nodes as n
    RETURN DISTINCT 
        id(n) as id,
        labels(n)[0] as label,
        properties(n) as props
    """
    
    nodes_result = client.run_query(nodes_query, {"creative_id": creative_id})
    
    # Get edges (only SceneNode related, no TextNode)
    edges_query = """
    MATCH (c:Creative {id: $creative_id})-[r:HAS_SCENE_ELEMENT]->(s:SceneNode)
    RETURN id(c) as source, id(s) as target, type(r) as type, null as score
    UNION
    MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s1:SceneNode)-[r]->(s2:SceneNode)
    WHERE type(r) <> 'SIMILAR_TO'
    RETURN id(s1) as source, id(s2) as target, type(r) as type, null as score
    UNION
    MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s1:SceneNode)-[r:SIMILAR_TO]->(s2:SceneNode)
    RETURN id(s1) as source, id(s2) as target, type(r) as type, r.similarity_score as score
    """
    
    edges_result = client.run_query(edges_query, {"creative_id": creative_id})
    
    nodes = format_nodes(nodes_result)
    edges = format_edges(edges_result)
    
    stats = {
        'creatives': 1,
        'scene_nodes': sum(1 for n in nodes if n['label'] == 'SceneNode'),
        'total_edges': len(edges),
        'similar_to_edges': sum(1 for e in edges if e['type'] == 'SIMILAR_TO'),
        'node_types': count_node_types(nodes)
    }
    
    return nodes, edges, stats


def export_all_creatives(client, limit: int = 50):
    """Export all creatives with cross-creative SIMILAR_TO links."""
    
    # Get all creatives and their scene nodes
    nodes_query = """
    MATCH (c:Creative)
    WITH c ORDER BY c.created_at DESC LIMIT $limit
    OPTIONAL MATCH (c)-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
    WITH COLLECT(DISTINCT c) + COLLECT(DISTINCT s) as nodes
    UNWIND nodes as n
    RETURN DISTINCT 
        id(n) as id,
        labels(n)[0] as label,
        properties(n) as props
    """
    
    nodes_result = client.run_query(nodes_query, {"limit": limit})
    
    # Get all edges including cross-creative SIMILAR_TO
    edges_query = """
    MATCH (c:Creative)
    WITH c ORDER BY c.created_at DESC LIMIT $limit
    MATCH (c)-[r:HAS_SCENE_ELEMENT]->(s:SceneNode)
    RETURN id(c) as source, id(s) as target, type(r) as type, null as score
    UNION
    MATCH (c:Creative)
    WITH c ORDER BY c.created_at DESC LIMIT $limit
    MATCH (c)-[:HAS_SCENE_ELEMENT]->(s1:SceneNode)-[r]->(s2:SceneNode)
    WHERE type(r) <> 'SIMILAR_TO'
    RETURN id(s1) as source, id(s2) as target, type(r) as type, null as score
    UNION
    MATCH (s1:SceneNode)-[r:SIMILAR_TO]->(s2:SceneNode)
    RETURN id(s1) as source, id(s2) as target, type(r) as type, r.similarity_score as score
    """
    
    edges_result = client.run_query(edges_query, {"limit": limit})
    
    nodes = format_nodes(nodes_result)
    edges = format_edges(edges_result)
    
    stats = {
        'creatives': sum(1 for n in nodes if n['label'] == 'Creative'),
        'scene_nodes': sum(1 for n in nodes if n['label'] == 'SceneNode'),
        'total_edges': len(edges),
        'similar_to_edges': sum(1 for e in edges if e['type'] == 'SIMILAR_TO'),
        'node_types': count_node_types(nodes)
    }
    
    return nodes, edges, stats


def format_nodes(nodes_result):
    """Format nodes for visualization."""
    nodes = []
    for n in nodes_result:
        node_id = n['id']
        label = n['label']
        props = n['props'] or {}
        
        # Build title/description
        if label == 'Creative':
            title = props.get('file_name', props.get('id', str(node_id)))[:100]
            node_type = 'Creative'
            creative_id = props.get('id', '')
        else:
            title = props.get('label', props.get('content', str(node_id)))[:100]
            node_type = props.get('type', label)
            creative_id = props.get('creative_id', '')
        
        nodes.append({
            'id': node_id,
            'label': label,
            'type': node_type,
            'title': title,
            'creative_id': creative_id,
            'properties': props
        })
    
    return nodes


def format_edges(edges_result):
    """Format edges for visualization."""
    edges = []
    for e in edges_result:
        edge = {
            'source': e['source'],
            'target': e['target'],
            'type': e['type']
        }
        if e.get('score') is not None:
            edge['score'] = round(e['score'], 3)
        edges.append(edge)
    return edges


def count_node_types(nodes):
    """Count nodes by type."""
    counts = {}
    for node in nodes:
        label = node['label']
        counts[label] = counts.get(label, 0) + 1
    return counts

def create_html_visualization(graph_data, output_name: str):
    """Створити HTML візуалізацію з vis.js."""
    
    stats = graph_data['stats']
    
    # Pre-serialize graph data with custom encoder
    graph_data_json = json.dumps(graph_data, ensure_ascii=False, cls=DateTimeEncoder)
    
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Graph Visualization - {output_name}</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style>
        * {{
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background: #1a1a2e;
            color: #eee;
        }}
        h1 {{
            margin-top: 0;
            color: #fff;
        }}
        .container {{
            max-width: 1600px;
            margin: 0 auto;
        }}
        .stats-bar {{
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }}
        .stat-box {{
            background: #16213e;
            padding: 15px 25px;
            border-radius: 10px;
            border: 1px solid #0f3460;
        }}
        .stat-box .value {{
            font-size: 24px;
            font-weight: bold;
            color: #4ECDC4;
        }}
        .stat-box .label {{
            font-size: 12px;
            color: #888;
            text-transform: uppercase;
        }}
        .legend {{
            display: flex;
            gap: 20px;
            margin-bottom: 20px;
            flex-wrap: wrap;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 4px;
        }}
        #mynetwork {{
            width: 100%;
            height: 800px;
            border: 1px solid #0f3460;
            border-radius: 10px;
            background: #16213e;
        }}
        .node-info {{
            position: fixed;
            bottom: 20px;
            right: 20px;
            background: #16213e;
            padding: 15px;
            border-radius: 10px;
            border: 1px solid #0f3460;
            max-width: 400px;
            display: none;
        }}
        .node-info.visible {{
            display: block;
        }}
        .node-info h3 {{
            margin: 0 0 10px 0;
            color: #4ECDC4;
        }}
        .similar-link {{
            color: #e94560;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎬 Creative Knowledge Graph</h1>
        
        <div class="stats-bar">
            <div class="stat-box">
                <div class="value">{stats.get('creatives', 0)}</div>
                <div class="label">Креативів</div>
            </div>
            <div class="stat-box">
                <div class="value">{stats.get('scene_nodes', 0)}</div>
                <div class="label">SceneNode</div>
            </div>
            <div class="stat-box">
                <div class="value">{stats.get('total_edges', 0)}</div>
                <div class="label">Зв'язків</div>
            </div>
            <div class="stat-box">
                <div class="value">{stats.get('similar_to_edges', 0)}</div>
                <div class="label">SIMILAR_TO</div>
            </div>
        </div>
        
        <div class="legend">
            <div class="legend-item">
                <div class="legend-color" style="background: #FF6B6B;"></div>
                <span>Creative (кластер)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: #4ECDC4;"></div>
                <span>SceneNode (візуальний елемент)</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background: #e94560;"></div>
                <span class="similar-link">SIMILAR_TO (крос-креатив)</span>
            </div>
        </div>
        
        <div id="mynetwork"></div>
        
        <div id="nodeInfo" class="node-info">
            <h3 id="nodeTitle">Node Info</h3>
            <div id="nodeContent"></div>
        </div>
    </div>
    
    <script type="text/javascript">
        const graphData = {graph_data_json};
        
        // Кольори для різних типів нод
        const colors = {{
            'Creative': '#FF6B6B',
            'SceneNode': '#4ECDC4',
        }};
        
        const shapes = {{
            'Creative': 'diamond',
            'SceneNode': 'dot',
        }};
        
        // Групувати SceneNode по креативу для кольорів
        const creativeColors = {{}};
        const colorPalette = ['#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE'];
        let colorIdx = 0;
        
        graphData.nodes.forEach(n => {{
            if (n.label === 'Creative') {{
                creativeColors[n.properties.id] = colorPalette[colorIdx % colorPalette.length];
                colorIdx++;
            }}
        }});
        
        // Підготувати ноди
        const nodes = graphData.nodes.map(n => {{
            let color = colors[n.label] || '#CCCCCC';
            let size = 25;
            
            if (n.label === 'Creative') {{
                color = '#FF6B6B';
                size = 40;
            }} else if (n.label === 'SceneNode') {{
                // Колір залежить від креативу
                color = creativeColors[n.creative_id] || '#4ECDC4';
                size = 20;
            }}
            
            return {{
                id: n.id,
                label: n.type || n.label,
                title: n.title,
                color: {{
                    background: color,
                    border: color,
                    highlight: {{ background: '#fff', border: color }}
                }},
                shape: shapes[n.label] || 'dot',
                size: size,
                font: {{ size: 11, color: '#fff' }}
            }};
        }});
        
        // Підготувати зв'язки
        const edges = graphData.edges.map(e => {{
            const isSimilar = e.type === 'SIMILAR_TO';
            return {{
                from: e.source,
                to: e.target,
                label: isSimilar ? (e.score ? e.score.toFixed(2) : 'SIMILAR') : '',
                arrows: isSimilar ? '' : 'to',
                color: {{
                    color: isSimilar ? '#e94560' : '#555',
                    highlight: isSimilar ? '#ff6b8a' : '#888'
                }},
                width: isSimilar ? 2 : 1,
                dashes: isSimilar,
                smooth: {{
                    type: isSimilar ? 'curvedCW' : 'continuous',
                    roundness: isSimilar ? 0.2 : 0.5
                }},
                font: {{ size: 9, color: '#e94560', strokeWidth: 0 }}
            }};
        }});
        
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
                    gravitationalConstant: -3000,
                    centralGravity: 0.2,
                    springLength: 200,
                    springConstant: 0.02,
                    damping: 0.4
                }},
                stabilization: {{
                    iterations: 150
                }}
            }},
            interaction: {{
                hover: true,
                tooltipDelay: 100,
                zoomView: true,
                dragView: true
            }},
            nodes: {{
                borderWidth: 2,
                shadow: true
            }},
            edges: {{
                smooth: {{
                    type: 'continuous'
                }}
            }},
            groups: {{
                Creative: {{
                    shape: 'diamond',
                    size: 40,
                    color: '#FF6B6B'
                }},
                SceneNode: {{
                    shape: 'dot',
                    size: 20
                }}
            }}
        }};
        
        const network = new vis.Network(container, data, options);
        
        // Клік на ноді - показати інфо
        network.on('click', function(params) {{
            const nodeInfo = document.getElementById('nodeInfo');
            const nodeTitle = document.getElementById('nodeTitle');
            const nodeContent = document.getElementById('nodeContent');
            
            if (params.nodes.length > 0) {{
                const nodeId = params.nodes[0];
                const node = graphData.nodes.find(n => n.id === nodeId);
                if (node) {{
                    console.log('Node details:', node);
                    nodeTitle.textContent = node.label + ': ' + node.type;
                    
                    let content = '<p><strong>Title:</strong> ' + (node.title || 'N/A') + '</p>';
                    if (node.creative_id) {{
                        content += '<p><strong>Creative ID:</strong> ' + node.creative_id + '</p>';
                    }}
                    if (node.properties.visual_features) {{
                        content += '<p><strong>Visual Features:</strong> ' + node.properties.visual_features.substring(0, 200) + '</p>';
                    }}
                    if (node.properties.file_name) {{
                        content += '<p><strong>File:</strong> ' + node.properties.file_name + '</p>';
                    }}
                    
                    nodeContent.innerHTML = content;
                    nodeInfo.classList.add('visible');
                }}
            }} else {{
                nodeInfo.classList.remove('visible');
            }}
        }});
        
        // Подвійний клік - зум до ноди
        network.on('doubleClick', function(params) {{
            if (params.nodes.length > 0) {{
                network.focus(params.nodes[0], {{
                    scale: 1.5,
                    animation: true
                }});
            }}
        }});
    </script>
</body>
</html>"""
    
    output_file = Path(__file__).parent / f"{output_name}.html"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Export knowledge graph for visualization')
    parser.add_argument('--creative', '-c', type=str, help='Export specific creative ID')
    parser.add_argument('--limit', '-l', type=int, default=50, help='Max creatives to export (default: 50)')
    
    args = parser.parse_args()
    main(creative_id=args.creative, limit_creatives=args.limit)
