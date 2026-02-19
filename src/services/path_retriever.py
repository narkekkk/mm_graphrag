"""
Path Retrieval Engine for Multi-hop Graph Reasoning.

Retrieves paths through the knowledge graph to support
path-based reasoning for answer generation.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient

settings = get_settings()
logger = structlog.get_logger()


@dataclass
class PathNode:
    """A node in a path."""
    id: str
    labels: List[str]
    properties: Dict[str, Any] = field(default_factory=dict)

    @property
    def node_type(self) -> str:
        return self.labels[0] if self.labels else "Unknown"


@dataclass
class PathRelationship:
    """A relationship in a path."""
    rel_type: str
    properties: Dict[str, Any] = field(default_factory=dict)
    direction: str = "outgoing"  # outgoing or incoming


@dataclass
class Path:
    """A complete path through the graph."""
    nodes: List[PathNode]
    relationships: List[PathRelationship]
    length: int = 0

    def __post_init__(self):
        self.length = len(self.relationships)

    @property
    def start_node(self) -> Optional[PathNode]:
        return self.nodes[0] if self.nodes else None

    @property
    def end_node(self) -> Optional[PathNode]:
        return self.nodes[-1] if self.nodes else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [
                {"id": n.id, "type": n.node_type, "props": n.properties}
                for n in self.nodes
            ],
            "relationships": [
                {"type": r.rel_type, "props": r.properties}
                for r in self.relationships
            ],
            "length": self.length,
        }

    def to_string(self) -> str:
        """Convert path to human-readable string."""
        if not self.nodes:
            return "(empty path)"

        parts = []
        for i, node in enumerate(self.nodes):
            # Add node
            desc = node.properties.get("description", node.properties.get("label", node.id))
            if len(str(desc)) > 30:
                desc = str(desc)[:30] + "..."
            parts.append(f"({node.node_type}: {desc})")

            # Add relationship if not last node
            if i < len(self.relationships):
                rel = self.relationships[i]
                parts.append(f"-[{rel.rel_type}]->")

        return "".join(parts)


class PathRetriever:
    """
    Retrieves paths through the knowledge graph.

    Key features:
    - Configurable max hop depth (1-5)
    - All-paths vs shortest-path modes
    - Path filtering by node types
    - Path serialization for LLM
    """

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        default_max_hops: int = 3,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._default_max_hops = default_max_hops

    async def find_paths(
        self,
        start_type: str,
        end_type: str,
        max_hops: int = 4,
        mode: str = "all",
        limit: int = 50,
    ) -> List[Path]:
        """
        Find all paths between node types.

        Args:
            start_type: Starting node label (e.g., "Creative", "Hook")
            end_type: Ending node label (e.g., "Emotion", "CTA")
            max_hops: Maximum path length (1-5)
            mode: "all" for all paths, "shortest" for shortest only
            limit: Maximum number of paths to return

        Returns:
            List of Path objects
        """
        logger.info(f"Finding paths from {start_type} to {end_type} (max {max_hops} hops)")

        max_hops = min(max_hops, 5)  # Safety limit

        if mode == "shortest":
            query = f"""
            MATCH path = shortestPath((a:{start_type})-[*1..{max_hops}]-(b:{end_type}))
            WHERE a <> b
            RETURN path
            LIMIT {limit}
            """
        else:
            query = f"""
            MATCH path = (a:{start_type})-[*1..{max_hops}]-(b:{end_type})
            WHERE a <> b
            RETURN path
            LIMIT {limit}
            """

        results = self._neo4j.run_query(query)
        return self._parse_paths(results)

    async def find_paths_from_node(
        self,
        node_id: str,
        max_hops: int = 3,
        direction: str = "both",
        node_types: Optional[List[str]] = None,
        limit: int = 30,
    ) -> List[Path]:
        """
        Find all paths starting from a specific node.

        Args:
            node_id: Starting node ID
            max_hops: Maximum path length
            direction: "outgoing", "incoming", or "both"
            node_types: Filter to only include paths through these node types
            limit: Maximum paths to return

        Returns:
            List of Path objects
        """
        logger.info(f"Finding paths from node {node_id}")

        if direction == "outgoing":
            rel_pattern = f"-[*1..{max_hops}]->"
        elif direction == "incoming":
            rel_pattern = f"<-[*1..{max_hops}]-"
        else:
            rel_pattern = f"-[*1..{max_hops}]-"

        if node_types:
            type_filter = " AND all(n in nodes(path) WHERE any(label in labels(n) WHERE label IN $node_types))"
        else:
            type_filter = ""

        query = f"""
        MATCH path = (start {{id: $node_id}}){rel_pattern}(end)
        WHERE start <> end{type_filter}
        RETURN path
        LIMIT {limit}
        """

        params = {"node_id": node_id}
        if node_types:
            params["node_types"] = node_types

        results = self._neo4j.run_query(query, params)
        return self._parse_paths(results)

    async def find_paths_for_question(
        self,
        question: str,
        creative_id: Optional[str] = None,
        max_paths: int = 50,
        max_hops: int = 3,
    ) -> List[Path]:
        """
        Find question-relevant paths using keyword extraction.

        Args:
            question: The user's question
            creative_id: Optional creative to focus on
            max_paths: Maximum paths to return
            max_hops: Maximum path length

        Returns:
            List of relevant Path objects
        """
        logger.info(f"Finding paths relevant to question")

        paths = []

        # Strategy 1: If creative_id provided, get paths from that creative
        if creative_id:
            creative_paths = await self.find_paths_from_node(
                node_id=creative_id,
                max_hops=max_hops,
                direction="outgoing",
                limit=max_paths // 2,
            )
            paths.extend(creative_paths)

        # Strategy 2: Get paths based on common question patterns
        # Find paths between important node types
        important_paths = [
            ("Creative", "Hook"),
            ("Creative", "Emotion"),
            ("Hook", "Emotion"),
            ("Creative", "CTA"),
            ("SceneNode", "TextNode"),
        ]
        if (settings.mm_indexing_mode or "").lower().startswith("paper"):
            important_paths.extend([
                ("Creative", "TextEntity"),
                ("Creative", "ImageEntity"),
                ("FeatureBlock", "ImageEntity"),
                ("ImageEntity", "TextEntity"),
                ("ImageEntity", "MMEntity"),
                ("TextEntity", "MMEntity"),
                ("ImageGlobal", "Creative"),
            ])

        remaining = max_paths - len(paths)
        per_pattern = max(5, remaining // len(important_paths))

        for start_type, end_type in important_paths:
            try:
                pattern_paths = await self.find_paths(
                    start_type=start_type,
                    end_type=end_type,
                    max_hops=max_hops,
                    mode="all",
                    limit=per_pattern,
                )
                paths.extend(pattern_paths)
            except Exception as e:
                logger.debug(f"No paths found for {start_type} -> {end_type}: {e}")

        # Deduplicate paths
        unique_paths = self._deduplicate_paths(paths)

        return unique_paths[:max_paths]

    async def find_connecting_paths(
        self,
        node_id_1: str,
        node_id_2: str,
        max_hops: int = 4,
        limit: int = 10,
    ) -> List[Path]:
        """
        Find all paths connecting two specific nodes.

        Args:
            node_id_1: First node ID
            node_id_2: Second node ID
            max_hops: Maximum path length
            limit: Maximum paths to return

        Returns:
            List of connecting paths
        """
        query = f"""
        MATCH path = (a {{id: $node_id_1}})-[*1..{max_hops}]-(b {{id: $node_id_2}})
        RETURN path
        ORDER BY length(path)
        LIMIT {limit}
        """

        results = self._neo4j.run_query(query, {
            "node_id_1": node_id_1,
            "node_id_2": node_id_2,
        })
        return self._parse_paths(results)

    async def find_amplifier_paths(
        self,
        creative_id: str,
        max_hops: int = 3,
    ) -> List[Path]:
        """
        Find paths that show amplification patterns (REINFORCED_BY, AMPLIFIED_BY).

        These are particularly valuable for understanding marketing effectiveness.

        Args:
            creative_id: Creative to analyze
            max_hops: Maximum path length

        Returns:
            List of amplifier paths
        """
        # Look for cross-modal reinforcement patterns
        query = f"""
        MATCH path = (c:Creative {{id: $creative_id}})-[*1..{max_hops}]-(n)
        WHERE any(r in relationships(path) WHERE
            type(r) STARTS WITH 'CROSS_MODAL_REINFORCES' OR
            type(r) STARTS WITH 'CROSS_MODAL_DEMONSTRATES' OR
            type(r) = 'EVOKES' OR
            type(r) CONTAINS 'AMPLIF' OR
            type(r) = 'ALIGNED_TO' OR
            type(r) = 'MERGED_AS' OR
            type(r) = 'REFERS_TO'
        )
        RETURN path
        LIMIT 20
        """

        results = self._neo4j.run_query(query, {"creative_id": creative_id})
        return self._parse_paths(results)

    async def get_path_statistics(
        self,
        creative_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Get statistics about paths in the graph.

        Args:
            creative_id: Optional filter for specific creative

        Returns:
            Statistics dictionary
        """
        if creative_id:
            query = """
            MATCH (c:Creative {id: $creative_id})-[r]->(n)
            WITH type(r) as rel_type, labels(n)[0] as end_type, count(*) as count
            RETURN rel_type, end_type, count
            ORDER BY count DESC
            """
            params = {"creative_id": creative_id}
        else:
            query = """
            MATCH ()-[r]->()
            WITH type(r) as rel_type, count(*) as count
            RETURN rel_type, count
            ORDER BY count DESC
            LIMIT 20
            """
            params = {}

        results = self._neo4j.run_query(query, params)

        return {
            "relationship_distribution": {
                r.get("rel_type", "unknown"): r.get("count", 0)
                for r in results
            },
            "total_relationships": sum(r.get("count", 0) for r in results),
        }

    def _parse_paths(self, results: List[Dict]) -> List[Path]:
        """Parse Cypher path results into Path objects."""
        paths = []

        for result in results:
            path_data = result.get("path")
            if not path_data:
                continue

            try:
                nodes = []
                relationships = []

                # Handle neo4j path object
                if hasattr(path_data, 'nodes'):
                    for node in path_data.nodes:
                        nodes.append(PathNode(
                            id=dict(node).get("id", str(node.element_id)),
                            labels=list(node.labels),
                            properties=dict(node),
                        ))

                    for rel in path_data.relationships:
                        relationships.append(PathRelationship(
                            rel_type=rel.type,
                            properties=dict(rel),
                        ))
                else:
                    # Handle dict-based path (from some drivers)
                    continue

                if nodes:
                    paths.append(Path(nodes=nodes, relationships=relationships))

            except Exception as e:
                logger.debug(f"Failed to parse path: {e}")
                continue

        return paths

    def _deduplicate_paths(self, paths: List[Path]) -> List[Path]:
        """Remove duplicate paths based on node sequence."""
        seen: Set[str] = set()
        unique = []

        for path in paths:
            # Create signature from node IDs
            signature = "->".join(n.id for n in path.nodes)
            if signature not in seen:
                seen.add(signature)
                unique.append(path)

        return unique

    def serialize_paths_for_llm(
        self,
        paths: List[Path],
        max_paths: int = 20,
    ) -> str:
        """
        Serialize paths into a format suitable for LLM processing.

        Args:
            paths: List of paths to serialize
            max_paths: Maximum paths to include

        Returns:
            Formatted string representation
        """
        if not paths:
            return "No relevant paths found in the knowledge graph."

        lines = [f"**Found {len(paths)} relevant paths:**\n"]

        for i, path in enumerate(paths[:max_paths]):
            lines.append(f"{i+1}. {path.to_string()}")

        if len(paths) > max_paths:
            lines.append(f"\n... and {len(paths) - max_paths} more paths")

        return "\n".join(lines)


# Singleton instance
_path_retriever: Optional[PathRetriever] = None


def get_path_retriever() -> PathRetriever:
    """Get the path retriever singleton."""
    global _path_retriever
    if _path_retriever is None:
        _path_retriever = PathRetriever()
    return _path_retriever
