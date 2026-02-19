"""
Community Detection Service using NetworkX and Louvain/Leiden algorithms.

Implements hierarchical community detection for the knowledge graph to support
global search capabilities as described in the MMGraphRAG paper.

Supports two algorithms:
- Louvain: Fast, good quality (via NetworkX)
- Hierarchical Leiden: Better quality, supports multi-level hierarchy (via graspologic)
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4

import networkx as nx
import numpy as np
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient

# Try to import graspologic for hierarchical Leiden
try:
    from graspologic.partition import hierarchical_leiden
    GRASPOLOGIC_AVAILABLE = True
except ImportError:
    GRASPOLOGIC_AVAILABLE = False
    hierarchical_leiden = None

settings = get_settings()
logger = structlog.get_logger()


class CommunityAlgorithm(str, Enum):
    """Available community detection algorithms."""
    LOUVAIN = "louvain"
    LEIDEN = "leiden"


@dataclass
class HierarchyLevel:
    """Represents one level in the community hierarchy."""
    level: int
    communities: Dict[int, Set[str]]  # community_id -> set of node_ids
    resolution: float
    modularity: float


@dataclass
class HierarchyTree:
    """Represents the full community hierarchy."""
    levels: List[HierarchyLevel]
    node_to_communities: Dict[str, List[int]]  # node_id -> [community_ids at each level]
    total_nodes: int
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class CommunityInfo:
    """Information about a detected community."""
    community_id: str
    level: int
    size: int
    node_ids: List[str]
    node_types: Dict[str, int]  # Count of each node type
    key_patterns: List[str]
    internal_edges: int
    modularity_contribution: float


class CommunityDetector:
    """
    Detects communities in the knowledge graph using NetworkX and Louvain algorithm.

    Key features:
    - Exports Neo4j graph to NetworkX for community detection
    - Supports hierarchical community detection (multiple resolution levels)
    - Stores community assignments back in Neo4j
    - Provides methods to query community structure
    """

    def __init__(self, neo4j_client: Optional[Neo4jClient] = None):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._graph: Optional[nx.Graph] = None

    async def export_to_networkx(
        self,
        include_scene_nodes: bool = True,
        include_text_nodes: bool = True,
        include_legacy_nodes: bool = True,
        include_mmkg_nodes: bool = True,
    ) -> nx.Graph:
        """
        Export Neo4j graph to NetworkX for community detection.

        Args:
            include_scene_nodes: Include SceneNode nodes
            include_text_nodes: Include TextNode nodes
            include_legacy_nodes: Include legacy asset nodes (Hook, Speaker, etc.)

        Returns:
            NetworkX graph with nodes and edges from Neo4j
        """
        logger.info("Exporting Neo4j graph to NetworkX")

        G = nx.Graph()

        # Build the node type filters
        node_types = []
        if include_scene_nodes:
            node_types.extend(["SceneNode"])
        if include_text_nodes:
            node_types.extend(["TextNode"])
        if include_legacy_nodes:
            node_types.extend(["Hook", "Speaker", "Object", "Emotion", "CTA", "Scenario", "Context"])
        if include_mmkg_nodes:
            node_types.extend(["TextEntity", "ImageEntity", "FeatureBlock", "ImageGlobal", "MMEntity"])

        if not node_types:
            logger.warning("No node types selected for export")
            return G

        # Export nodes
        node_query = """
        MATCH (n)
        WHERE any(label IN labels(n) WHERE label IN $node_types)
        RETURN n.id as id, labels(n) as labels, properties(n) as props
        """
        nodes = self._neo4j.run_query(node_query, {"node_types": node_types})

        for node in nodes:
            node_id = node.get("id")
            if node_id:
                labels = node.get("labels", [])
                props = node.get("props", {})
                G.add_node(
                    node_id,
                    node_type=labels[0] if labels else "Unknown",
                    **{k: v for k, v in props.items() if k != "id"}
                )

        logger.info(f"Exported {G.number_of_nodes()} nodes")

        # Export edges
        edge_query = """
        MATCH (a)-[r]->(b)
        WHERE any(label IN labels(a) WHERE label IN $node_types)
          AND any(label IN labels(b) WHERE label IN $node_types)
        RETURN a.id as source, b.id as target, type(r) as rel_type, properties(r) as props
        """
        edges = self._neo4j.run_query(edge_query, {"node_types": node_types})

        for edge in edges:
            source = edge.get("source")
            target = edge.get("target")
            if source and target and source in G and target in G:
                rel_type = edge.get("rel_type", "RELATED_TO")
                props = edge.get("props", {})
                weight = props.get("confidence", props.get("semantic_alignment", 1.0))
                G.add_edge(
                    source, target,
                    relationship=rel_type,
                    weight=weight,
                    **props
                )

        logger.info(f"Exported {G.number_of_edges()} edges")

        # Also add Creative nodes and their connections to provide context
        creative_query = """
        MATCH (c:Creative)-[r]->(n)
        WHERE any(label IN labels(n) WHERE label IN $node_types)
        RETURN c.id as creative_id, n.id as node_id, type(r) as rel_type
        """
        creative_edges = self._neo4j.run_query(creative_query, {"node_types": node_types})

        for edge in creative_edges:
            creative_id = edge.get("creative_id")
            node_id = edge.get("node_id")
            if creative_id and node_id and node_id in G:
                if creative_id not in G:
                    G.add_node(creative_id, node_type="Creative")
                G.add_edge(creative_id, node_id, relationship=edge.get("rel_type", "HAS"))

        self._graph = G
        return G

    async def detect_communities(
        self,
        resolution: float = 1.0,
        weight_attribute: str = "weight",
        random_state: int = 42,
    ) -> Dict[str, int]:
        """
        Detect communities using Louvain algorithm.

        Args:
            resolution: Resolution parameter for Louvain algorithm.
                       Higher values produce more, smaller communities.
            weight_attribute: Edge attribute to use as weight
            random_state: Random seed for reproducibility

        Returns:
            Dictionary mapping node_id to community_id
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            await self.export_to_networkx()

        if self._graph.number_of_nodes() == 0:
            logger.warning("Graph is empty, no communities to detect")
            return {}

        logger.info(f"Detecting communities with resolution={resolution}")

        try:
            # Use Louvain algorithm from networkx.community
            from networkx.algorithms.community import louvain_communities

            # louvain_communities returns a list of sets (each set is a community)
            communities = louvain_communities(
                self._graph,
                weight=weight_attribute,
                resolution=resolution,
                seed=random_state,
            )

            # Convert to node -> community_id mapping
            node_to_community = {}
            for comm_id, community_nodes in enumerate(communities):
                for node_id in community_nodes:
                    node_to_community[node_id] = comm_id

            logger.info(f"Detected {len(communities)} communities")
            return node_to_community

        except ImportError:
            logger.error("networkx.algorithms.community not available, using fallback")
            # Fallback: use connected components as communities
            components = list(nx.connected_components(self._graph))
            node_to_community = {}
            for comm_id, component in enumerate(components):
                for node_id in component:
                    node_to_community[node_id] = comm_id
            return node_to_community

    async def detect_communities_leiden(
        self,
        max_cluster_size: int = 10,
        random_state: int = 42,
    ) -> Tuple[Dict[str, List[int]], int]:
        """
        Detect communities using hierarchical Leiden algorithm from graspologic.

        This is the SOTA approach recommended by Microsoft GraphRAG paper.

        Args:
            max_cluster_size: Maximum size of clusters at finest level
            random_state: Random seed for reproducibility

        Returns:
            Tuple of (node_to_community_hierarchy, num_levels)
            where node_to_community_hierarchy maps node_id to list of community IDs at each level
        """
        if not GRASPOLOGIC_AVAILABLE:
            logger.warning("graspologic not available, falling back to Louvain")
            # Fallback to multi-resolution Louvain
            node_to_comm = await self.detect_communities()
            return {node_id: [comm_id] for node_id, comm_id in node_to_comm.items()}, 1

        if self._graph is None or self._graph.number_of_nodes() == 0:
            await self.export_to_networkx()

        if self._graph.number_of_nodes() == 0:
            logger.warning("Graph is empty, no communities to detect")
            return {}, 0

        logger.info(f"Detecting communities with hierarchical Leiden (max_cluster_size={max_cluster_size})")

        try:
            # Run hierarchical Leiden algorithm
            community_mapping = hierarchical_leiden(
                self._graph,
                max_cluster_size=max_cluster_size,
                random_seed=random_state,
            )

            # Process results - community_mapping is a dict: node_id -> list of community IDs at each level
            # Convert node indices to node IDs
            node_list = list(self._graph.nodes())
            node_to_hierarchy: Dict[str, List[int]] = {}

            # Determine number of levels from the mapping
            num_levels = 0
            for node_idx, community_hierarchy in community_mapping.items():
                node_id = node_list[node_idx] if isinstance(node_idx, int) else node_idx
                hierarchy = list(community_hierarchy) if hasattr(community_hierarchy, '__iter__') else [community_hierarchy]
                node_to_hierarchy[node_id] = hierarchy
                num_levels = max(num_levels, len(hierarchy))

            logger.info(f"Hierarchical Leiden detected {num_levels} levels")
            return node_to_hierarchy, num_levels

        except Exception as e:
            logger.error(f"Hierarchical Leiden failed: {e}, falling back to Louvain")
            node_to_comm = await self.detect_communities()
            return {node_id: [comm_id] for node_id, comm_id in node_to_comm.items()}, 1

    async def build_hierarchy(
        self,
        max_levels: int = 3,
        resolutions: Optional[List[float]] = None,
        algorithm: CommunityAlgorithm = CommunityAlgorithm.LEIDEN,
        max_cluster_size: int = 10,
    ) -> HierarchyTree:
        """
        Build hierarchical community structure with multiple resolution levels.

        Args:
            max_levels: Maximum number of hierarchy levels
            resolutions: List of resolution values for each level (for Louvain).
                        If None, uses [0.5, 1.0, 2.0] for 3 levels.
            algorithm: Algorithm to use (LOUVAIN or LEIDEN)
            max_cluster_size: Maximum cluster size for Leiden algorithm

        Returns:
            HierarchyTree containing all levels and mappings
        """
        if self._graph is None:
            await self.export_to_networkx()

        # Use Leiden if available and requested
        if algorithm == CommunityAlgorithm.LEIDEN and GRASPOLOGIC_AVAILABLE:
            return await self._build_hierarchy_leiden(max_cluster_size)

        # Fall back to Louvain with multiple resolutions
        return await self._build_hierarchy_louvain(max_levels, resolutions)

    async def _build_hierarchy_leiden(
        self,
        max_cluster_size: int = 10,
    ) -> HierarchyTree:
        """Build hierarchy using hierarchical Leiden algorithm."""
        logger.info("Building hierarchy with hierarchical Leiden algorithm")

        node_to_hierarchy, num_levels = await self.detect_communities_leiden(
            max_cluster_size=max_cluster_size
        )

        if not node_to_hierarchy:
            # Empty graph
            return HierarchyTree(
                levels=[],
                node_to_communities={},
                total_nodes=0,
            )

        # Convert to HierarchyTree format
        levels = []
        node_to_communities: Dict[str, List[int]] = node_to_hierarchy

        for level_idx in range(num_levels):
            communities: Dict[int, Set[str]] = {}

            for node_id, hierarchy in node_to_hierarchy.items():
                if level_idx < len(hierarchy):
                    comm_id = hierarchy[level_idx]
                    if comm_id not in communities:
                        communities[comm_id] = set()
                    communities[comm_id].add(node_id)

            # Calculate modularity for this level
            partition = {
                node_id: hierarchy[level_idx]
                for node_id, hierarchy in node_to_hierarchy.items()
                if level_idx < len(hierarchy)
            }
            modularity = self._calculate_modularity(partition)

            levels.append(HierarchyLevel(
                level=level_idx,
                communities=communities,
                resolution=1.0,  # Leiden doesn't use resolution
                modularity=modularity,
            ))

            logger.info(
                f"Leiden Level {level_idx}: {len(communities)} communities, "
                f"modularity={modularity:.4f}"
            )

        return HierarchyTree(
            levels=levels,
            node_to_communities=node_to_communities,
            total_nodes=self._graph.number_of_nodes() if self._graph else 0,
        )

    async def _build_hierarchy_louvain(
        self,
        max_levels: int = 3,
        resolutions: Optional[List[float]] = None,
    ) -> HierarchyTree:
        """Build hierarchy using multi-resolution Louvain algorithm."""
        if resolutions is None:
            # Default resolutions: coarse to fine
            resolutions = [0.5 * (i + 1) for i in range(max_levels)]

        logger.info(f"Building hierarchy with Louvain ({len(resolutions)} levels)")

        levels = []
        node_to_communities: Dict[str, List[int]] = {
            node: [] for node in self._graph.nodes()
        }

        for level_idx, resolution in enumerate(resolutions):
            # Detect communities at this resolution
            node_to_comm = await self.detect_communities(resolution=resolution)

            # Organize by community
            communities: Dict[int, Set[str]] = {}
            for node_id, comm_id in node_to_comm.items():
                if comm_id not in communities:
                    communities[comm_id] = set()
                communities[comm_id].add(node_id)
                node_to_communities[node_id].append(comm_id)

            # Calculate modularity for this partition
            modularity = self._calculate_modularity(node_to_comm)

            levels.append(HierarchyLevel(
                level=level_idx,
                communities=communities,
                resolution=resolution,
                modularity=modularity,
            ))

            logger.info(
                f"Level {level_idx}: {len(communities)} communities, "
                f"modularity={modularity:.4f}"
            )

        return HierarchyTree(
            levels=levels,
            node_to_communities=node_to_communities,
            total_nodes=self._graph.number_of_nodes(),
        )

    def _calculate_modularity(self, partition: Dict[str, int]) -> float:
        """Calculate modularity of a partition."""
        if self._graph is None or not partition:
            return 0.0

        try:
            from networkx.algorithms.community.quality import modularity

            # Convert partition dict to list of sets
            communities: Dict[int, Set[str]] = {}
            for node_id, comm_id in partition.items():
                if comm_id not in communities:
                    communities[comm_id] = set()
                communities[comm_id].add(node_id)

            community_list = list(communities.values())
            return modularity(self._graph, community_list)

        except Exception as e:
            logger.warning(f"Could not calculate modularity: {e}")
            return 0.0

    async def store_communities_in_neo4j(
        self,
        hierarchy: HierarchyTree,
    ) -> Dict[str, Any]:
        """
        Store detected communities as nodes in Neo4j.

        Creates:
        - Community nodes with level, size, and metadata
        - BELONGS_TO relationships from nodes to communities
        - PART_OF relationships between community levels

        Args:
            hierarchy: The hierarchy tree to store

        Returns:
            Statistics about created nodes and relationships
        """
        logger.info("Storing communities in Neo4j")

        stats = {
            "communities_created": 0,
            "belongs_to_relationships": 0,
            "part_of_relationships": 0,
        }

        # Create Community constraint if not exists
        try:
            self._neo4j.run_write_query(
                "CREATE CONSTRAINT community_id IF NOT EXISTS "
                "FOR (c:Community) REQUIRE c.id IS UNIQUE"
            )
        except Exception:
            pass  # Constraint may already exist

        # Store communities at each level
        for level in hierarchy.levels:
            for comm_id, node_ids in level.communities.items():
                # Generate unique community ID
                community_node_id = f"community_L{level.level}_C{comm_id}"

                # Get node type distribution for this community
                node_types: Dict[str, int] = {}
                for node_id in node_ids:
                    if self._graph and node_id in self._graph:
                        node_type = self._graph.nodes[node_id].get("node_type", "Unknown")
                        node_types[node_type] = node_types.get(node_type, 0) + 1

                # Extract key patterns (most common node types)
                key_patterns = sorted(
                    node_types.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:5]
                key_patterns_str = [f"{t}:{c}" for t, c in key_patterns]

                # Create Community node
                create_community_query = """
                MERGE (c:Community {id: $id})
                SET c.level = $level,
                    c.size = $size,
                    c.key_patterns = $key_patterns,
                    c.resolution = $resolution,
                    c.modularity = $modularity,
                    c.updated_at = datetime()
                """
                self._neo4j.run_write_query(create_community_query, {
                    "id": community_node_id,
                    "level": level.level,
                    "size": len(node_ids),
                    "key_patterns": key_patterns_str,
                    "resolution": level.resolution,
                    "modularity": level.modularity,
                })
                stats["communities_created"] += 1

                # Create BELONGS_TO relationships
                for node_id in node_ids:
                    belongs_query = """
                    MATCH (n {id: $node_id})
                    MATCH (c:Community {id: $community_id})
                    MERGE (n)-[r:BELONGS_TO]->(c)
                    SET r.level = $level,
                        r.weight = 1.0
                    """
                    try:
                        self._neo4j.run_write_query(belongs_query, {
                            "node_id": node_id,
                            "community_id": community_node_id,
                            "level": level.level,
                        })
                        stats["belongs_to_relationships"] += 1
                    except Exception as e:
                        # Node might not exist in Neo4j
                        pass

        # Create PART_OF relationships between levels
        if len(hierarchy.levels) > 1:
            for i in range(len(hierarchy.levels) - 1):
                child_level = hierarchy.levels[i]
                parent_level = hierarchy.levels[i + 1]

                # For each child community, find the parent community
                # that contains most of its nodes
                for child_comm_id, child_nodes in child_level.communities.items():
                    parent_votes: Dict[int, int] = {}

                    for node_id in child_nodes:
                        if node_id in hierarchy.node_to_communities:
                            communities = hierarchy.node_to_communities[node_id]
                            if len(communities) > i + 1:
                                parent_comm = communities[i + 1]
                                parent_votes[parent_comm] = parent_votes.get(parent_comm, 0) + 1

                    if parent_votes:
                        # Find majority parent
                        parent_comm_id = max(parent_votes.items(), key=lambda x: x[1])[0]

                        child_id = f"community_L{child_level.level}_C{child_comm_id}"
                        parent_id = f"community_L{parent_level.level}_C{parent_comm_id}"

                        part_of_query = """
                        MATCH (child:Community {id: $child_id})
                        MATCH (parent:Community {id: $parent_id})
                        MERGE (child)-[r:PART_OF]->(parent)
                        """
                        try:
                            self._neo4j.run_write_query(part_of_query, {
                                "child_id": child_id,
                                "parent_id": parent_id,
                            })
                            stats["part_of_relationships"] += 1
                        except Exception:
                            pass

        logger.info(f"Stored communities: {stats}")
        return stats

    async def get_community_nodes(
        self,
        community_id: str,
    ) -> List[Dict[str, Any]]:
        """
        Get all nodes belonging to a community.

        Args:
            community_id: The community node ID

        Returns:
            List of node dictionaries with their properties
        """
        query = """
        MATCH (n)-[:BELONGS_TO]->(c:Community {id: $community_id})
        RETURN n.id as id, labels(n) as labels, properties(n) as props
        """
        results = self._neo4j.run_query(query, {"community_id": community_id})

        return [
            {
                "id": r.get("id"),
                "labels": r.get("labels", []),
                "properties": r.get("props", {}),
            }
            for r in results
        ]

    async def get_community_by_level(
        self,
        level: int,
    ) -> List[CommunityInfo]:
        """
        Get all communities at a specific hierarchy level.

        Args:
            level: Hierarchy level (0 = most granular)

        Returns:
            List of CommunityInfo objects
        """
        query = """
        MATCH (c:Community {level: $level})
        OPTIONAL MATCH (n)-[:BELONGS_TO]->(c)
        WITH c, collect(n.id) as node_ids, collect(labels(n)[0]) as node_types
        RETURN c.id as id, c.level as level, c.size as size,
               c.key_patterns as key_patterns, c.summary as summary,
               node_ids, node_types
        """
        results = self._neo4j.run_query(query, {"level": level})

        communities = []
        for r in results:
            # Count node types
            node_types_list = r.get("node_types", [])
            type_counts: Dict[str, int] = {}
            for t in node_types_list:
                if t:
                    type_counts[t] = type_counts.get(t, 0) + 1

            communities.append(CommunityInfo(
                community_id=r.get("id", ""),
                level=r.get("level", 0),
                size=r.get("size", 0),
                node_ids=r.get("node_ids", []),
                node_types=type_counts,
                key_patterns=r.get("key_patterns", []),
                internal_edges=0,  # Could calculate if needed
                modularity_contribution=0.0,
            ))

        return communities

    async def get_node_community(
        self,
        node_id: str,
        level: Optional[int] = None,
    ) -> Optional[str]:
        """
        Get the community ID for a specific node.

        Args:
            node_id: The node ID to look up
            level: Optional hierarchy level (returns lowest level if not specified)

        Returns:
            Community ID or None if not found
        """
        if level is not None:
            query = """
            MATCH (n {id: $node_id})-[:BELONGS_TO]->(c:Community {level: $level})
            RETURN c.id as community_id
            """
            params = {"node_id": node_id, "level": level}
        else:
            query = """
            MATCH (n {id: $node_id})-[:BELONGS_TO]->(c:Community)
            RETURN c.id as community_id, c.level as level
            ORDER BY c.level ASC
            LIMIT 1
            """
            params = {"node_id": node_id}

        results = self._neo4j.run_query(query, params)

        if results:
            return results[0].get("community_id")
        return None

    async def delete_all_communities(self) -> int:
        """
        Delete all community nodes and relationships.

        Returns:
            Number of communities deleted
        """
        # First count
        count_query = "MATCH (c:Community) RETURN count(c) as count"
        count_result = self._neo4j.run_query(count_query)
        count = count_result[0].get("count", 0) if count_result else 0

        # Delete
        delete_query = """
        MATCH (c:Community)
        DETACH DELETE c
        """
        self._neo4j.run_write_query(delete_query)

        logger.info(f"Deleted {count} community nodes")
        return count


# Singleton instance
_community_detector: Optional[CommunityDetector] = None


def get_community_detector() -> CommunityDetector:
    """Get the community detector singleton."""
    global _community_detector
    if _community_detector is None:
        _community_detector = CommunityDetector()
    return _community_detector
