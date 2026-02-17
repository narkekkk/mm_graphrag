"""
Asset Linker service for cross-creative asset linking.

This service finds similar visual assets (SceneNodes) across different creatives
and creates SIMILAR_TO relationships between them in Neo4j.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.db.qdrant import get_qdrant_client, QdrantClient
from src.services.embedder import get_embedding_service, EmbeddingService

settings = get_settings()
logger = structlog.get_logger()


@dataclass
class SimilarAsset:
    """Represents a similar asset found in another creative."""
    node_id: str
    creative_id: str
    label: str
    node_type: str
    similarity_score: float


@dataclass
class AssetLinkResult:
    """Result of asset linking operation."""
    creative_id: str
    scene_nodes_embedded: int
    similar_assets_found: int
    links_created: int


class AssetLinker:
    """
    Service for finding and linking similar visual assets across creatives.
    
    This enables cross-creative analysis by connecting similar SceneNodes
    based on their embedding similarity.
    """
    
    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        qdrant_client: Optional[QdrantClient] = None,
        embedding_service: Optional[EmbeddingService] = None,
        similarity_threshold: float = 0.85,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._qdrant = qdrant_client or get_qdrant_client()
        self._embedder = embedding_service or get_embedding_service()
        self._similarity_threshold = similarity_threshold
    
    async def embed_scene_node(
        self,
        node_id: str,
        creative_id: str,
        node_type: str,
        label: str,
        visual_features: str,
    ) -> str:
        """
        Generate embedding for a scene node and store in Qdrant.
        
        Args:
            node_id: The scene node ID
            creative_id: The parent creative ID
            node_type: Type of the scene node (person, object, etc.)
            label: Descriptive label
            visual_features: Visual feature description
            
        Returns:
            The point ID in Qdrant
        """
        # Build text representation for embedding
        text_repr = f"{node_type}: {label}"
        if visual_features:
            text_repr += f" ({visual_features})"
        
        # Generate embedding
        embedding = await self._embedder.generate_embedding(text_repr)
        
        # Prepare payload
        payload = {
            "asset_id": node_id,
            "creative_id": creative_id,
            "asset_type": "scene_node",
            "node_type": node_type,
            "label": label,
            "visual_features": visual_features,
            "description": text_repr,
        }
        
        # Store in Qdrant
        point_id = str(uuid4())
        await self._qdrant.upsert_vector(
            point_id=point_id,
            vector=embedding,
            payload=payload,
        )
        
        logger.debug(f"Embedded scene node {node_id} with point_id {point_id}")
        return point_id
    
    async def find_similar_assets(
        self,
        node_id: str,
        creative_id: str,
        label: str,
        visual_features: str,
        limit: int = 10,
    ) -> List[SimilarAsset]:
        """
        Find similar scene nodes across other creatives.
        
        Args:
            node_id: The source scene node ID
            creative_id: The source creative ID (to exclude from results)
            label: Label of the source node
            visual_features: Visual features of the source node
            limit: Maximum number of similar assets to return
            
        Returns:
            List of similar assets from other creatives
        """
        # Build text representation for query
        text_repr = f"{label}"
        if visual_features:
            text_repr += f" ({visual_features})"
        
        # Generate query embedding
        query_embedding = await self._embedder.generate_query_embedding(text_repr)
        
        # Search in Qdrant for similar scene nodes
        results = await self._qdrant.search(
            query_vector=query_embedding,
            limit=limit + 10,  # Get extra to filter
            asset_type="scene_node",
            score_threshold=self._similarity_threshold,
        )
        
        # Filter out same creative and same node
        similar_assets = []
        for result in results:
            payload = result.get("payload", {})
            result_creative_id = payload.get("creative_id")
            result_node_id = payload.get("asset_id")
            
            # Skip same creative or same node
            if result_creative_id == creative_id or result_node_id == node_id:
                continue
            
            similar_assets.append(SimilarAsset(
                node_id=result_node_id,
                creative_id=result_creative_id,
                label=payload.get("label", ""),
                node_type=payload.get("node_type", "unknown"),
                similarity_score=result.get("score", 0.0),
            ))
            
            if len(similar_assets) >= limit:
                break
        
        return similar_assets
    
    def create_similarity_link(
        self,
        source_node_id: str,
        target_node_id: str,
        similarity_score: float,
    ) -> None:
        """
        Create a SIMILAR_TO relationship between two scene nodes.
        
        Args:
            source_node_id: The source scene node ID
            target_node_id: The target scene node ID
            similarity_score: The similarity score between nodes
        """
        # Create bidirectional similarity link
        query = """
        MATCH (s1:SceneNode {id: $source_id})
        MATCH (s2:SceneNode {id: $target_id})
        MERGE (s1)-[r:SIMILAR_TO]->(s2)
        SET r.similarity_score = $score,
            r.created_at = datetime()
        """
        
        self._neo4j.run_write_query(query, {
            "source_id": source_node_id,
            "target_id": target_node_id,
            "score": similarity_score,
        })
        
        logger.debug(f"Created SIMILAR_TO link: {source_node_id} -> {target_node_id} (score: {similarity_score:.3f})")
    
    async def embed_creative_scene_nodes(self, creative_id: str) -> int:
        """
        Embed all scene nodes for a creative.
        
        Args:
            creative_id: The creative ID
            
        Returns:
            Number of nodes embedded
        """
        # Get all scene nodes for the creative
        query = """
        MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
        RETURN s.id as node_id, s.type as node_type, s.label as label, 
               s.visual_features as visual_features
        """
        
        nodes = self._neo4j.run_query(query, {"creative_id": creative_id})
        
        if not nodes:
            logger.info(f"No scene nodes found for creative {creative_id}")
            return 0
        
        count = 0
        for node in nodes:
            try:
                await self.embed_scene_node(
                    node_id=node.get("node_id", ""),
                    creative_id=creative_id,
                    node_type=node.get("node_type", "unknown"),
                    label=node.get("label", ""),
                    visual_features=node.get("visual_features", ""),
                )
                count += 1
            except Exception as e:
                logger.warning(f"Failed to embed scene node {node.get('node_id')}: {e}")
        
        logger.info(f"Embedded {count} scene nodes for creative {creative_id}")
        return count
    
    async def link_similar_assets(self, creative_id: str) -> AssetLinkResult:
        """
        Find and link similar assets for all scene nodes in a creative.
        
        This is the main entry point for cross-creative asset linking.
        Call this after building the knowledge graph for a creative.
        
        Args:
            creative_id: The creative ID to process
            
        Returns:
            AssetLinkResult with statistics
        """
        logger.info(f"Starting cross-creative asset linking for creative {creative_id}")
        
        # Step 1: Embed all scene nodes for this creative
        nodes_embedded = await self.embed_creative_scene_nodes(creative_id)
        
        if nodes_embedded == 0:
            return AssetLinkResult(
                creative_id=creative_id,
                scene_nodes_embedded=0,
                similar_assets_found=0,
                links_created=0,
            )
        
        # Step 2: Get all scene nodes for the creative
        query = """
        MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
        RETURN s.id as node_id, s.label as label, s.visual_features as visual_features
        """
        nodes = self._neo4j.run_query(query, {"creative_id": creative_id})
        
        # Step 3: Find and link similar assets for each node
        total_similar = 0
        total_links = 0
        
        for node in nodes:
            node_id = node.get("node_id", "")
            label = node.get("label", "")
            visual_features = node.get("visual_features", "")
            
            try:
                # Find similar assets
                similar_assets = await self.find_similar_assets(
                    node_id=node_id,
                    creative_id=creative_id,
                    label=label,
                    visual_features=visual_features,
                    limit=5,  # Link to top 5 similar assets
                )
                
                total_similar += len(similar_assets)
                
                # Create links
                for similar in similar_assets:
                    try:
                        self.create_similarity_link(
                            source_node_id=node_id,
                            target_node_id=similar.node_id,
                            similarity_score=similar.similarity_score,
                        )
                        total_links += 1
                    except Exception as e:
                        logger.warning(f"Failed to create link {node_id} -> {similar.node_id}: {e}")
                        
            except Exception as e:
                logger.warning(f"Failed to find similar assets for {node_id}: {e}")
        
        logger.info(
            f"Cross-creative linking complete for {creative_id}: "
            f"{nodes_embedded} nodes embedded, {total_similar} similar found, {total_links} links created"
        )
        
        return AssetLinkResult(
            creative_id=creative_id,
            scene_nodes_embedded=nodes_embedded,
            similar_assets_found=total_similar,
            links_created=total_links,
        )
    
    async def get_similar_creatives(
        self,
        creative_id: str,
        limit: int = 10,
    ) -> List[Dict]:
        """
        Find creatives with similar visual assets.
        
        Args:
            creative_id: The source creative ID
            limit: Maximum number of similar creatives to return
            
        Returns:
            List of similar creatives with similarity metrics
        """
        query = """
        MATCH (c1:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s1:SceneNode)
        MATCH (s1)-[r:SIMILAR_TO]->(s2:SceneNode)<-[:HAS_SCENE_ELEMENT]-(c2:Creative)
        WHERE c1 <> c2
        WITH c2, count(r) as shared_assets, avg(r.similarity_score) as avg_similarity
        ORDER BY shared_assets DESC, avg_similarity DESC
        LIMIT $limit
        RETURN c2.id as creative_id, c2.file_name as file_name,
               shared_assets, avg_similarity
        """
        
        results = self._neo4j.run_query(query, {
            "creative_id": creative_id,
            "limit": limit,
        })
        
        return [
            {
                "creative_id": r.get("creative_id"),
                "file_name": r.get("file_name"),
                "shared_assets": r.get("shared_assets"),
                "avg_similarity": r.get("avg_similarity"),
            }
            for r in results
        ]


# Singleton instance
_asset_linker: Optional[AssetLinker] = None


def get_asset_linker() -> AssetLinker:
    """Get the asset linker singleton."""
    global _asset_linker
    if _asset_linker is None:
        _asset_linker = AssetLinker()
    return _asset_linker
