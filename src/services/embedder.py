"""Embedding service using OpenAI text-embedding-3-large.

This model provides:
- 3072 dimensions (configurable via dimensions parameter)
- Superior performance for retrieval tasks
- Supports up to 8191 tokens per input
"""

from typing import List, Optional
from uuid import uuid4

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.qdrant import get_qdrant_client

settings = get_settings()
logger = structlog.get_logger()


class EmbeddingService:
    """
    Service for generating and storing embeddings.
    
    Uses OpenAI text-embedding-3-large which provides:
    - Input: Text (up to 8191 tokens)
    - Output: 3072 dimensions (or less via dimensions parameter)
    - Excellent retrieval performance
    """
    
    def __init__(self, output_dimensionality: Optional[int] = None):
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model_name = settings.embedding_model  # "text-embedding-3-large"
        self._qdrant = get_qdrant_client()
        # Use configured dimension or model default (3072)
        self._output_dimensionality = output_dimensionality or settings.embedding_dimension
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to embed
            
        Returns:
            List of floats representing the embedding vector
        """
        if not text or not text.strip():
            raise ValueError("Cannot generate embedding for empty text")
        
        try:
            response = self._client.embeddings.create(
                model=self._model_name,
                input=text,
                dimensions=self._output_dimensionality,
            )
            return response.data[0].embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def generate_embeddings_batch(
        self, 
        texts: List[str],
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        
        OpenAI supports batch embedding - more efficient than individual calls.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        # Filter empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            return []
        
        try:
            # OpenAI supports batch embedding
            response = self._client.embeddings.create(
                model=self._model_name,
                input=valid_texts,
                dimensions=self._output_dimensionality,
            )
            
            # Extract embeddings in order
            embeddings = [item.embedding for item in response.data]
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for a search query.
        
        Note: text-embedding-3-large uses same embedding for docs and queries.
        
        Args:
            query: Search query text
            
        Returns:
            Embedding vector optimized for query
        """
        if not query or not query.strip():
            raise ValueError("Cannot generate embedding for empty query")
        
        try:
            response = self._client.embeddings.create(
                model=self._model_name,
                input=query,
                dimensions=self._output_dimensionality,
            )
            return response.data[0].embedding
            
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            raise
    
    async def embed_and_store_asset(
        self,
        asset_id: str,
        creative_id: str,
        asset_type: str,
        description: str,
        normalized_tags: List[str],
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Generate embedding for an asset and store in Qdrant.
        
        Args:
            asset_id: UUID of the asset
            creative_id: UUID of the parent creative
            asset_type: Type of asset (hook, object, etc.)
            description: Text description to embed
            normalized_tags: List of normalized tag IDs
            metadata: Additional metadata to store
            
        Returns:
            The point ID in Qdrant
        """
        # Generate embedding
        embedding = await self.generate_embedding(description)
        
        # Prepare payload
        payload = {
            "asset_id": asset_id,
            "creative_id": creative_id,
            "asset_type": asset_type,
            "description": description,
            "normalized_tags": normalized_tags,
        }
        
        if metadata:
            payload.update(metadata)
        
        # Store in Qdrant
        point_id = str(uuid4())
        await self._qdrant.upsert_vector(
            point_id=point_id,
            vector=embedding,
            payload=payload,
        )
        
        logger.info(f"Stored embedding for asset {asset_id} with point_id {point_id}")
        return point_id
    
    async def embed_and_store_assets_batch(
        self,
        assets: List[dict],
    ) -> List[str]:
        """
        Generate embeddings and store multiple assets.
        
        Args:
            assets: List of asset dicts with keys:
                - asset_id, creative_id, asset_type, description, normalized_tags
                
        Returns:
            List of point IDs in Qdrant
        """
        if not assets:
            return []
        
        # Generate embeddings
        descriptions = [a["description"] for a in assets]
        embeddings = await self.generate_embeddings_batch(descriptions)
        
        # Prepare points for batch upsert
        points = []
        point_ids = []
        
        for asset, embedding in zip(assets, embeddings):
            point_id = str(uuid4())
            point_ids.append(point_id)
            
            payload = {
                "asset_id": asset["asset_id"],
                "creative_id": asset["creative_id"],
                "asset_type": asset["asset_type"],
                "description": asset["description"],
                "normalized_tags": asset.get("normalized_tags", []),
            }
            
            if "metadata" in asset:
                payload.update(asset["metadata"])
            
            points.append({
                "id": point_id,
                "vector": embedding,
                "payload": payload,
            })
        
        # Batch upsert
        await self._qdrant.upsert_vectors_batch(points)
        
        logger.info(f"Stored {len(points)} embeddings in batch")
        return point_ids
    
    async def embed_scene_node(
        self,
        node_id: str,
        creative_id: str,
        node_type: str,
        label: str,
        visual_features: str = "",
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Generate embedding for a scene node and store in Qdrant.
        
        Args:
            node_id: The scene node ID
            creative_id: The parent creative ID
            node_type: Type of scene node (person, object, background, etc.)
            label: Descriptive label for the node
            visual_features: Visual feature description
            metadata: Additional metadata to store
            
        Returns:
            The point ID in Qdrant
        """
        # Build text representation for embedding
        description = f"{node_type}: {label}"
        if visual_features:
            description += f" ({visual_features})"
        
        # Generate embedding
        embedding = await self.generate_embedding(description)
        
        # Prepare payload
        payload = {
            "asset_id": node_id,
            "creative_id": creative_id,
            "asset_type": "scene_node",
            "node_type": node_type,
            "label": label,
            "visual_features": visual_features,
            "description": description,
            "normalized_tags": [],
        }
        
        if metadata:
            payload.update(metadata)
        
        # Store in Qdrant
        point_id = str(uuid4())
        await self._qdrant.upsert_vector(
            point_id=point_id,
            vector=embedding,
            payload=payload,
        )
        
        logger.debug(f"Stored embedding for scene node {node_id} with point_id {point_id}")
        return point_id
    
    async def embed_scene_nodes_batch(
        self,
        nodes: List[dict],
    ) -> List[str]:
        """
        Generate embeddings and store multiple scene nodes.
        
        Args:
            nodes: List of node dicts with keys:
                - node_id, creative_id, node_type, label, visual_features
                
        Returns:
            List of point IDs in Qdrant
        """
        if not nodes:
            return []
        
        # Build descriptions
        descriptions = []
        for node in nodes:
            desc = f"{node.get('node_type', 'unknown')}: {node.get('label', '')}"
            if node.get('visual_features'):
                desc += f" ({node['visual_features']})"
            descriptions.append(desc)
        
        # Generate embeddings
        embeddings = await self.generate_embeddings_batch(descriptions)
        
        # Prepare points for batch upsert
        points = []
        point_ids = []
        
        for node, embedding, description in zip(nodes, embeddings, descriptions):
            point_id = str(uuid4())
            point_ids.append(point_id)
            
            payload = {
                "asset_id": node.get("node_id", ""),
                "creative_id": node.get("creative_id", ""),
                "asset_type": "scene_node",
                "node_type": node.get("node_type", "unknown"),
                "label": node.get("label", ""),
                "visual_features": node.get("visual_features", ""),
                "description": description,
                "normalized_tags": [],
            }
            
            points.append({
                "id": point_id,
                "vector": embedding,
                "payload": payload,
            })
        
        # Batch upsert
        await self._qdrant.upsert_vectors_batch(points)
        
        logger.info(f"Stored {len(points)} scene node embeddings in batch")
        return point_ids
    
    async def search_similar(
        self,
        query: str,
        limit: int = 10,
        asset_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[dict]:
        """
        Search for similar assets using semantic search.
        
        Args:
            query: Search query text
            limit: Maximum number of results
            asset_type: Filter by asset type
            tags: Filter by normalized tags
            score_threshold: Minimum similarity score
            
        Returns:
            List of search results with scores and payloads
        """
        # Generate query embedding
        query_embedding = await self.generate_query_embedding(query)
        
        # Search in Qdrant
        results = await self._qdrant.search(
            query_vector=query_embedding,
            limit=limit,
            asset_type=asset_type,
            tags=tags,
            score_threshold=score_threshold,
        )
        
        return results
    
    async def find_similar_assets(
        self,
        asset_id: str,
        limit: int = 10,
        exclude_same_creative: bool = True,
    ) -> List[dict]:
        """
        Find assets similar to a given asset.
        
        Args:
            asset_id: ID of the reference asset
            limit: Maximum number of results
            exclude_same_creative: Whether to exclude assets from same creative
            
        Returns:
            List of similar assets with scores
        """
        # Get the asset's embedding from Qdrant
        # First, we need to find the point by asset_id
        from qdrant_client.http.models import Filter, FieldCondition, MatchValue
        
        results = self._qdrant._client.scroll(
            collection_name=self._qdrant._collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="asset_id",
                        match=MatchValue(value=asset_id),
                    )
                ]
            ),
            limit=1,
            with_vectors=True,
        )[0]
        
        if not results:
            logger.warning(f"Asset {asset_id} not found in Qdrant")
            return []
        
        reference_point = results[0]
        reference_vector = reference_point.vector
        creative_id = reference_point.payload.get("creative_id")
        
        # Search for similar
        search_results = await self._qdrant.search(
            query_vector=reference_vector,
            limit=limit + 10,  # Get extra to filter
        )
        
        # Filter results
        filtered = []
        for result in search_results:
            # Skip the reference asset itself
            if result["payload"].get("asset_id") == asset_id:
                continue
            
            # Optionally skip same creative
            if exclude_same_creative and result["payload"].get("creative_id") == creative_id:
                continue
            
            filtered.append(result)
            
            if len(filtered) >= limit:
                break
        
        return filtered


# Singleton instance
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Get the embedding service singleton."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
