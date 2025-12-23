"""Embedding service using gemini-embedding-001."""

from typing import List, Optional
from uuid import uuid4

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.qdrant import get_qdrant_client

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


class EmbeddingService:
    """Service for generating and storing embeddings."""
    
    def __init__(self):
        self._model_name = settings.embedding_model
        self._qdrant = get_qdrant_client()
    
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
            result = genai.embed_content(
                model=f"models/{self._model_name}",
                content=text,
                task_type="retrieval_document",
            )
            return result['embedding']
            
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
            # Gemini supports batch embedding
            results = []
            for text in valid_texts:
                result = genai.embed_content(
                    model=f"models/{self._model_name}",
                    content=text,
                    task_type="retrieval_document",
                )
                results.append(result['embedding'])
            
            return results
            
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
        
        Uses task_type="retrieval_query" for better search results.
        
        Args:
            query: Search query text
            
        Returns:
            Embedding vector optimized for query
        """
        if not query or not query.strip():
            raise ValueError("Cannot generate embedding for empty query")
        
        try:
            result = genai.embed_content(
                model=f"models/{self._model_name}",
                content=query,
                task_type="retrieval_query",
            )
            return result['embedding']
            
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

