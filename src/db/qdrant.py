"""Qdrant vector database client and operations."""

from functools import lru_cache
from typing import Any, Dict, List, Optional
from uuid import UUID

from qdrant_client import QdrantClient as QdrantClientBase
from qdrant_client.http import models
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.core.config import get_settings

settings = get_settings()


class QdrantClient:
    """Wrapper around Qdrant client with helper methods."""
    
    def __init__(self):
        self._client = QdrantClientBase(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            check_compatibility=False,  # Suppress version compatibility warning
        )
        self._collection_name = settings.qdrant_collection_name
        self._dimension = settings.embedding_dimension
    
    @property
    def client(self) -> QdrantClientBase:
        """Get the underlying Qdrant client."""
        return self._client
    
    async def ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        collections = self._client.get_collections()
        collection_names = [c.name for c in collections.collections]
        
        if self._collection_name not in collection_names:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=self._dimension,
                    distance=Distance.COSINE,
                ),
            )
            
            # Create payload indexes for filtering
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="asset_type",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="creative_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name="normalized_tags",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
    
    async def upsert_vector(
        self,
        point_id: str,
        vector: List[float],
        payload: Dict[str, Any],
    ) -> None:
        """Insert or update a vector with payload."""
        self._client.upsert(
            collection_name=self._collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            ],
        )
    
    async def upsert_vectors_batch(
        self,
        points: List[Dict[str, Any]],
    ) -> None:
        """Insert or update multiple vectors."""
        point_structs = [
            PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload=p["payload"],
            )
            for p in points
        ]
        self._client.upsert(
            collection_name=self._collection_name,
            points=point_structs,
        )
    
    async def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        asset_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors with optional filtering."""
        filter_conditions = []
        
        if asset_type:
            filter_conditions.append(
                FieldCondition(
                    key="asset_type",
                    match=MatchValue(value=asset_type),
                )
            )
        
        if tags:
            for tag in tags:
                filter_conditions.append(
                    FieldCondition(
                        key="normalized_tags",
                        match=MatchValue(value=tag),
                    )
                )
        
        query_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        results = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
            score_threshold=score_threshold,
        )
        
        return [
            {
                "id": str(hit.id),
                "score": hit.score,
                "payload": hit.payload,
            }
            for hit in results.points
        ]
    
    async def search_by_text(
        self,
        query_vector: List[float],
        limit: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search using a text query (requires embedding the query first)."""
        filter_conditions = []
        
        if filters:
            if "asset_type" in filters:
                filter_conditions.append(
                    FieldCondition(
                        key="asset_type",
                        match=MatchValue(value=filters["asset_type"]),
                    )
                )
            if "creative_id" in filters:
                filter_conditions.append(
                    FieldCondition(
                        key="creative_id",
                        match=MatchValue(value=filters["creative_id"]),
                    )
                )
            if "tags" in filters:
                for tag in filters["tags"]:
                    filter_conditions.append(
                        FieldCondition(
                            key="normalized_tags",
                            match=MatchValue(value=tag),
                        )
                    )
        
        query_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        results = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
        )
        
        return [
            {
                "id": str(hit.id),
                "score": hit.score,
                "payload": hit.payload,
            }
            for hit in results.points
        ]
    
    async def get_all_vectors(
        self,
        asset_type: Optional[str] = None,
        limit: int = 10000,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Get all vectors with optional filtering (for clustering)."""
        filter_conditions = []
        
        if asset_type:
            filter_conditions.append(
                FieldCondition(
                    key="asset_type",
                    match=MatchValue(value=asset_type),
                )
            )
        
        query_filter = Filter(must=filter_conditions) if filter_conditions else None
        
        results, _ = self._client.scroll(
            collection_name=self._collection_name,
            scroll_filter=query_filter,
            limit=limit,
            offset=offset,
            with_vectors=True,
        )
        
        return [
            {
                "id": str(point.id),
                "vector": point.vector,
                "payload": point.payload,
            }
            for point in results
        ]
    
    async def delete_vector(self, point_id: str) -> None:
        """Delete a vector by ID."""
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(
                points=[point_id],
            ),
        )
    
    async def delete_by_creative_id(self, creative_id: str) -> None:
        """Delete all vectors associated with a creative."""
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="creative_id",
                            match=MatchValue(value=creative_id),
                        )
                    ]
                )
            ),
        )
    
    async def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection."""
        info = self._client.get_collection(self._collection_name)
        return {
            "points_count": info.points_count,
            "segments_count": info.segments_count,
            "status": info.status,
        }


@lru_cache
def get_qdrant_client() -> QdrantClient:
    """Get cached Qdrant client instance."""
    return QdrantClient()

