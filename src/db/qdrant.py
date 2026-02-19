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
        # Backward-compatible legacy field name
        self._collection_name = settings.qdrant_collection_name
        self._legacy_collection_name = settings.qdrant_collection_name
        self._mmkg_collection_name = settings.qdrant_mmkg_collection_name
        self._community_collection_name = settings.qdrant_community_collection_name
        self._dimension = settings.embedding_dimension
    
    @property
    def client(self) -> QdrantClientBase:
        """Get the underlying Qdrant client."""
        return self._client
    
    def _resolve_collection_name(self, collection_name: Optional[str]) -> str:
        """Resolve collection name with backward-compatible default."""
        return collection_name or self._legacy_collection_name

    async def ensure_collection(self, collection_name: Optional[str] = None) -> None:
        """Create collection if it doesn't exist."""
        target_collection = self._resolve_collection_name(collection_name)
        collections = self._client.get_collections()
        collection_names = [c.name for c in collections.collections]
        
        if target_collection not in collection_names:
            self._client.create_collection(
                collection_name=target_collection,
                vectors_config=VectorParams(
                    size=self._dimension,
                    distance=Distance.COSINE,
                ),
            )
            
            # Create payload indexes for filtering
            for field_name in ["asset_type", "creative_id", "normalized_tags", "entity_type", "modality"]:
                try:
                    self._client.create_payload_index(
                        collection_name=target_collection,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    # Some collections may not require all fields.
                    pass

    async def ensure_all_collections(self) -> None:
        """Ensure legacy/MMKG/community collections exist."""
        await self.ensure_collection(self._legacy_collection_name)
        await self.ensure_collection(self._mmkg_collection_name)
        await self.ensure_collection(self._community_collection_name)
    
    async def upsert_vector(
        self,
        point_id: str,
        vector: List[float],
        payload: Dict[str, Any],
        collection_name: Optional[str] = None,
    ) -> None:
        """Insert or update a vector with payload."""
        target_collection = self._resolve_collection_name(collection_name)
        self._client.upsert(
            collection_name=target_collection,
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
        collection_name: Optional[str] = None,
    ) -> None:
        """Insert or update multiple vectors."""
        target_collection = self._resolve_collection_name(collection_name)
        point_structs = [
            PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload=p["payload"],
            )
            for p in points
        ]
        self._client.upsert(
            collection_name=target_collection,
            points=point_structs,
        )
    
    async def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        asset_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        score_threshold: Optional[float] = None,
        collection_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors with optional filtering."""
        target_collection = self._resolve_collection_name(collection_name)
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
            collection_name=target_collection,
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
        collection_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search using a text query (requires embedding the query first)."""
        target_collection = self._resolve_collection_name(collection_name)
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
            collection_name=target_collection,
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
        collection_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Get all vectors with optional filtering (for clustering)."""
        target_collection = self._resolve_collection_name(collection_name)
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
            collection_name=target_collection,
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
    
    async def delete_vector(self, point_id: str, collection_name: Optional[str] = None) -> None:
        """Delete a vector by ID."""
        target_collection = self._resolve_collection_name(collection_name)
        self._client.delete(
            collection_name=target_collection,
            points_selector=models.PointIdsList(
                points=[point_id],
            ),
        )
    
    async def delete_by_creative_id(
        self,
        creative_id: str,
        collection_name: Optional[str] = None,
    ) -> None:
        """Delete all vectors associated with a creative."""
        target_collection = self._resolve_collection_name(collection_name)
        self._client.delete(
            collection_name=target_collection,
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
    
    async def get_collection_info(self, collection_name: Optional[str] = None) -> Dict[str, Any]:
        """Get information about the collection."""
        target_collection = self._resolve_collection_name(collection_name)
        info = self._client.get_collection(target_collection)
        return {
            "points_count": info.points_count,
            "segments_count": info.segments_count,
            "status": info.status,
        }

    @property
    def legacy_collection_name(self) -> str:
        return self._legacy_collection_name

    @property
    def mmkg_collection_name(self) -> str:
        return self._mmkg_collection_name

    @property
    def community_collection_name(self) -> str:
        return self._community_collection_name


@lru_cache
def get_qdrant_client() -> QdrantClient:
    """Get cached Qdrant client instance."""
    return QdrantClient()
