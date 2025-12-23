"""
Redis Caching Layer for MMGraphRAG.

Provides caching for community summaries, embeddings,
and frequent query results to improve performance.
"""

import hashlib
import json
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import redis
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


@dataclass
class CacheConfig:
    """Configuration for cache TTLs."""
    # TTL in seconds
    community_summary_ttl: int = 86400 * 7  # 7 days
    embedding_ttl: int = 86400 * 30  # 30 days
    query_result_ttl: int = 3600  # 1 hour
    path_ttl: int = 3600 * 6  # 6 hours
    global_context_ttl: int = 3600 * 2  # 2 hours


class CacheKeyBuilder:
    """Builds consistent cache keys."""

    PREFIX = "mmgraphrag"

    @classmethod
    def community_summary(cls, community_id: str) -> str:
        return f"{cls.PREFIX}:community:summary:{community_id}"

    @classmethod
    def community_embedding(cls, community_id: str) -> str:
        return f"{cls.PREFIX}:community:embedding:{community_id}"

    @classmethod
    def text_embedding(cls, text_hash: str) -> str:
        return f"{cls.PREFIX}:embedding:text:{text_hash}"

    @classmethod
    def query_result(cls, query_hash: str) -> str:
        return f"{cls.PREFIX}:query:result:{query_hash}"

    @classmethod
    def paths(cls, start_node: str, end_node: str, max_hops: int) -> str:
        return f"{cls.PREFIX}:paths:{start_node}:{end_node}:{max_hops}"

    @classmethod
    def global_context(cls, question_hash: str) -> str:
        return f"{cls.PREFIX}:global:context:{question_hash}"

    @classmethod
    def creative_analysis(cls, creative_id: str) -> str:
        return f"{cls.PREFIX}:creative:analysis:{creative_id}"

    @staticmethod
    def hash_text(text: str) -> str:
        """Create a hash of text for cache key."""
        return hashlib.sha256(text.encode()).hexdigest()[:32]


class RedisCache:
    """
    Redis-based caching layer for MMGraphRAG.

    Key features:
    - Cache community summaries
    - Cache embeddings (text and community)
    - Cache query results
    - Cache path computations
    - Configurable TTLs
    - Graceful fallback when Redis unavailable
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        config: Optional[CacheConfig] = None,
    ):
        self._config = config or CacheConfig()
        self._redis_url = redis_url or getattr(settings, 'redis_url', 'redis://localhost:6379')
        self._client: Optional[redis.Redis] = None
        self._connected = False

        self._connect()

    def _connect(self) -> None:
        """Connect to Redis."""
        try:
            self._client = redis.from_url(
                self._redis_url,
                decode_responses=False,  # We handle encoding ourselves
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            # Test connection
            self._client.ping()
            self._connected = True
            logger.info("Connected to Redis cache")
        except redis.ConnectionError as e:
            logger.warning(f"Failed to connect to Redis: {e}. Caching disabled.")
            self._connected = False
        except Exception as e:
            logger.warning(f"Redis error: {e}. Caching disabled.")
            self._connected = False

    @property
    def is_connected(self) -> bool:
        """Check if Redis is connected."""
        return self._connected

    def _serialize(self, value: Any) -> bytes:
        """Serialize value for storage."""
        return pickle.dumps(value)

    def _deserialize(self, data: bytes) -> Any:
        """Deserialize value from storage."""
        return pickle.loads(data)

    # Community Summary Caching

    def get_community_summary(self, community_id: str) -> Optional[Dict[str, Any]]:
        """Get cached community summary."""
        if not self._connected:
            return None

        try:
            key = CacheKeyBuilder.community_summary(community_id)
            data = self._client.get(key)
            if data:
                return self._deserialize(data)
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
        return None

    def set_community_summary(
        self,
        community_id: str,
        summary: Dict[str, Any],
    ) -> bool:
        """Cache a community summary."""
        if not self._connected:
            return False

        try:
            key = CacheKeyBuilder.community_summary(community_id)
            data = self._serialize(summary)
            self._client.setex(
                key,
                self._config.community_summary_ttl,
                data,
            )
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    def invalidate_community_summary(self, community_id: str) -> bool:
        """Invalidate a community summary cache."""
        if not self._connected:
            return False

        try:
            key = CacheKeyBuilder.community_summary(community_id)
            self._client.delete(key)
            return True
        except Exception as e:
            logger.warning(f"Cache delete error: {e}")
            return False

    # Embedding Caching

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Get cached embedding for text."""
        if not self._connected:
            return None

        try:
            text_hash = CacheKeyBuilder.hash_text(text)
            key = CacheKeyBuilder.text_embedding(text_hash)
            data = self._client.get(key)
            if data:
                return self._deserialize(data)
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
        return None

    def set_embedding(self, text: str, embedding: List[float]) -> bool:
        """Cache an embedding."""
        if not self._connected:
            return False

        try:
            text_hash = CacheKeyBuilder.hash_text(text)
            key = CacheKeyBuilder.text_embedding(text_hash)
            data = self._serialize(embedding)
            self._client.setex(
                key,
                self._config.embedding_ttl,
                data,
            )
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    def get_embeddings_batch(
        self,
        texts: List[str],
    ) -> Dict[str, Optional[List[float]]]:
        """Get cached embeddings for multiple texts."""
        if not self._connected:
            return {text: None for text in texts}

        try:
            keys = [
                CacheKeyBuilder.text_embedding(CacheKeyBuilder.hash_text(text))
                for text in texts
            ]
            results = self._client.mget(keys)

            return {
                text: self._deserialize(data) if data else None
                for text, data in zip(texts, results)
            }
        except Exception as e:
            logger.warning(f"Cache batch get error: {e}")
            return {text: None for text in texts}

    def set_embeddings_batch(
        self,
        embeddings: Dict[str, List[float]],
    ) -> bool:
        """Cache multiple embeddings."""
        if not self._connected:
            return False

        try:
            pipeline = self._client.pipeline()
            for text, embedding in embeddings.items():
                text_hash = CacheKeyBuilder.hash_text(text)
                key = CacheKeyBuilder.text_embedding(text_hash)
                data = self._serialize(embedding)
                pipeline.setex(
                    key,
                    self._config.embedding_ttl,
                    data,
                )
            pipeline.execute()
            return True
        except Exception as e:
            logger.warning(f"Cache batch set error: {e}")
            return False

    # Query Result Caching

    def get_query_result(self, question: str) -> Optional[Dict[str, Any]]:
        """Get cached query result."""
        if not self._connected:
            return None

        try:
            query_hash = CacheKeyBuilder.hash_text(question)
            key = CacheKeyBuilder.query_result(query_hash)
            data = self._client.get(key)
            if data:
                return self._deserialize(data)
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
        return None

    def set_query_result(
        self,
        question: str,
        result: Dict[str, Any],
    ) -> bool:
        """Cache a query result."""
        if not self._connected:
            return False

        try:
            query_hash = CacheKeyBuilder.hash_text(question)
            key = CacheKeyBuilder.query_result(query_hash)
            data = self._serialize(result)
            self._client.setex(
                key,
                self._config.query_result_ttl,
                data,
            )
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    # Path Caching

    def get_paths(
        self,
        start_node: str,
        end_node: str,
        max_hops: int,
    ) -> Optional[List[Dict[str, Any]]]:
        """Get cached paths."""
        if not self._connected:
            return None

        try:
            key = CacheKeyBuilder.paths(start_node, end_node, max_hops)
            data = self._client.get(key)
            if data:
                return self._deserialize(data)
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
        return None

    def set_paths(
        self,
        start_node: str,
        end_node: str,
        max_hops: int,
        paths: List[Dict[str, Any]],
    ) -> bool:
        """Cache paths."""
        if not self._connected:
            return False

        try:
            key = CacheKeyBuilder.paths(start_node, end_node, max_hops)
            data = self._serialize(paths)
            self._client.setex(
                key,
                self._config.path_ttl,
                data,
            )
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    # Global Context Caching

    def get_global_context(self, question: str) -> Optional[Dict[str, Any]]:
        """Get cached global context."""
        if not self._connected:
            return None

        try:
            question_hash = CacheKeyBuilder.hash_text(question)
            key = CacheKeyBuilder.global_context(question_hash)
            data = self._client.get(key)
            if data:
                return self._deserialize(data)
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
        return None

    def set_global_context(
        self,
        question: str,
        context: Dict[str, Any],
    ) -> bool:
        """Cache global context."""
        if not self._connected:
            return False

        try:
            question_hash = CacheKeyBuilder.hash_text(question)
            key = CacheKeyBuilder.global_context(question_hash)
            data = self._serialize(context)
            self._client.setex(
                key,
                self._config.global_context_ttl,
                data,
            )
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    # Creative Analysis Caching

    def get_creative_analysis(self, creative_id: str) -> Optional[Dict[str, Any]]:
        """Get cached creative analysis."""
        if not self._connected:
            return None

        try:
            key = CacheKeyBuilder.creative_analysis(creative_id)
            data = self._client.get(key)
            if data:
                return self._deserialize(data)
        except Exception as e:
            logger.warning(f"Cache get error: {e}")
        return None

    def set_creative_analysis(
        self,
        creative_id: str,
        analysis: Dict[str, Any],
        ttl: Optional[int] = None,
    ) -> bool:
        """Cache creative analysis."""
        if not self._connected:
            return False

        try:
            key = CacheKeyBuilder.creative_analysis(creative_id)
            data = self._serialize(analysis)
            # Use longer TTL for analysis (default 7 days)
            self._client.setex(
                key,
                ttl or self._config.community_summary_ttl,
                data,
            )
            return True
        except Exception as e:
            logger.warning(f"Cache set error: {e}")
            return False

    # Utility Methods

    def clear_all(self) -> bool:
        """Clear all MMGraphRAG cache entries."""
        if not self._connected:
            return False

        try:
            pattern = f"{CacheKeyBuilder.PREFIX}:*"
            cursor = 0
            while True:
                cursor, keys = self._client.scan(cursor, match=pattern, count=100)
                if keys:
                    self._client.delete(*keys)
                if cursor == 0:
                    break
            logger.info("Cleared all cache entries")
            return True
        except Exception as e:
            logger.warning(f"Cache clear error: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        if not self._connected:
            return {"connected": False}

        try:
            info = self._client.info("memory")

            # Count keys by type
            patterns = {
                "community_summaries": f"{CacheKeyBuilder.PREFIX}:community:summary:*",
                "embeddings": f"{CacheKeyBuilder.PREFIX}:embedding:*",
                "query_results": f"{CacheKeyBuilder.PREFIX}:query:*",
                "paths": f"{CacheKeyBuilder.PREFIX}:paths:*",
                "global_contexts": f"{CacheKeyBuilder.PREFIX}:global:*",
            }

            counts = {}
            for name, pattern in patterns.items():
                cursor = 0
                count = 0
                while True:
                    cursor, keys = self._client.scan(cursor, match=pattern, count=100)
                    count += len(keys)
                    if cursor == 0:
                        break
                counts[name] = count

            return {
                "connected": True,
                "used_memory": info.get("used_memory_human", "unknown"),
                "key_counts": counts,
            }
        except Exception as e:
            logger.warning(f"Cache stats error: {e}")
            return {"connected": True, "error": str(e)}

    def close(self) -> None:
        """Close Redis connection."""
        if self._client:
            self._client.close()
            self._connected = False


class CachedEmbedder:
    """
    Wrapper around embedder that uses cache.

    This class wraps an existing embedder and adds caching.
    """

    def __init__(
        self,
        embedder: Any,
        cache: RedisCache,
    ):
        self._embedder = embedder
        self._cache = cache

    async def embed(self, text: str) -> List[float]:
        """Embed text with caching."""
        # Check cache first
        cached = self._cache.get_embedding(text)
        if cached is not None:
            return cached

        # Generate embedding
        embedding = await self._embedder.embed(text)

        # Cache the result
        self._cache.set_embedding(text, embedding)

        return embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts with caching."""
        # Check cache for all texts
        cached = self._cache.get_embeddings_batch(texts)

        # Find texts not in cache
        uncached_texts = [text for text, emb in cached.items() if emb is None]

        # Generate embeddings for uncached texts
        if uncached_texts:
            new_embeddings = await self._embedder.embed_batch(uncached_texts)

            # Cache new embeddings
            new_cache = {
                text: emb
                for text, emb in zip(uncached_texts, new_embeddings)
            }
            self._cache.set_embeddings_batch(new_cache)

            # Update cached dict
            for text, emb in new_cache.items():
                cached[text] = emb

        # Return in original order
        return [cached[text] for text in texts]


# Singleton instance
_cache: Optional[RedisCache] = None


def get_cache() -> RedisCache:
    """Get the cache singleton."""
    global _cache
    if _cache is None:
        _cache = RedisCache()
    return _cache
