"""Rate limiting middleware using Redis for distributed rate limiting."""

import time
from typing import Callable, Optional
import hashlib

from fastapi import Request, Response, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Rate limiting middleware using sliding window algorithm.

    Supports both in-memory (single instance) and Redis (distributed) backends.
    """

    def __init__(
        self,
        app: ASGIApp,
        requests_per_window: int = 100,
        window_seconds: int = 60,
        burst_allowance: int = 20,
        enabled: bool = True,
        exclude_paths: Optional[list] = None,
    ):
        super().__init__(app)
        self.requests_per_window = requests_per_window
        self.window_seconds = window_seconds
        self.burst_allowance = burst_allowance
        self.enabled = enabled
        self.exclude_paths = exclude_paths or ["/health", "/metrics", "/docs", "/openapi.json"]

        # In-memory storage for rate limiting (use Redis for production)
        self._request_counts: dict = {}
        self._redis_client = None

        # Try to connect to Redis for distributed rate limiting
        self._init_redis()

    def _init_redis(self):
        """Initialize Redis connection for distributed rate limiting."""
        try:
            import redis
            self._redis_client = redis.Redis(
                host=settings.redis_host,
                port=settings.redis_port,
                db=3,  # Use separate DB for rate limiting
                decode_responses=True,
                socket_connect_timeout=2,
            )
            # Test connection
            self._redis_client.ping()
            logger.info("Rate limiter using Redis backend")
        except Exception as e:
            logger.warning(f"Redis not available for rate limiting, using in-memory: {e}")
            self._redis_client = None

    def _get_client_key(self, request: Request) -> str:
        """Generate a unique key for the client."""
        # Use X-Forwarded-For if behind proxy, otherwise use client host
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()
        else:
            client_ip = request.client.host if request.client else "unknown"

        # Include API key if present for more granular limiting
        api_key = request.headers.get("X-API-Key", "")

        # Create hash of client identifier
        identifier = f"{client_ip}:{api_key}"
        return f"rate_limit:{hashlib.md5(identifier.encode()).hexdigest()}"

    def _check_rate_limit_redis(self, key: str) -> tuple[bool, int, int]:
        """
        Check rate limit using Redis sliding window.

        Returns:
            (allowed, remaining, reset_time)
        """
        now = time.time()
        window_start = now - self.window_seconds

        pipe = self._redis_client.pipeline()

        # Remove old entries
        pipe.zremrangebyscore(key, 0, window_start)

        # Count current requests
        pipe.zcard(key)

        # Add current request
        pipe.zadd(key, {str(now): now})

        # Set expiry
        pipe.expire(key, self.window_seconds)

        results = pipe.execute()
        current_count = results[1]

        # Calculate remaining with burst allowance
        total_limit = self.requests_per_window + self.burst_allowance
        remaining = max(0, total_limit - current_count - 1)
        reset_time = int(now + self.window_seconds)

        allowed = current_count < total_limit

        return allowed, remaining, reset_time

    def _check_rate_limit_memory(self, key: str) -> tuple[bool, int, int]:
        """
        Check rate limit using in-memory sliding window.

        Returns:
            (allowed, remaining, reset_time)
        """
        now = time.time()
        window_start = now - self.window_seconds

        # Get or create request list for this key
        if key not in self._request_counts:
            self._request_counts[key] = []

        # Remove old entries
        self._request_counts[key] = [
            ts for ts in self._request_counts[key] if ts > window_start
        ]

        current_count = len(self._request_counts[key])
        total_limit = self.requests_per_window + self.burst_allowance

        if current_count < total_limit:
            self._request_counts[key].append(now)
            remaining = total_limit - current_count - 1
            allowed = True
        else:
            remaining = 0
            allowed = False

        reset_time = int(now + self.window_seconds)

        # Cleanup old keys periodically
        if len(self._request_counts) > 10000:
            self._cleanup_memory()

        return allowed, remaining, reset_time

    def _cleanup_memory(self):
        """Clean up old entries from in-memory storage."""
        now = time.time()
        window_start = now - self.window_seconds

        keys_to_remove = []
        for key, timestamps in self._request_counts.items():
            # Filter old timestamps
            self._request_counts[key] = [ts for ts in timestamps if ts > window_start]
            if not self._request_counts[key]:
                keys_to_remove.append(key)

        for key in keys_to_remove:
            del self._request_counts[key]

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request with rate limiting."""
        # Skip if disabled
        if not self.enabled:
            return await call_next(request)

        # Skip excluded paths
        if any(request.url.path.startswith(path) for path in self.exclude_paths):
            return await call_next(request)

        # Get client key
        client_key = self._get_client_key(request)

        # Check rate limit
        try:
            if self._redis_client:
                allowed, remaining, reset_time = self._check_rate_limit_redis(client_key)
            else:
                allowed, remaining, reset_time = self._check_rate_limit_memory(client_key)
        except Exception as e:
            logger.error(f"Rate limit check failed: {e}")
            # Allow request on error to avoid blocking legitimate traffic
            return await call_next(request)

        # Add rate limit headers
        headers = {
            "X-RateLimit-Limit": str(self.requests_per_window),
            "X-RateLimit-Remaining": str(remaining),
            "X-RateLimit-Reset": str(reset_time),
        }

        if not allowed:
            logger.warning(
                "Rate limit exceeded",
                client_key=client_key,
                path=request.url.path,
            )
            return Response(
                content='{"detail": "Rate limit exceeded. Please try again later."}',
                status_code=429,
                headers={
                    **headers,
                    "Content-Type": "application/json",
                    "Retry-After": str(self.window_seconds),
                },
            )

        # Process request
        response = await call_next(request)

        # Add rate limit headers to response
        for key, value in headers.items():
            response.headers[key] = value

        return response
