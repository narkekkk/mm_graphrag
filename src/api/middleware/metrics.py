"""Prometheus metrics middleware for monitoring and observability."""

import time
from typing import Callable, Optional

from fastapi import FastAPI, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.routing import Match
from starlette.types import ASGIApp
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()

# Prometheus metrics - lazy import to make prometheus_client optional
_metrics_initialized = False
_REQUEST_COUNT = None
_REQUEST_LATENCY = None
_REQUEST_IN_PROGRESS = None
_CREATIVE_PROCESSING_COUNT = None
_CREATIVE_PROCESSING_DURATION = None
_GRAPH_QUERY_COUNT = None
_GRAPH_QUERY_LATENCY = None
_EMBEDDING_COUNT = None
_CACHE_HIT_COUNT = None
_ERROR_COUNT = None


def setup_metrics(app: FastAPI) -> bool:
    """
    Initialize Prometheus metrics.

    Returns True if metrics were set up successfully.
    """
    global _metrics_initialized
    global _REQUEST_COUNT, _REQUEST_LATENCY, _REQUEST_IN_PROGRESS
    global _CREATIVE_PROCESSING_COUNT, _CREATIVE_PROCESSING_DURATION
    global _GRAPH_QUERY_COUNT, _GRAPH_QUERY_LATENCY
    global _EMBEDDING_COUNT, _CACHE_HIT_COUNT, _ERROR_COUNT

    if _metrics_initialized:
        return True

    try:
        from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

        # HTTP Request metrics
        _REQUEST_COUNT = Counter(
            "http_requests_total",
            "Total HTTP requests",
            ["method", "endpoint", "status_code"],
        )

        _REQUEST_LATENCY = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency in seconds",
            ["method", "endpoint"],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
        )

        _REQUEST_IN_PROGRESS = Gauge(
            "http_requests_in_progress",
            "Number of HTTP requests in progress",
            ["method", "endpoint"],
        )

        # Creative processing metrics
        _CREATIVE_PROCESSING_COUNT = Counter(
            "creative_processing_total",
            "Total creatives processed",
            ["media_type", "status"],
        )

        _CREATIVE_PROCESSING_DURATION = Histogram(
            "creative_processing_duration_seconds",
            "Creative processing duration in seconds",
            ["media_type"],
            buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0],
        )

        # Graph query metrics
        _GRAPH_QUERY_COUNT = Counter(
            "graph_query_total",
            "Total graph queries",
            ["pipeline", "success"],
        )

        _GRAPH_QUERY_LATENCY = Histogram(
            "graph_query_duration_seconds",
            "Graph query duration in seconds",
            ["pipeline"],
            buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
        )

        # Embedding metrics
        _EMBEDDING_COUNT = Counter(
            "embedding_operations_total",
            "Total embedding operations",
            ["operation"],
        )

        # Cache metrics
        _CACHE_HIT_COUNT = Counter(
            "cache_operations_total",
            "Cache operations",
            ["operation", "result"],
        )

        # Error metrics
        _ERROR_COUNT = Counter(
            "application_errors_total",
            "Total application errors",
            ["error_type", "component"],
        )

        # Add metrics endpoint
        @app.get("/metrics", include_in_schema=False)
        async def metrics():
            """Prometheus metrics endpoint."""
            return Response(
                content=generate_latest(),
                media_type=CONTENT_TYPE_LATEST,
            )

        _metrics_initialized = True
        logger.info("Prometheus metrics initialized")
        return True

    except ImportError:
        logger.warning("prometheus_client not installed, metrics disabled")
        return False
    except Exception as e:
        logger.error(f"Failed to initialize metrics: {e}")
        return False


class MetricsMiddleware(BaseHTTPMiddleware):
    """Middleware for collecting HTTP request metrics."""

    def __init__(
        self,
        app: ASGIApp,
        enabled: bool = True,
        exclude_paths: Optional[list] = None,
    ):
        super().__init__(app)
        self.enabled = enabled and _metrics_initialized
        self.exclude_paths = exclude_paths or ["/metrics", "/health"]

    def _get_route_template(self, request: Request) -> str:
        """Get the route template for the request (with path parameters)."""
        # Try to match against app routes to get template
        app = request.app
        for route in app.routes:
            match, scope = route.matches(request.scope)
            if match == Match.FULL:
                return route.path
        return request.url.path

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and collect metrics."""
        if not self.enabled:
            return await call_next(request)

        # Skip excluded paths
        if any(request.url.path.startswith(path) for path in self.exclude_paths):
            return await call_next(request)

        # Get route template for better metric grouping
        endpoint = self._get_route_template(request)
        method = request.method

        # Track in-progress requests
        if _REQUEST_IN_PROGRESS:
            _REQUEST_IN_PROGRESS.labels(method=method, endpoint=endpoint).inc()

        start_time = time.time()

        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as e:
            status_code = 500
            if _ERROR_COUNT:
                _ERROR_COUNT.labels(
                    error_type=type(e).__name__,
                    component="http",
                ).inc()
            raise
        finally:
            # Record request duration
            duration = time.time() - start_time

            if _REQUEST_LATENCY:
                _REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(duration)

            if _REQUEST_COUNT:
                _REQUEST_COUNT.labels(
                    method=method,
                    endpoint=endpoint,
                    status_code=str(status_code),
                ).inc()

            if _REQUEST_IN_PROGRESS:
                _REQUEST_IN_PROGRESS.labels(method=method, endpoint=endpoint).dec()

        return response


# Helper functions for recording custom metrics


def record_creative_processing(media_type: str, status: str, duration: Optional[float] = None):
    """Record creative processing metrics."""
    if _CREATIVE_PROCESSING_COUNT:
        _CREATIVE_PROCESSING_COUNT.labels(media_type=media_type, status=status).inc()

    if duration is not None and _CREATIVE_PROCESSING_DURATION:
        _CREATIVE_PROCESSING_DURATION.labels(media_type=media_type).observe(duration)


def record_graph_query(pipeline: str, success: bool, duration: float):
    """Record graph query metrics."""
    if _GRAPH_QUERY_COUNT:
        _GRAPH_QUERY_COUNT.labels(pipeline=pipeline, success=str(success).lower()).inc()

    if _GRAPH_QUERY_LATENCY:
        _GRAPH_QUERY_LATENCY.labels(pipeline=pipeline).observe(duration)


def record_embedding_operation(operation: str):
    """Record embedding operation."""
    if _EMBEDDING_COUNT:
        _EMBEDDING_COUNT.labels(operation=operation).inc()


def record_cache_operation(operation: str, hit: bool):
    """Record cache operation."""
    if _CACHE_HIT_COUNT:
        _CACHE_HIT_COUNT.labels(
            operation=operation,
            result="hit" if hit else "miss",
        ).inc()


def record_error(error_type: str, component: str):
    """Record an error."""
    if _ERROR_COUNT:
        _ERROR_COUNT.labels(error_type=error_type, component=component).inc()
