"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import AsyncGenerator, Dict, Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import structlog

from src.core.config import get_settings
from src.db.qdrant import get_qdrant_client
from src.db.neo4j import get_neo4j_client
from src.services.graph_builder import get_graph_builder
from src.api.routes import upload, search, analytics, competitors, graph, pipeline_compare, explain
from src.api.middleware.rate_limiter import RateLimitMiddleware
from src.api.middleware.metrics import MetricsMiddleware, setup_metrics

settings = get_settings()
logger = structlog.get_logger()

# Track service health status
_service_health: Dict[str, Dict[str, Any]] = {
    "postgres": {"status": "unknown", "last_check": None},
    "neo4j": {"status": "unknown", "last_check": None},
    "qdrant": {"status": "unknown", "last_check": None},
    "redis": {"status": "unknown", "last_check": None},
    "minio": {"status": "unknown", "last_check": None},
}


async def check_postgres_health() -> bool:
    """Check PostgreSQL connectivity."""
    try:
        from src.db.postgres import async_engine
        from sqlalchemy import text

        async with async_engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        _service_health["postgres"] = {"status": "healthy", "last_check": datetime.utcnow().isoformat()}
        return True
    except Exception as e:
        _service_health["postgres"] = {"status": "unhealthy", "error": str(e), "last_check": datetime.utcnow().isoformat()}
        return False


async def check_neo4j_health() -> bool:
    """Check Neo4j connectivity."""
    try:
        neo4j = get_neo4j_client()
        if neo4j.verify_connectivity():
            _service_health["neo4j"] = {"status": "healthy", "last_check": datetime.utcnow().isoformat()}
            return True
        else:
            _service_health["neo4j"] = {"status": "unhealthy", "error": "Connection failed", "last_check": datetime.utcnow().isoformat()}
            return False
    except Exception as e:
        _service_health["neo4j"] = {"status": "unhealthy", "error": str(e), "last_check": datetime.utcnow().isoformat()}
        return False


async def check_qdrant_health() -> bool:
    """Check Qdrant connectivity."""
    try:
        qdrant = get_qdrant_client()
        info = await qdrant.get_collection_info()
        # Handle both dict and CollectionInfo object
        points_count = info.points_count if hasattr(info, 'points_count') else info.get("points_count", 0)
        _service_health["qdrant"] = {
            "status": "healthy",
            "points_count": points_count,
            "last_check": datetime.utcnow().isoformat(),
        }
        return True
    except Exception as e:
        _service_health["qdrant"] = {"status": "unhealthy", "error": str(e), "last_check": datetime.utcnow().isoformat()}
        return False


async def check_redis_health() -> bool:
    """Check Redis connectivity."""
    try:
        import redis.asyncio as aioredis
        client = aioredis.from_url(settings.redis_url, decode_responses=True)
        await client.ping()
        await client.close()
        _service_health["redis"] = {"status": "healthy", "last_check": datetime.utcnow().isoformat()}
        return True
    except Exception as e:
        _service_health["redis"] = {"status": "unhealthy", "error": str(e), "last_check": datetime.utcnow().isoformat()}
        return False


async def check_minio_health() -> bool:
    """Check MinIO/S3 connectivity."""
    try:
        from src.services.storage import get_storage_service
        storage = get_storage_service()
        # Check bucket exists
        storage._client.head_bucket(Bucket=storage._bucket)
        _service_health["minio"] = {"status": "healthy", "last_check": datetime.utcnow().isoformat()}
        return True
    except Exception as e:
        _service_health["minio"] = {"status": "unhealthy", "error": str(e), "last_check": datetime.utcnow().isoformat()}
        return False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for startup and shutdown."""
    # Startup
    logger.info("Starting Creative Analyzer API...")
    logger.info(f"Environment: {settings.environment}")

    # Initialize metrics if enabled
    if settings.metrics_enabled:
        setup_metrics(app)
        logger.info("Prometheus metrics enabled")

    # Initialize Qdrant collection
    try:
        qdrant = get_qdrant_client()
        await qdrant.ensure_all_collections()
        logger.info("Qdrant collections initialized (legacy + MMKG + community)")
        _service_health["qdrant"]["status"] = "healthy"
    except Exception as e:
        logger.warning(f"Qdrant initialization failed: {e}")
        _service_health["qdrant"] = {"status": "unhealthy", "error": str(e)}

    # Initialize Neo4j graph schema
    try:
        neo4j = get_neo4j_client()
        if neo4j.verify_connectivity():
            graph_builder = get_graph_builder()
            await graph_builder.initialize()
            logger.info("Neo4j graph schema initialized")
            _service_health["neo4j"]["status"] = "healthy"
        else:
            logger.warning("Neo4j not available - graph features disabled")
            _service_health["neo4j"] = {"status": "unavailable"}
    except Exception as e:
        logger.warning(f"Neo4j initialization failed: {e} - graph features disabled")
        _service_health["neo4j"] = {"status": "unhealthy", "error": str(e)}

    # Check other services
    await check_postgres_health()
    await check_redis_health()
    await check_minio_health()

    yield

    # Shutdown
    logger.info("Shutting down Creative Analyzer API...")


app = FastAPI(
    title="Creative Analyzer API",
    description="API for analyzing competitor creatives using AI with MMGraphRAG",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.debug or settings.environment != "production" else None,
    redoc_url="/redoc" if settings.debug or settings.environment != "production" else None,
)

# CORS middleware - use environment-configured origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods.split(","),
    allow_headers=settings.cors_allow_headers.split(",") if settings.cors_allow_headers != "*" else ["*"],
)

# Rate limiting middleware
if settings.rate_limit_enabled:
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_window=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window,
        burst_allowance=settings.rate_limit_burst,
        enabled=settings.rate_limit_enabled,
    )
    logger.info(
        f"Rate limiting enabled: {settings.rate_limit_requests} requests/{settings.rate_limit_window}s"
    )

# Metrics middleware
if settings.metrics_enabled:
    app.add_middleware(MetricsMiddleware, enabled=True)

# Include routers
app.include_router(upload.router, prefix="/api/v1", tags=["Upload"])
app.include_router(search.router, prefix="/api/v1", tags=["Search"])
app.include_router(analytics.router, prefix="/api/v1", tags=["Analytics"])
app.include_router(competitors.router, prefix="/api/v1", tags=["Competitors"])
app.include_router(graph.router, prefix="/api/v1", tags=["GraphRAG"])
app.include_router(pipeline_compare.router, prefix="/api/v1", tags=["Pipeline Comparison"])
app.include_router(explain.router, prefix="/api/v1", tags=["Explainability"])


@app.get("/health")
async def health_check():
    """
    Basic health check endpoint.

    Returns 200 if the API is running.
    """
    return {
        "status": "healthy",
        "service": settings.app_name,
        "environment": settings.environment,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/health/live")
async def liveness_check():
    """
    Kubernetes liveness probe endpoint.

    Returns 200 if the API process is alive.
    """
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness_check():
    """
    Kubernetes readiness probe endpoint.

    Returns 200 if all critical services are healthy.
    Returns 503 if any critical service is unhealthy.
    """
    # Check all services
    checks = {
        "postgres": await check_postgres_health(),
        "qdrant": await check_qdrant_health(),
        "redis": await check_redis_health(),
    }

    # Neo4j and MinIO are optional
    await check_neo4j_health()
    await check_minio_health()

    all_healthy = all(checks.values())

    response = {
        "status": "ready" if all_healthy else "not_ready",
        "checks": {
            name: "pass" if healthy else "fail"
            for name, healthy in checks.items()
        },
        "timestamp": datetime.utcnow().isoformat(),
    }

    if not all_healthy:
        from fastapi.responses import JSONResponse
        return JSONResponse(content=response, status_code=503)

    return response


@app.get("/health/detailed")
async def detailed_health_check():
    """
    Detailed health check with all service statuses.

    Includes connection details and error messages.
    """
    # Refresh all health checks
    await check_postgres_health()
    await check_neo4j_health()
    await check_qdrant_health()
    await check_redis_health()
    await check_minio_health()

    # Calculate overall status
    critical_services = ["postgres", "qdrant", "redis"]
    critical_healthy = all(
        _service_health.get(svc, {}).get("status") == "healthy"
        for svc in critical_services
    )

    return {
        "status": "healthy" if critical_healthy else "degraded",
        "service": settings.app_name,
        "version": "1.0.0",
        "environment": settings.environment,
        "services": _service_health,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Creative Analyzer API",
        "version": "1.0.0",
        "description": "AI-powered creative analysis using MMGraphRAG",
        "docs": "/docs",
        "health": "/health",
        "health_detailed": "/health/detailed",
        "metrics": "/metrics" if settings.metrics_enabled else None,
    }
