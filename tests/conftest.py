"""Pytest configuration and fixtures."""

import asyncio
import os
from typing import AsyncGenerator, Generator
from unittest.mock import MagicMock, AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient

# Set test environment before importing app
os.environ["ENVIRONMENT"] = "testing"
os.environ["DEBUG"] = "true"
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["METRICS_ENABLED"] = "false"


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    from src.core.config import Settings

    return Settings(
        app_name="creative-analyzer-test",
        debug=True,
        environment="testing",
        google_api_key="test-api-key",
        postgres_host="localhost",
        postgres_port=5432,
        postgres_user="test_user",
        postgres_password="test_password",
        postgres_db="test_db",
        qdrant_host="localhost",
        qdrant_port=6333,
        redis_host="localhost",
        redis_port=6379,
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="test_password",
        rate_limit_enabled=False,
        metrics_enabled=False,
    )


@pytest.fixture
def mock_neo4j_client():
    """Create a mock Neo4j client."""
    client = MagicMock()
    client.verify_connectivity.return_value = True
    client.run_query.return_value = []
    client.run_write_query.return_value = None
    client.session.return_value.__enter__ = MagicMock()
    client.session.return_value.__exit__ = MagicMock()
    return client


@pytest.fixture
def mock_qdrant_client():
    """Create a mock Qdrant client."""
    client = MagicMock()
    client.ensure_collection = AsyncMock()
    client.search = AsyncMock(return_value=[])
    client.upsert_vector = AsyncMock()
    client.get_collection_info = AsyncMock(return_value={
        "vectors_count": 100,
        "points_count": 100,
        "status": "green",
    })
    return client


@pytest.fixture
def mock_storage_service():
    """Create a mock storage service."""
    service = MagicMock()
    service.upload_file = AsyncMock(return_value=("path/to/file.mp4", "file.mp4"))
    service.download_file = AsyncMock(return_value=b"test data")
    service.delete_file = AsyncMock()
    service.file_exists = AsyncMock(return_value=True)
    return service


@pytest.fixture
def mock_vision_analyzer():
    """Create a mock vision analyzer."""
    from src.models.asset import ExtractedAssets, ExtractedHook, ExtractedEmotion

    analyzer = MagicMock()
    analyzer.analyze_image = AsyncMock(return_value=ExtractedAssets(
        hooks=[
            ExtractedHook(
                description="Attention-grabbing question",
                hook_type="question",
                text_content="Did you know?",
                confidence=0.95,
            )
        ],
        emotions=[
            ExtractedEmotion(
                description="Creates curiosity",
                primary_emotion="anticipation",
                intensity="high",
                confidence=0.9,
            )
        ],
        overall_summary="Test creative summary",
        target_audience="General audience",
        marketing_angle="curiosity",
    ))
    analyzer.analyze_video = AsyncMock(return_value=analyzer.analyze_image.return_value)
    return analyzer


@pytest.fixture
def sample_extracted_assets():
    """Create sample extracted assets for testing."""
    from src.models.asset import (
        ExtractedAssets,
        ExtractedHook,
        ExtractedSpeaker,
        ExtractedObject,
        ExtractedEmotion,
        ExtractedCTA,
        ExtractedScenario,
        ExtractedContext,
    )

    return ExtractedAssets(
        hooks=[
            ExtractedHook(
                description="Bold statement about product benefits",
                hook_type="benefit",
                text_content="Transform your life today!",
                timestamp_start=0.0,
                timestamp_end=3.0,
                confidence=0.95,
            ),
        ],
        speakers=[
            ExtractedSpeaker(
                description="Professional presenter in studio setting",
                gender="female",
                age_range="25-35",
                role="presenter",
                confidence=0.9,
            ),
        ],
        objects=[
            ExtractedObject(
                description="Product packaging shown prominently",
                object_type="product",
                brand="TestBrand",
                confidence=0.85,
            ),
        ],
        scenarios=[
            ExtractedScenario(
                description="Product demonstration in home setting",
                setting="home",
                narrative_type="demonstration",
                confidence=0.9,
            ),
        ],
        contexts=[
            ExtractedContext(
                description="Bright, modern living room",
                location_type="indoor",
                mood="uplifting",
                lighting="natural",
                confidence=0.85,
            ),
        ],
        ctas=[
            ExtractedCTA(
                description="End screen with discount code",
                text_content="Use code SAVE20",
                cta_type="end_card",
                urgency_level="medium",
                confidence=0.95,
            ),
        ],
        emotions=[
            ExtractedEmotion(
                description="Creates excitement about transformation",
                primary_emotion="joy",
                intensity="high",
                confidence=0.9,
            ),
        ],
        overall_summary="Product demonstration showing transformation benefits",
        target_audience="Health-conscious consumers aged 25-45",
        marketing_angle="problem-solution",
    )


@pytest.fixture
def app_client():
    """Create a test client for the FastAPI app."""
    # Patch dependencies before importing app
    with patch("src.db.neo4j.get_neo4j_client") as mock_neo4j, \
         patch("src.db.qdrant.get_qdrant_client") as mock_qdrant, \
         patch("src.services.graph_builder.get_graph_builder") as mock_builder:

        # Configure mocks
        mock_neo4j.return_value.verify_connectivity.return_value = False
        mock_qdrant.return_value.ensure_collection = AsyncMock()
        mock_builder.return_value.initialize = AsyncMock()

        from src.api.main import app
        with TestClient(app) as client:
            yield client


@pytest.fixture
async def async_app_client():
    """Create an async test client for the FastAPI app."""
    with patch("src.db.neo4j.get_neo4j_client") as mock_neo4j, \
         patch("src.db.qdrant.get_qdrant_client") as mock_qdrant, \
         patch("src.services.graph_builder.get_graph_builder") as mock_builder:

        mock_neo4j.return_value.verify_connectivity.return_value = False
        mock_qdrant.return_value.ensure_collection = AsyncMock()
        mock_builder.return_value.initialize = AsyncMock()

        from src.api.main import app
        async with AsyncClient(app=app, base_url="http://test") as client:
            yield client
