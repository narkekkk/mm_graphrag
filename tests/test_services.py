"""Tests for core services."""

import pytest
from unittest.mock import patch, MagicMock, AsyncMock


class TestVisionAnalyzer:
    """Tests for the vision analyzer service."""

    @pytest.fixture
    def mock_genai(self):
        """Mock Google Generative AI."""
        with patch("src.services.vision_analyzer.genai") as mock:
            mock.GenerativeModel.return_value.generate_content.return_value.text = """
            {
                "hooks": [{"description": "Test hook", "hook_type": "question", "confidence": 0.9}],
                "speakers": [],
                "objects": [],
                "scenarios": [],
                "contexts": [],
                "ctas": [],
                "emotions": [],
                "overall_summary": "Test summary",
                "target_audience": "General",
                "marketing_angle": "curiosity"
            }
            """
            yield mock

    @pytest.mark.asyncio
    async def test_analyze_image_returns_extracted_assets(self, mock_genai):
        """Test that analyze_image returns ExtractedAssets."""
        from src.services.vision_analyzer import VisionAnalyzer

        analyzer = VisionAnalyzer()
        result = await analyzer.analyze_image(b"fake image data", "image/jpeg")

        assert result is not None
        assert result.overall_summary == "Test summary"
        assert len(result.hooks) == 1
        assert result.hooks[0].hook_type == "question"

    @pytest.mark.asyncio
    async def test_analyze_image_handles_invalid_json(self, mock_genai):
        """Test graceful handling of invalid JSON response."""
        mock_genai.GenerativeModel.return_value.generate_content.return_value.text = "not valid json"

        from src.services.vision_analyzer import VisionAnalyzer

        analyzer = VisionAnalyzer()
        result = await analyzer.analyze_image(b"fake image data", "image/jpeg")

        # Should return empty result instead of crashing
        assert result is not None
        assert "Failed to parse" in result.overall_summary


class TestNormalizer:
    """Tests for the tag normalizer service."""

    @pytest.fixture
    def mock_taxonomy_files(self, tmp_path):
        """Create mock taxonomy files."""
        taxonomy_dir = tmp_path / "taxonomy"
        taxonomy_dir.mkdir()

        hooks_yaml = taxonomy_dir / "hooks.yaml"
        hooks_yaml.write_text("""
tags:
  - id: HOOK_QUESTION_DIRECT
    display_name: Direct Question
    aliases: [question, asking]
    description: Opens with a direct question
  - id: HOOK_BENEFIT_TRANSFORMATION
    display_name: Transformation Benefit
    aliases: [benefit, transform]
    description: Highlights transformation
""")

        return str(taxonomy_dir)

    def test_taxonomy_loader_loads_files(self, mock_taxonomy_files):
        """Test taxonomy loader successfully loads YAML files."""
        from src.services.normalizer import TaxonomyLoader
        from src.models.taxonomy import TaxonomyCategory

        loader = TaxonomyLoader(taxonomy_dir=mock_taxonomy_files)
        taxonomy = loader.load()

        assert taxonomy is not None
        # Check if hooks category has tags
        hook_tags = taxonomy.get_tag_ids_for_category(TaxonomyCategory.HOOKS)
        assert "HOOK_QUESTION_DIRECT" in hook_tags

    def test_taxonomy_loader_finds_tag_by_alias(self, mock_taxonomy_files):
        """Test finding tag by alias."""
        from src.services.normalizer import TaxonomyLoader
        from src.models.taxonomy import TaxonomyCategory

        loader = TaxonomyLoader(taxonomy_dir=mock_taxonomy_files)
        loader.load()

        tag = loader.find_tag(TaxonomyCategory.HOOKS, "question")
        assert tag is not None
        assert tag.id == "HOOK_QUESTION_DIRECT"


class TestGraphBuilder:
    """Tests for the graph builder service."""

    @pytest.fixture
    def mock_neo4j(self):
        """Mock Neo4j client."""
        with patch("src.services.graph_builder.get_neo4j_client") as mock:
            client = MagicMock()
            client.create_creative_node = MagicMock()
            client.create_hook_node = MagicMock()
            client.create_speaker_node = MagicMock()
            client.create_object_node = MagicMock()
            client.create_emotion_node = MagicMock()
            client.create_cta_node = MagicMock()
            client.create_scenario_node = MagicMock()
            client.create_context_node = MagicMock()
            client.create_competitor_node = MagicMock()
            client.link_hook_to_emotion = MagicMock()
            client.link_speaker_to_object = MagicMock()
            mock.return_value = client
            yield client

    @pytest.mark.asyncio
    async def test_build_creative_graph(self, mock_neo4j, sample_extracted_assets):
        """Test building a creative graph."""
        from src.services.graph_builder import GraphBuilder

        builder = GraphBuilder()
        stats = await builder.build_creative_graph(
            creative_id="test-uuid",
            file_name="test.mp4",
            media_type="video",
            source="test",
            extracted=sample_extracted_assets,
        )

        assert stats["creative"] == 1
        assert stats["hooks"] == 1
        assert stats["speakers"] == 1
        assert stats["objects"] == 1
        assert stats["emotions"] == 1
        assert stats["ctas"] == 1
        assert stats["scenarios"] == 1
        assert stats["contexts"] == 1

        # Verify Neo4j methods were called
        mock_neo4j.create_creative_node.assert_called_once()
        mock_neo4j.create_hook_node.assert_called_once()


class TestEmbedder:
    """Tests for the embedding service."""

    @pytest.fixture
    def mock_genai_embed(self):
        """Mock Google Generative AI embedding."""
        with patch("src.services.embedder.genai") as mock:
            mock.embed_content.return_value = {"embedding": [0.1] * 768}
            yield mock

    @pytest.mark.asyncio
    async def test_embed_text(self, mock_genai_embed):
        """Test embedding text returns correct dimensions."""
        from src.services.embedder import EmbeddingService

        service = EmbeddingService()
        embedding = await service.embed_text("test text")

        assert embedding is not None
        assert len(embedding) == 768


class TestRateLimiter:
    """Tests for the rate limiter middleware."""

    def test_rate_limiter_allows_requests_within_limit(self):
        """Test rate limiter allows requests within limit."""
        from src.api.middleware.rate_limiter import RateLimitMiddleware
        from unittest.mock import MagicMock

        app = MagicMock()
        middleware = RateLimitMiddleware(
            app=app,
            requests_per_window=10,
            window_seconds=60,
            burst_allowance=5,
            enabled=True,
        )

        # Check rate limit for same key multiple times
        key = "test_key"
        for i in range(10):
            allowed, remaining, _ = middleware._check_rate_limit_memory(key)
            assert allowed, f"Request {i+1} should be allowed"

    def test_rate_limiter_blocks_excessive_requests(self):
        """Test rate limiter blocks requests over limit."""
        from src.api.middleware.rate_limiter import RateLimitMiddleware
        from unittest.mock import MagicMock

        app = MagicMock()
        middleware = RateLimitMiddleware(
            app=app,
            requests_per_window=5,
            window_seconds=60,
            burst_allowance=0,
            enabled=True,
        )

        key = "test_key_2"
        # Make requests up to limit
        for i in range(5):
            allowed, _, _ = middleware._check_rate_limit_memory(key)
            assert allowed

        # Next request should be blocked
        allowed, _, _ = middleware._check_rate_limit_memory(key)
        assert not allowed


class TestCache:
    """Tests for the cache service."""

    @pytest.fixture
    def mock_redis(self):
        """Mock Redis client."""
        with patch("src.services.cache.redis") as mock:
            client = MagicMock()
            client.get = MagicMock(return_value=None)
            client.set = MagicMock()
            client.delete = MagicMock()
            mock.Redis.return_value = client
            yield client

    def test_cache_get_miss(self, mock_redis):
        """Test cache miss returns None."""
        from src.services.cache import RedisCache

        cache = RedisCache()
        result = cache.get("nonexistent_key")
        assert result is None

    def test_cache_set_and_get(self, mock_redis):
        """Test cache set and get."""
        import json
        from src.services.cache import RedisCache

        cache = RedisCache()

        # Set up mock to return cached value
        test_value = {"key": "value"}
        mock_redis.get.return_value = json.dumps(test_value)

        result = cache.get("test_key")
        assert result == test_value
