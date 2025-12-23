"""Tests for Pydantic models."""

import pytest
from pydantic import ValidationError


class TestExtractedAssets:
    """Tests for ExtractedAssets model."""

    def test_extracted_assets_with_all_fields(self, sample_extracted_assets):
        """Test ExtractedAssets with all fields populated."""
        assert sample_extracted_assets.overall_summary is not None
        assert len(sample_extracted_assets.hooks) == 1
        assert len(sample_extracted_assets.speakers) == 1
        assert len(sample_extracted_assets.objects) == 1
        assert len(sample_extracted_assets.emotions) == 1
        assert len(sample_extracted_assets.ctas) == 1
        assert len(sample_extracted_assets.scenarios) == 1
        assert len(sample_extracted_assets.contexts) == 1

    def test_extracted_assets_get_all_assets(self, sample_extracted_assets):
        """Test get_all_assets returns all asset tuples."""
        all_assets = sample_extracted_assets.get_all_assets()

        assert len(all_assets) == 7  # One of each type

        # Check types
        from src.models.asset import AssetType
        asset_types = [asset_type for asset_type, _ in all_assets]

        assert AssetType.HOOK in asset_types
        assert AssetType.SPEAKER in asset_types
        assert AssetType.OBJECT in asset_types
        assert AssetType.EMOTION in asset_types
        assert AssetType.CTA in asset_types
        assert AssetType.SCENARIO in asset_types
        assert AssetType.CONTEXT in asset_types

    def test_extracted_assets_empty(self):
        """Test ExtractedAssets with minimal fields."""
        from src.models.asset import ExtractedAssets

        assets = ExtractedAssets(
            overall_summary="Minimal test",
        )

        assert assets.overall_summary == "Minimal test"
        assert len(assets.hooks) == 0
        assert len(assets.speakers) == 0
        assert len(assets.get_all_assets()) == 0


class TestExtractedHook:
    """Tests for ExtractedHook model."""

    def test_extracted_hook_valid(self):
        """Test valid ExtractedHook creation."""
        from src.models.asset import ExtractedHook

        hook = ExtractedHook(
            description="Attention-grabbing question",
            hook_type="question",
            text_content="Did you know?",
            timestamp_start=0.0,
            timestamp_end=3.0,
            confidence=0.95,
        )

        assert hook.description == "Attention-grabbing question"
        assert hook.hook_type == "question"
        assert hook.confidence == 0.95

    def test_extracted_hook_confidence_bounds(self):
        """Test confidence must be between 0 and 1."""
        from src.models.asset import ExtractedHook

        # Valid confidence
        hook = ExtractedHook(
            description="Test",
            hook_type="question",
            confidence=0.5,
        )
        assert hook.confidence == 0.5

        # Invalid confidence > 1
        with pytest.raises(ValidationError):
            ExtractedHook(
                description="Test",
                hook_type="question",
                confidence=1.5,
            )

        # Invalid confidence < 0
        with pytest.raises(ValidationError):
            ExtractedHook(
                description="Test",
                hook_type="question",
                confidence=-0.1,
            )


class TestExtractedSpeaker:
    """Tests for ExtractedSpeaker model."""

    def test_extracted_speaker_with_demographics(self):
        """Test ExtractedSpeaker with demographic info."""
        from src.models.asset import ExtractedSpeaker

        speaker = ExtractedSpeaker(
            description="Professional woman in business attire",
            gender="female",
            age_range="30-40",
            role="presenter",
            appearance="Confident expression",
            confidence=0.9,
        )

        assert speaker.gender == "female"
        assert speaker.age_range == "30-40"
        assert speaker.role == "presenter"


class TestExtractedEmotion:
    """Tests for ExtractedEmotion model."""

    def test_extracted_emotion_with_secondary(self):
        """Test ExtractedEmotion with secondary emotions."""
        from src.models.asset import ExtractedEmotion

        emotion = ExtractedEmotion(
            description="Creates excitement and anticipation",
            primary_emotion="joy",
            secondary_emotions=["anticipation", "trust"],
            intensity="high",
            target_feeling="Excited to try the product",
            confidence=0.85,
        )

        assert emotion.primary_emotion == "joy"
        assert len(emotion.secondary_emotions) == 2
        assert "anticipation" in emotion.secondary_emotions


class TestAssetCreate:
    """Tests for AssetCreate schema."""

    def test_asset_create_valid(self):
        """Test valid AssetCreate."""
        from src.models.asset import AssetCreate, AssetType
        from uuid import uuid4

        asset = AssetCreate(
            creative_id=uuid4(),
            asset_type=AssetType.HOOK,
            raw_description="Test description",
            normalized_tags=["TAG1", "TAG2"],
            confidence=0.9,
        )

        assert asset.asset_type == AssetType.HOOK
        assert len(asset.normalized_tags) == 2

    def test_asset_create_empty_description_fails(self):
        """Test AssetCreate fails with empty description."""
        from src.models.asset import AssetCreate, AssetType
        from uuid import uuid4

        with pytest.raises(ValidationError):
            AssetCreate(
                creative_id=uuid4(),
                asset_type=AssetType.HOOK,
                raw_description="",  # Empty string should fail
            )


class TestConfigSettings:
    """Tests for configuration settings."""

    def test_cors_origins_list_single(self):
        """Test CORS origins list with single origin."""
        from src.core.config import Settings

        settings = Settings(cors_origins="http://localhost:3000")
        assert settings.cors_origins_list == ["http://localhost:3000"]

    def test_cors_origins_list_multiple(self):
        """Test CORS origins list with multiple origins."""
        from src.core.config import Settings

        settings = Settings(
            cors_origins="http://localhost:3000,http://localhost:8080,https://example.com"
        )
        assert len(settings.cors_origins_list) == 3
        assert "http://localhost:3000" in settings.cors_origins_list
        assert "https://example.com" in settings.cors_origins_list

    def test_cors_origins_list_wildcard(self):
        """Test CORS origins list with wildcard."""
        from src.core.config import Settings

        settings = Settings(cors_origins="*")
        assert settings.cors_origins_list == ["*"]

    def test_postgres_url_formation(self):
        """Test PostgreSQL URL is correctly formed."""
        from src.core.config import Settings

        settings = Settings(
            postgres_host="testhost",
            postgres_port=5432,
            postgres_user="testuser",
            postgres_password="testpass",
            postgres_db="testdb",
        )

        expected = "postgresql://testuser:testpass@testhost:5432/testdb"
        assert settings.postgres_url == expected

    def test_redis_url_formation(self):
        """Test Redis URL is correctly formed."""
        from src.core.config import Settings

        settings = Settings(
            redis_host="redis-host",
            redis_port=6380,
        )

        expected = "redis://redis-host:6380/0"
        assert settings.redis_url == expected
