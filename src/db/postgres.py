"""PostgreSQL database configuration and SQLAlchemy models."""

import uuid
from datetime import datetime
from enum import Enum
from typing import List, Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    String,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    relationship,
    sessionmaker,
)

from src.core.config import get_settings

settings = get_settings()

# Async engine for FastAPI
async_engine = create_async_engine(
    settings.postgres_async_url,
    echo=settings.debug,
    pool_pre_ping=True,
)

# Sync engine for Alembic migrations
sync_engine = create_engine(
    settings.postgres_url,
    echo=settings.debug,
    pool_pre_ping=True,
)

# Session makers
async_session_maker = sessionmaker(
    async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""
    pass


class CreativeSource(str, Enum):
    """Source of the creative."""
    MANUAL = "manual"
    META_ADS = "meta_ads"
    TIKTOK = "tiktok"


class MediaType(str, Enum):
    """Type of media."""
    VIDEO = "video"
    IMAGE = "image"


class ProcessingStatus(str, Enum):
    """Processing status of a creative."""
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"


class AssetType(str, Enum):
    """Type of asset extracted from creative."""
    HOOK = "hook"
    SCENARIO = "scenario"
    SPEAKER = "speaker"
    OBJECT = "object"
    CONTEXT = "context"
    CTA = "cta"
    EMOTION = "emotion"


class Competitor(Base):
    """Competitor model for organizing creatives by competitor."""
    
    __tablename__ = "competitors"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    website: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
    
    # Relationships
    creatives: Mapped[List["Creative"]] = relationship(
        "Creative",
        back_populates="competitor",
        cascade="all, delete-orphan",
    )


class Creative(Base):
    """Creative model representing a single ad creative (video or image)."""
    
    __tablename__ = "creatives"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    source: Mapped[str] = mapped_column(
        String(50),
        default=CreativeSource.MANUAL.value,
        nullable=False,
    )
    source_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    media_type: Mapped[str] = mapped_column(String(20), nullable=False)
    
    # Metadata
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    width: Mapped[Optional[int]] = mapped_column(nullable=True)
    height: Mapped[Optional[int]] = mapped_column(nullable=True)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(nullable=True)
    
    # Processing
    status: Mapped[str] = mapped_column(
        String(20),
        default=ProcessingStatus.PENDING.value,
        nullable=False,
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pipeline_version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    mmkg_status: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    mmkg_indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    mmkg_quality_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    # Foreign keys
    competitor_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("competitors.id", ondelete="SET NULL"),
        nullable=True,
    )
    
    # Relationships
    competitor: Mapped[Optional["Competitor"]] = relationship(
        "Competitor",
        back_populates="creatives",
    )
    assets: Mapped[List["Asset"]] = relationship(
        "Asset",
        back_populates="creative",
        cascade="all, delete-orphan",
    )


class Asset(Base):
    """Asset model representing an extracted element from a creative."""
    
    __tablename__ = "assets"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    creative_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("creatives.id", ondelete="CASCADE"),
        nullable=False,
    )
    
    # Asset type and content
    asset_type: Mapped[str] = mapped_column(String(50), nullable=False)
    raw_description: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_tags: Mapped[List[str]] = mapped_column(
        ARRAY(String),
        default=list,
        nullable=False,
    )
    
    # Vector storage reference
    embedding_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    
    # Timing (for video assets)
    timestamp_start: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    timestamp_end: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    
    # Confidence score from LLM
    confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    
    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
    
    # Relationships
    creative: Mapped["Creative"] = relationship(
        "Creative",
        back_populates="assets",
    )


class TaxonomySuggestion(Base):
    """Stores suggested new tags from the normalization process."""
    
    __tablename__ = "taxonomy_suggestions"
    
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    category: Mapped[str] = mapped_column(String(50), nullable=False)  # objects, emotions, etc.
    suggested_tag: Mapped[str] = mapped_column(String(255), nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    occurrence_count: Mapped[int] = mapped_column(default=1, nullable=False)
    reviewed: Mapped[bool] = mapped_column(default=False, nullable=False)
    approved: Mapped[Optional[bool]] = mapped_column(nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )
