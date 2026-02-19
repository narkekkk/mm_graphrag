"""Pydantic models for Creative entity."""

from datetime import datetime
from enum import Enum
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl


class CreativeSource(str, Enum):
    """Source of the creative."""
    MANUAL = "manual"
    META_ADS = "meta_ads"
    TIKTOK = "tiktok"


class MediaType(str, Enum):
    """Type of media."""
    VIDEO = "video"
    IMAGE = "image"


class CreativeStatus(str, Enum):
    """Processing status of a creative."""
    PENDING = "pending"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"


class CreativeCreate(BaseModel):
    """Schema for creating a new creative."""
    source: CreativeSource = CreativeSource.MANUAL
    source_url: Optional[str] = None
    competitor_id: Optional[UUID] = None


class CreativeMetadata(BaseModel):
    """Metadata extracted from the creative file."""
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    file_size_bytes: Optional[int] = None


class CreativeResponse(BaseModel):
    """Schema for creative response."""
    id: UUID
    source: CreativeSource
    source_url: Optional[str] = None
    file_path: str
    file_name: str
    media_type: MediaType
    status: CreativeStatus
    error_message: Optional[str] = None
    
    # Metadata
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    file_size_bytes: Optional[int] = None
    
    # Timestamps
    created_at: datetime
    processed_at: Optional[datetime] = None
    
    # Relations
    competitor_id: Optional[UUID] = None
    assets_count: int = 0

    # MMGraphRAG rollout metadata (optional, backward-compatible)
    pipeline_version: Optional[str] = None
    mmkg_status: Optional[str] = None
    mmkg_indexed_at: Optional[datetime] = None
    mmkg_quality_score: Optional[float] = None
    
    class Config:
        from_attributes = True


class CreativeListResponse(BaseModel):
    """Schema for paginated creative list."""
    items: List[CreativeResponse]
    total: int
    page: int
    page_size: int
    pages: int


class CreativeProcessingResult(BaseModel):
    """Result of creative processing."""
    creative_id: UUID
    status: CreativeStatus
    assets_extracted: int = 0
    error_message: Optional[str] = None
    processing_time_seconds: float = 0.0


class CompetitorCreate(BaseModel):
    """Schema for creating a competitor."""
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    website: Optional[str] = None


class CompetitorResponse(BaseModel):
    """Schema for competitor response."""
    id: UUID
    name: str
    description: Optional[str] = None
    website: Optional[str] = None
    created_at: datetime
    creatives_count: int = 0
    
    class Config:
        from_attributes = True
