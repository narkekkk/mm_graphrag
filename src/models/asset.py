"""Pydantic models for Asset entity."""

from datetime import datetime
from enum import Enum
from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class AssetType(str, Enum):
    """Type of asset extracted from creative."""
    HOOK = "hook"
    SCENARIO = "scenario"
    SPEAKER = "speaker"
    OBJECT = "object"
    CONTEXT = "context"
    CTA = "cta"
    EMOTION = "emotion"


class AssetCreate(BaseModel):
    """Schema for creating a new asset."""
    creative_id: UUID
    asset_type: AssetType
    raw_description: str = Field(..., min_length=1)
    normalized_tags: List[str] = Field(default_factory=list)
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class AssetResponse(BaseModel):
    """Schema for asset response."""
    id: UUID
    creative_id: UUID
    asset_type: AssetType
    raw_description: str
    normalized_tags: List[str]
    embedding_id: Optional[str] = None
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float
    created_at: datetime
    
    class Config:
        from_attributes = True


class AssetSearchResult(BaseModel):
    """Schema for asset search result with similarity score."""
    asset: AssetResponse
    similarity_score: float
    creative_file_path: Optional[str] = None


class ExtractedHook(BaseModel):
    """Hook extracted from creative."""
    description: str = Field(..., description="Detailed description of the hook")
    hook_type: str = Field(..., description="Type of hook (question, statement, shock, etc.)")
    text_content: Optional[str] = Field(None, description="Actual text if spoken/shown")
    timestamp_start: float = Field(default=0.0)
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedSpeaker(BaseModel):
    """Speaker/actor extracted from creative."""
    description: str = Field(..., description="Description of the speaker")
    gender: Optional[str] = Field(None, description="Perceived gender")
    age_range: Optional[str] = Field(None, description="Approximate age range")
    appearance: Optional[str] = Field(None, description="Notable appearance details")
    role: Optional[str] = Field(None, description="Role in the creative (presenter, user, expert)")
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedObject(BaseModel):
    """Object/item extracted from creative."""
    description: str = Field(..., description="Description of the object")
    object_type: str = Field(..., description="Type/category of object")
    brand: Optional[str] = Field(None, description="Brand if identifiable")
    context: Optional[str] = Field(None, description="How the object is used/shown")
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedScenario(BaseModel):
    """Scenario/storyline extracted from creative."""
    description: str = Field(..., description="Description of the scenario")
    setting: Optional[str] = Field(None, description="Where the scenario takes place")
    narrative_type: Optional[str] = Field(None, description="Type of narrative (testimonial, demo, story)")
    problem_solution: Optional[str] = Field(None, description="Problem-solution structure if present")
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedContext(BaseModel):
    """Context/setting extracted from creative."""
    description: str = Field(..., description="Description of the context")
    location_type: Optional[str] = Field(None, description="Type of location")
    mood: Optional[str] = Field(None, description="Overall mood/atmosphere")
    lighting: Optional[str] = Field(None, description="Lighting style")
    color_scheme: Optional[str] = Field(None, description="Dominant colors")
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedCTA(BaseModel):
    """Call-to-action extracted from creative."""
    description: str = Field(..., description="Description of the CTA")
    text_content: Optional[str] = Field(None, description="Actual CTA text")
    cta_type: Optional[str] = Field(None, description="Type of CTA (button, verbal, text)")
    urgency_level: Optional[str] = Field(None, description="Level of urgency conveyed")
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedEmotion(BaseModel):
    """Emotion/tone extracted from creative."""
    description: str = Field(..., description="Description of the emotion")
    primary_emotion: str = Field(..., description="Primary emotion conveyed")
    secondary_emotions: List[str] = Field(default_factory=list)
    intensity: Optional[str] = Field(None, description="Intensity level (low, medium, high)")
    target_feeling: Optional[str] = Field(None, description="Intended feeling for viewer")
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedAssets(BaseModel):
    """All assets extracted from a creative by the Vision LLM."""
    hooks: List[ExtractedHook] = Field(default_factory=list)
    speakers: List[ExtractedSpeaker] = Field(default_factory=list)
    objects: List[ExtractedObject] = Field(default_factory=list)
    scenarios: List[ExtractedScenario] = Field(default_factory=list)
    contexts: List[ExtractedContext] = Field(default_factory=list)
    ctas: List[ExtractedCTA] = Field(default_factory=list)
    emotions: List[ExtractedEmotion] = Field(default_factory=list)
    
    # Overall creative analysis
    overall_summary: str = Field(..., description="Brief summary of the entire creative")
    target_audience: Optional[str] = Field(None, description="Inferred target audience")
    marketing_angle: Optional[str] = Field(None, description="Main marketing angle/approach")
    
    def get_all_assets(self) -> List[tuple]:
        """Get all assets as (type, asset) tuples."""
        assets = []
        for hook in self.hooks:
            assets.append((AssetType.HOOK, hook))
        for speaker in self.speakers:
            assets.append((AssetType.SPEAKER, speaker))
        for obj in self.objects:
            assets.append((AssetType.OBJECT, obj))
        for scenario in self.scenarios:
            assets.append((AssetType.SCENARIO, scenario))
        for context in self.contexts:
            assets.append((AssetType.CONTEXT, context))
        for cta in self.ctas:
            assets.append((AssetType.CTA, cta))
        for emotion in self.emotions:
            assets.append((AssetType.EMOTION, emotion))
        return assets

