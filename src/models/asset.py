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
    """Speaker/actor extracted from creative with detailed visual attributes."""
    description: str = Field(..., description="Description of the speaker")
    gender: Optional[str] = Field(None, description="Perceived gender: male|female|other")
    age_range: Optional[str] = Field(None, description="Age range: 18-25|25-35|35-45|45-55|55+")
    appearance: Optional[str] = Field(None, description="Notable appearance details")
    role: Optional[str] = Field(None, description="Role: presenter|user|expert|influencer|celebrity")
    
    # Detailed visual attributes for granular queries
    perceived_ethnicity: Optional[str] = Field(None, description="Perceived ethnic background")
    skin_tone: Optional[str] = Field(None, description="Skin tone: light|medium|tan|dark")
    body_type: Optional[str] = Field(None, description="Body type: slim|athletic|average|curvy|plus_size")
    
    # Hair attributes
    hair_color: Optional[str] = Field(None, description="Hair color if visible")
    hair_style: Optional[str] = Field(None, description="Hair style description")
    
    # Clothing attributes - key for queries like "red shirt"
    clothing_style: Optional[str] = Field(None, description="Style: casual|business|athletic|formal|trendy|uniform")
    clothing_type: Optional[str] = Field(None, description="Type: shirt|dress|suit|t-shirt|hoodie|etc")
    clothing_color: Optional[str] = Field(None, description="Primary clothing color")
    clothing_description: Optional[str] = Field(None, description="Full clothing description")
    
    # Accessories
    accessories: List[str] = Field(default_factory=list, description="List of visible accessories")
    
    # Expression
    expression_detail: Optional[str] = Field(None, description="Detailed facial expression")
    
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractedObject(BaseModel):
    """Object/item extracted from creative with detailed visual attributes."""
    description: str = Field(..., description="Description of the object")
    object_type: str = Field(..., description="Type/category of object")
    brand: Optional[str] = Field(None, description="Brand if identifiable")
    context: Optional[str] = Field(None, description="How the object is used/shown")
    
    # Visual attributes for granular queries
    color: Optional[str] = Field(None, description="Primary color of the object")
    secondary_color: Optional[str] = Field(None, description="Secondary color if applicable")
    material: Optional[str] = Field(None, description="Material: metal|plastic|wood|fabric|glass|etc")
    size: Optional[str] = Field(None, description="Relative size: small|medium|large")
    condition: Optional[str] = Field(None, description="Condition: new|used|vintage|damaged")
    
    # Prominence and position
    prominence: Optional[str] = Field(None, description="Prominence: foreground|background|handheld")
    position: Optional[str] = Field(None, description="Position in frame: center|left|right|top|bottom")
    
    # Interaction
    interacted_by: Optional[str] = Field(None, description="Who interacts with this object")
    interaction_type: Optional[str] = Field(None, description="How: holding|using|pointing|wearing")
    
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
    """Context/setting extracted from creative with detailed attributes."""
    description: str = Field(..., description="Description of the context")
    location_type: Optional[str] = Field(None, description="Type: home|office|outdoor|studio|store|gym|etc")
    mood: Optional[str] = Field(None, description="Overall mood/atmosphere")
    lighting: Optional[str] = Field(None, description="Lighting: natural|studio|dramatic|soft|harsh")
    color_scheme: Optional[str] = Field(None, description="Dominant colors")
    
    # Detailed setting attributes
    indoor_outdoor: Optional[str] = Field(None, description="indoor|outdoor|mixed")
    time_of_day: Optional[str] = Field(None, description="morning|afternoon|evening|night|unclear")
    weather: Optional[str] = Field(None, description="Weather if outdoor: sunny|cloudy|rainy|snowy")
    season: Optional[str] = Field(None, description="Season if apparent: spring|summer|fall|winter")
    
    # Room/space details
    room_type: Optional[str] = Field(None, description="Specific room: living_room|bedroom|kitchen|bathroom|office")
    decor_style: Optional[str] = Field(None, description="Decor: modern|traditional|minimalist|bohemian|industrial")
    
    # Production attributes
    camera_angle: Optional[str] = Field(None, description="Camera angle: eye_level|high|low|birds_eye|dutch")
    shot_type: Optional[str] = Field(None, description="Shot: wide|medium|close_up|extreme_close_up")
    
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

