"""Semantic Graph models for unified knowledge representation.

This module defines the unified graph structure where business entities
(Speaker, Object, Hook, etc.) ARE the graph nodes with both:
- Rich attributes (clothing_color, brand, etc.)
- Graph relationships (HOLDS, LOCATED_IN, SPEAKS_TO, etc.)

This eliminates the legacy split between ExtractedAssets and SceneNodes.
"""

from typing import Optional, List, Dict, Any, Literal, Tuple
from pydantic import BaseModel, Field


# Node types that can exist in the semantic graph
NodeType = Literal[
    "SPEAKER",      # Person appearing in creative
    "OBJECT",       # Physical object/product
    "LOCATION",     # Setting/environment  
    "TEXT",         # Text overlay/caption
    "HOOK",         # Attention-grabbing element
    "CTA",          # Call-to-action
    "UI_ELEMENT",   # App/interface element
    "BRAND",        # Brand/logo element
    "EMOTION",      # Emotional element/moment
    "GLOBAL",       # Global entity representing entire image/scene
]

# Relationship types between nodes
RelationType = Literal[
    # Spatial relationships
    "LOCATED_IN",       # Speaker/Object is in Location
    "NEXT_TO",          # Side by side
    "IN_FRONT_OF",      # Foreground/background
    "ABOVE",            # Vertical positioning
    "BELOW",
    
    # Interaction relationships  
    "HOLDS",            # Speaker holds Object
    "USES",             # Speaker uses Object
    "POINTS_TO",        # Speaker/Element points to something
    "LOOKS_AT",         # Speaker looks at Object/Location
    "WEARS",            # Speaker wears Object (clothing/accessory)
    
    # Semantic relationships
    "SPEAKS_ABOUT",     # Speaker talks about Object/Topic
    "DEMONSTRATES",     # Speaker demonstrates Object
    "PROMOTES",         # Element promotes Brand/Product
    "EVOKES",           # Element evokes Emotion
    "LEADS_TO",         # Hook/Element leads to CTA
    
    # Temporal relationships
    "APPEARS_BEFORE",   # Temporal ordering
    "APPEARS_AFTER",
    "APPEARS_WITH",     # Simultaneous appearance
    
    # Brand relationships
    "BELONGS_TO_BRAND", # Object belongs to Brand
    "SHOWS_LOGO",       # Element shows Brand logo
]


class SpeakerAttributes(BaseModel):
    """Detailed attributes for SPEAKER nodes."""
    gender: Optional[str] = Field(None, description="male|female|other")
    age_range: Optional[str] = Field(None, description="18-25|25-35|35-45|45-55|55+")
    role: Optional[str] = Field(None, description="presenter|user|expert|influencer|celebrity")
    
    # Appearance
    skin_tone: Optional[str] = Field(None, description="light|medium|tan|dark")
    body_type: Optional[str] = Field(None, description="slim|athletic|average|curvy|plus_size")
    hair_color: Optional[str] = Field(None, description="blonde|brown|black|red|gray|white")
    hair_style: Optional[str] = Field(None, description="short|long|curly|straight|bald|ponytail")
    
    # Clothing
    clothing_style: Optional[str] = Field(None, description="casual|business|athletic|formal|trendy")
    clothing_type: Optional[str] = Field(None, description="shirt|t-shirt|dress|suit|hoodie|jacket")
    clothing_color: Optional[str] = Field(None, description="Primary clothing color")
    clothing_description: Optional[str] = Field(None, description="Full outfit description")
    
    # Accessories & Expression
    accessories: List[str] = Field(default_factory=list, description="glasses|watch|jewelry|hat")
    expression: Optional[str] = Field(None, description="smiling|serious|excited|thoughtful")
    
    # Position in frame
    position: Optional[str] = Field(None, description="center|left|right|foreground|background")


class ObjectAttributes(BaseModel):
    """Detailed attributes for OBJECT nodes."""
    object_type: Optional[str] = Field(None, description="product|prop|furniture|device|food")
    category: Optional[str] = Field(None, description="phone|laptop|cosmetics|furniture|food")
    brand: Optional[str] = Field(None, description="Brand name if visible")
    model: Optional[str] = Field(None, description="Product model if identifiable")
    
    # Visual
    color: Optional[str] = Field(None, description="Primary color")
    material: Optional[str] = Field(None, description="plastic|metal|wood|fabric|glass")
    size: Optional[str] = Field(None, description="small|medium|large")
    
    # Context
    prominence: Optional[str] = Field(None, description="hero|supporting|background")
    state: Optional[str] = Field(None, description="new|used|in_use|packaged")


class LocationAttributes(BaseModel):
    """Detailed attributes for LOCATION nodes."""
    location_type: Optional[str] = Field(None, description="home|office|outdoor|studio|store")
    room_type: Optional[str] = Field(None, description="living_room|kitchen|bedroom|bathroom")
    
    # Ambiance
    lighting: Optional[str] = Field(None, description="natural|studio|dramatic|soft|bright")
    mood: Optional[str] = Field(None, description="warm|cool|energetic|calm|professional")
    style: Optional[str] = Field(None, description="modern|traditional|minimalist|luxurious")
    
    # Environment
    indoor_outdoor: Optional[str] = Field(None, description="indoor|outdoor|mixed")
    time_of_day: Optional[str] = Field(None, description="morning|afternoon|evening|night")


class TextAttributes(BaseModel):
    """Detailed attributes for TEXT nodes."""
    content: str = Field(..., description="Actual text content")
    text_type: Optional[str] = Field(None, description="headline|subtitle|caption|cta|hashtag")
    
    # Visual style
    font_style: Optional[str] = Field(None, description="bold|regular|italic|handwritten")
    color: Optional[str] = Field(None, description="Text color")
    size: Optional[str] = Field(None, description="large|medium|small")
    animation: Optional[str] = Field(None, description="static|fade_in|slide|bounce")


class HookAttributes(BaseModel):
    """Detailed attributes for HOOK nodes."""
    hook_type: Optional[str] = Field(None, description="question|statement|shock|curiosity|problem")
    content: Optional[str] = Field(None, description="Hook text/speech content")
    technique: Optional[str] = Field(None, description="fear|fomo|curiosity|social_proof|authority")
    strength: Optional[str] = Field(None, description="weak|medium|strong")


class CTAAttributes(BaseModel):
    """Detailed attributes for CTA nodes."""
    cta_type: Optional[str] = Field(None, description="button|text|verbal|gesture")
    content: Optional[str] = Field(None, description="CTA text content")
    action: Optional[str] = Field(None, description="download|buy|subscribe|learn_more|try_free")
    urgency: Optional[str] = Field(None, description="low|medium|high")
    color: Optional[str] = Field(None, description="Button/text color")


class UIElementAttributes(BaseModel):
    """Detailed attributes for UI_ELEMENT nodes."""
    element_type: Optional[str] = Field(None, description="button|menu|slider|card|progress_bar")
    function: Optional[str] = Field(None, description="What the UI element does")
    style: Optional[str] = Field(None, description="flat|material|glassmorphism|neumorphism")


class BrandAttributes(BaseModel):
    """Detailed attributes for BRAND nodes."""
    name: str = Field(..., description="Brand name")
    logo_visible: bool = Field(default=False, description="Is logo shown")
    category: Optional[str] = Field(None, description="tech|fashion|food|beauty|finance")


class EmotionAttributes(BaseModel):
    """Detailed attributes for EMOTION nodes."""
    emotion_type: str = Field(..., description="joy|excitement|trust|surprise|fear|desire")
    intensity: Optional[str] = Field(None, description="subtle|moderate|intense")
    trigger: Optional[str] = Field(None, description="What triggers this emotion")


class UnifiedNode(BaseModel):
    """
    A unified graph node that represents any entity in the creative.
    
    This replaces the old split between ExtractedAssets and SceneNodes.
    Each node has:
    - A unique ID
    - A type (SPEAKER, OBJECT, etc.)
    - A human-readable label
    - Type-specific attributes
    - Temporal information
    - Linked frame image (base64)
    """
    id: str = Field(..., description="Unique node identifier (e.g., 'speaker_1', 'object_phone')")
    type: NodeType = Field(..., description="Node type")
    label: str = Field(..., description="Human-readable label (e.g., 'Woman in blue shirt')")
    description: Optional[str] = Field(None, description="Detailed description")
    
    # Type-specific attributes (only one will be populated based on type)
    speaker_attrs: Optional[SpeakerAttributes] = None
    object_attrs: Optional[ObjectAttributes] = None
    location_attrs: Optional[LocationAttributes] = None
    text_attrs: Optional[TextAttributes] = None
    hook_attrs: Optional[HookAttributes] = None
    cta_attrs: Optional[CTAAttributes] = None
    ui_attrs: Optional[UIElementAttributes] = None
    brand_attrs: Optional[BrandAttributes] = None
    emotion_attrs: Optional[EmotionAttributes] = None
    
    # Temporal
    timestamp_start: Optional[float] = Field(None, description="When node first appears (seconds)")
    timestamp_end: Optional[float] = Field(None, description="When node disappears (seconds)")
    
    # Linked frame (extracted from video at timestamp_start)
    frame_base64: Optional[str] = Field(None, description="Base64-encoded JPEG frame at timestamp_start")
    
    # Confidence
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    
    @property
    def frame_data_uri(self) -> Optional[str]:
        """Get data URI for embedding frame in HTML."""
        if self.frame_base64:
            return f"data:image/jpeg;base64,{self.frame_base64}"
        return None
    
    def get_attributes(self) -> Optional[BaseModel]:
        """Get the type-specific attributes for this node."""
        attr_map = {
            "SPEAKER": self.speaker_attrs,
            "OBJECT": self.object_attrs,
            "LOCATION": self.location_attrs,
            "TEXT": self.text_attrs,
            "HOOK": self.hook_attrs,
            "CTA": self.cta_attrs,
            "UI_ELEMENT": self.ui_attrs,
            "BRAND": self.brand_attrs,
            "EMOTION": self.emotion_attrs,
        }
        return attr_map.get(self.type)
    
    def to_neo4j_properties(self, include_frame: bool = True) -> Dict[str, Any]:
        """Convert node to flat dict for Neo4j storage.
        
        Args:
            include_frame: Whether to include frame_base64 (can be large)
        """
        props = {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "description": self.description,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
            "confidence": self.confidence,
        }
        
        # Include frame if requested and available
        if include_frame and self.frame_base64:
            props["frame_base64"] = self.frame_base64
        
        # Flatten type-specific attributes
        attrs = self.get_attributes()
        if attrs:
            for key, value in attrs.model_dump(exclude_none=True).items():
                if isinstance(value, list):
                    props[key] = value  # Neo4j supports lists
                else:
                    props[key] = value
        
        return {k: v for k, v in props.items() if v is not None}


class GraphEdge(BaseModel):
    """
    A relationship between two nodes in the semantic graph.
    """
    source: str = Field(..., description="Source node ID")
    target: str = Field(..., description="Target node ID")
    relation: RelationType = Field(..., description="Relationship type")
    
    # Optional properties
    weight: float = Field(default=1.0, ge=0.0, le=1.0, description="Relationship strength")
    description: Optional[str] = Field(None, description="Optional description")
    timestamp: Optional[float] = Field(None, description="When this relationship occurs")
    
    def to_neo4j_properties(self) -> Dict[str, Any]:
        """Convert edge to dict for Neo4j storage."""
        return {
            "weight": self.weight,
            "description": self.description,
            "timestamp": self.timestamp,
        }


class SemanticGraph(BaseModel):
    """
    Complete semantic graph extracted from a creative.
    
    This is the unified representation that combines:
    - Business entities (speakers, products, hooks, CTAs)
    - Visual structure (spatial relationships, interactions)
    - Rich attributes (colors, brands, emotions)
    
    All in one coherent graph structure.
    """
    nodes: List[UnifiedNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    
    # Creative-level metadata
    scene_type: Optional[str] = Field(None, description="ugc|talking_head|product_demo|lifestyle|animation")
    visual_style: Optional[str] = Field(None, description="minimalist|vibrant|professional|casual")
    dominant_colors: List[str] = Field(default_factory=list)
    mood: Optional[str] = Field(None, description="Overall mood of the creative")
    
    def get_nodes_by_type(self, node_type: NodeType) -> List[UnifiedNode]:
        """Get all nodes of a specific type."""
        return [n for n in self.nodes if n.type == node_type]
    
    def get_speakers(self) -> List[UnifiedNode]:
        """Get all speaker nodes."""
        return self.get_nodes_by_type("SPEAKER")
    
    def get_objects(self) -> List[UnifiedNode]:
        """Get all object nodes."""
        return self.get_nodes_by_type("OBJECT")
    
    def get_edges_for_node(self, node_id: str) -> List[GraphEdge]:
        """Get all edges connected to a node."""
        return [e for e in self.edges if e.source == node_id or e.target == node_id]
    
    def get_node_by_id(self, node_id: str) -> Optional[UnifiedNode]:
        """Get a node by its ID."""
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None
    
    def attach_frames(self, node_frames: Dict[str, str]) -> int:
        """
        Attach frame data to nodes.
        
        Args:
            node_frames: Dict mapping node_id -> base64 frame data
            
        Returns:
            Number of nodes that received frames
        """
        attached = 0
        for node in self.nodes:
            if node.id in node_frames:
                node.frame_base64 = node_frames[node.id]
                attached += 1
        return attached
    
    def get_nodes_with_frames(self) -> List[UnifiedNode]:
        """Get all nodes that have frame data attached."""
        return [n for n in self.nodes if n.frame_base64]
    
    def to_summary(self) -> Dict[str, Any]:
        """Generate a summary of the graph."""
        type_counts = {}
        for node in self.nodes:
            type_counts[node.type] = type_counts.get(node.type, 0) + 1
        
        nodes_with_frames = len(self.get_nodes_with_frames())
        
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "nodes_with_frames": nodes_with_frames,
            "node_types": type_counts,
            "scene_type": self.scene_type,
            "visual_style": self.visual_style,
        }


class GlobalEntityAttributes(BaseModel):
    """Detailed attributes for GLOBAL nodes (entire image/scene)."""
    scene_description: str = Field(..., description="Overall scene description")
    main_subject: Optional[str] = Field(None, description="Main subject/focus of the scene")
    scene_type: Optional[str] = Field(None, description="indoor|outdoor|studio|mixed")
    dominant_elements: List[str] = Field(default_factory=list, description="Dominant visual elements")
    mood: Optional[str] = Field(None, description="Overall mood/atmosphere")
    color_palette: List[str] = Field(default_factory=list, description="Dominant colors")
    visual_style: Optional[str] = Field(None, description="minimalist|vibrant|professional|casual")


class GlobalEntity(BaseModel):
    """
    Global entity representing an entire image/scene.
    
    This provides a holistic view of the visual content and connects
    to all local entities (speakers, objects, etc.) within it.
    """
    id: str = Field(..., description="Unique identifier (e.g., 'global_creative_123')")
    scene_description: str = Field(..., description="Overall scene description")
    scene_type: Optional[str] = Field(None, description="indoor|outdoor|studio|mixed")
    mood: Optional[str] = Field(None, description="Overall mood/atmosphere")
    visual_style: Optional[str] = Field(None, description="minimalist|vibrant|professional|casual")
    dominant_colors: List[str] = Field(default_factory=list, description="Dominant colors")
    main_subject: Optional[str] = Field(None, description="Main subject/focus")
    
    # Connected entities
    local_entity_ids: List[str] = Field(default_factory=list, description="IDs of local entities in this scene")
    
    # CMEL alignment
    aligned_text_entity_id: Optional[str] = Field(None, description="Aligned text entity ID from CMEL")
    alignment_confidence: float = Field(default=0.0, description="Confidence of text alignment")
    
    def to_unified_node(self) -> UnifiedNode:
        """Convert to UnifiedNode for graph storage."""
        return UnifiedNode(
            id=self.id,
            type="GLOBAL",
            label=self.scene_description[:100] if self.scene_description else "Global Scene",
            description=self.scene_description,
            confidence=self.alignment_confidence if self.alignment_confidence > 0 else 0.9,
        )


class CMELResult(BaseModel):
    """
    Result of Cross-Modal Entity Linking (CMEL).
    
    Contains aligned entity pairs, unaligned entities, and enhancement results
    from the spectral clustering-based CMEL process.
    """
    # Aligned pairs: (visual_entity_id, text_entity_id)
    aligned_pairs: List[Tuple[str, str]] = Field(
        default_factory=list, 
        description="List of (visual_id, text_id) aligned entity pairs"
    )
    
    # Alignment details
    alignment_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="Mapping of 'visual_id:text_id' to alignment score"
    )
    
    # Unaligned entities
    unaligned_visual: List[str] = Field(
        default_factory=list,
        description="Visual entity IDs that could not be aligned"
    )
    unaligned_text: List[str] = Field(
        default_factory=list,
        description="Text entity IDs that could not be aligned"
    )
    
    # Enhanced entities (non-aligned visual entities enriched with context)
    enhanced_entities: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of entity_id to enhanced description"
    )
    
    # Global entity
    global_entity: Optional[GlobalEntity] = Field(
        None,
        description="Global entity representing the entire scene"
    )
    
    # Fusion statistics
    fusion_stats: Dict[str, Any] = Field(
        default_factory=dict,
        description="Statistics from the fusion process"
    )
    
    # Clustering info
    n_clusters: int = Field(default=0, description="Number of clusters formed")
    cluster_cohesion_avg: float = Field(default=0.0, description="Average cluster cohesion")
    
    def get_alignment_score(self, visual_id: str, text_id: str) -> float:
        """Get alignment score for a specific pair."""
        key = f"{visual_id}:{text_id}"
        return self.alignment_scores.get(key, 0.0)
    
    def add_aligned_pair(self, visual_id: str, text_id: str, score: float) -> None:
        """Add an aligned pair with its score."""
        self.aligned_pairs.append((visual_id, text_id))
        self.alignment_scores[f"{visual_id}:{text_id}"] = score
    
    def to_summary(self) -> Dict[str, Any]:
        """Generate a summary of the CMEL result."""
        return {
            "total_aligned": len(self.aligned_pairs),
            "total_unaligned_visual": len(self.unaligned_visual),
            "total_unaligned_text": len(self.unaligned_text),
            "total_enhanced": len(self.enhanced_entities),
            "has_global_entity": self.global_entity is not None,
            "n_clusters": self.n_clusters,
            "avg_cohesion": self.cluster_cohesion_avg,
            "avg_alignment_score": (
                sum(self.alignment_scores.values()) / len(self.alignment_scores)
                if self.alignment_scores else 0.0
            ),
        }
