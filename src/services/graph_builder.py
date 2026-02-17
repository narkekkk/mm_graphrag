"""Graph Builder service for constructing knowledge graph from extracted assets."""

from typing import List, Optional
from uuid import uuid4

import structlog

from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.models.asset import (
    ExtractedAssets,
    ExtractedHook,
    ExtractedSpeaker,
    ExtractedObject,
    ExtractedScenario,
    ExtractedContext,
    ExtractedCTA,
    ExtractedEmotion,
)

logger = structlog.get_logger()


class GraphBuilder:
    """Service for building knowledge graph from extracted creative assets."""
    
    def __init__(self):
        self._neo4j = get_neo4j_client()
    
    async def initialize(self) -> None:
        """Initialize the graph schema."""
        await self._neo4j.initialize_schema()
    
    async def build_creative_graph(
        self,
        creative_id: str,
        file_name: str,
        media_type: str,
        source: str,
        extracted: ExtractedAssets,
        competitor_id: Optional[str] = None,
        competitor_name: Optional[str] = None,
    ) -> dict:
        """
        Build the complete knowledge graph for a creative.
        
        Creates nodes for:
        - Creative (central node)
        - Hooks (with HookType links)
        - Speakers (with SpeakerRole links)
        - Objects (with ObjectType links)
        - Emotions (with EmotionType links)
        - CTAs (with CTAType links)
        - Scenarios
        - Contexts (with SettingType links)
        
        Creates relationships:
        - Creative -[:STARTS_WITH]-> Hook
        - Creative -[:FEATURES]-> Speaker
        - Creative -[:SHOWS]-> Object
        - Creative -[:EVOKES]-> Emotion
        - Creative -[:ENDS_WITH]-> CTA
        - Creative -[:HAS_SCENARIO]-> Scenario
        - Creative -[:SET_IN]-> Context
        - Creative -[:BY_COMPETITOR]-> Competitor
        - Hook -[:EVOKES]-> Emotion (inferred)
        - Speaker -[:USES]-> Object (inferred)
        
        Returns:
            Statistics about created nodes and relationships
        """
        logger.info(f"Building graph for creative {creative_id}")
        
        stats = {
            "creative": 0,
            "hooks": 0,
            "speakers": 0,
            "objects": 0,
            "emotions": 0,
            "ctas": 0,
            "scenarios": 0,
            "contexts": 0,
            "relationships": 0,
        }
        
        # Create competitor node if provided
        if competitor_id and competitor_name:
            self._neo4j.create_competitor_node(
                competitor_id=competitor_id,
                name=competitor_name,
            )
        
        # Create creative node
        self._neo4j.create_creative_node(
            creative_id=creative_id,
            file_name=file_name,
            media_type=media_type,
            source=source,
            status="processed",
            competitor_id=competitor_id,
        )
        stats["creative"] = 1
        
        # Track created IDs for relationship inference
        hook_ids = []
        speaker_ids = []
        object_ids = []
        emotion_ids = []
        
        # Create hook nodes
        for hook in extracted.hooks:
            hook_id = str(uuid4())
            hook_ids.append(hook_id)
            
            # Determine hook type from normalized tags or description
            hook_type = self._infer_hook_type(hook)
            
            self._neo4j.create_hook_node(
                hook_id=hook_id,
                creative_id=creative_id,
                description=hook.description,
                hook_type=hook_type,
                text_content=hook.text_content,
                confidence=hook.confidence,
                timestamp_start=hook.timestamp_start,
            )
            stats["hooks"] += 1
        
        # Create speaker nodes with all visual attributes
        for speaker in extracted.speakers:
            speaker_id = str(uuid4())
            speaker_ids.append(speaker_id)
            
            self._neo4j.create_speaker_node(
                speaker_id=speaker_id,
                creative_id=creative_id,
                description=speaker.description,
                gender=speaker.gender,
                age_range=speaker.age_range,
                role=speaker.role,
                confidence=speaker.confidence,
                # Extended visual attributes
                perceived_ethnicity=getattr(speaker, 'perceived_ethnicity', None),
                skin_tone=getattr(speaker, 'skin_tone', None),
                body_type=getattr(speaker, 'body_type', None),
                hair_color=getattr(speaker, 'hair_color', None),
                hair_style=getattr(speaker, 'hair_style', None),
                clothing_style=getattr(speaker, 'clothing_style', None),
                clothing_type=getattr(speaker, 'clothing_type', None),
                clothing_color=getattr(speaker, 'clothing_color', None),
                clothing_description=getattr(speaker, 'clothing_description', None),
                accessories=getattr(speaker, 'accessories', None),
                expression_detail=getattr(speaker, 'expression_detail', None),
            )
            stats["speakers"] += 1
        
        # Create object nodes with all visual attributes
        for obj in extracted.objects:
            object_id = str(uuid4())
            object_ids.append(object_id)
            
            self._neo4j.create_object_node(
                object_id=object_id,
                creative_id=creative_id,
                description=obj.description,
                object_type=obj.object_type,
                brand=obj.brand,
                confidence=obj.confidence,
                # Extended visual attributes
                color=getattr(obj, 'color', None),
                secondary_color=getattr(obj, 'secondary_color', None),
                material=getattr(obj, 'material', None),
                size=getattr(obj, 'size', None),
                condition=getattr(obj, 'condition', None),
                prominence=getattr(obj, 'prominence', None),
                position=getattr(obj, 'position', None),
                interacted_by=getattr(obj, 'interacted_by', None),
                interaction_type=getattr(obj, 'interaction_type', None),
            )
            stats["objects"] += 1
        
        # Create emotion nodes
        for emotion in extracted.emotions:
            emotion_id = str(uuid4())
            emotion_ids.append(emotion_id)
            
            self._neo4j.create_emotion_node(
                emotion_id=emotion_id,
                creative_id=creative_id,
                description=emotion.description,
                primary_emotion=emotion.primary_emotion,
                intensity=emotion.intensity,
                confidence=emotion.confidence,
            )
            stats["emotions"] += 1
        
        # Create CTA nodes
        for cta in extracted.ctas:
            cta_id = str(uuid4())
            
            self._neo4j.create_cta_node(
                cta_id=cta_id,
                creative_id=creative_id,
                description=cta.description,
                text_content=cta.text_content,
                cta_type=cta.cta_type,
                urgency_level=cta.urgency_level,
                confidence=cta.confidence,
            )
            stats["ctas"] += 1
        
        # Create scenario nodes
        for scenario in extracted.scenarios:
            scenario_id = str(uuid4())
            
            self._neo4j.create_scenario_node(
                scenario_id=scenario_id,
                creative_id=creative_id,
                description=scenario.description,
                setting=scenario.setting,
                narrative_type=scenario.narrative_type,
                confidence=scenario.confidence,
            )
            stats["scenarios"] += 1
        
        # Create context nodes with all visual attributes
        for context in extracted.contexts:
            context_id = str(uuid4())
            
            self._neo4j.create_context_node(
                context_id=context_id,
                creative_id=creative_id,
                description=context.description,
                location_type=context.location_type,
                mood=context.mood,
                lighting=context.lighting,
                confidence=context.confidence,
                # Extended attributes
                color_scheme=getattr(context, 'color_scheme', None),
                indoor_outdoor=getattr(context, 'indoor_outdoor', None),
                time_of_day=getattr(context, 'time_of_day', None),
                weather=getattr(context, 'weather', None),
                season=getattr(context, 'season', None),
                room_type=getattr(context, 'room_type', None),
                decor_style=getattr(context, 'decor_style', None),
                camera_angle=getattr(context, 'camera_angle', None),
                shot_type=getattr(context, 'shot_type', None),
            )
            stats["contexts"] += 1
        
        # Infer additional relationships
        inferred = self._infer_relationships(
            hook_ids=hook_ids,
            speaker_ids=speaker_ids,
            object_ids=object_ids,
            emotion_ids=emotion_ids,
            extracted=extracted,
        )
        stats["relationships"] = inferred
        
        logger.info(f"Graph built for creative {creative_id}: {stats}")
        return stats
    
    def _infer_hook_type(self, hook: ExtractedHook) -> Optional[str]:
        """Infer hook type from hook data."""
        # Use the hook_type field if available
        if hook.hook_type:
            # Map to canonical hook types
            type_mapping = {
                "question": "HOOK_QUESTION_DIRECT",
                "statement": "HOOK_STATEMENT_BOLD",
                "shock": "HOOK_EMOTION_SHOCK",
                "curiosity": "HOOK_CURIOSITY_MYSTERY",
                "problem": "HOOK_PROBLEM_PAIN",
                "benefit": "HOOK_BENEFIT_TRANSFORMATION",
                "social_proof": "HOOK_SOCIAL_TESTIMONIAL",
                "urgency": "HOOK_URGENCY_LIMITED",
            }
            return type_mapping.get(hook.hook_type.lower(), hook.hook_type.upper())
        return None
    
    def _infer_relationships(
        self,
        hook_ids: List[str],
        speaker_ids: List[str],
        object_ids: List[str],
        emotion_ids: List[str],
        extracted: ExtractedAssets,
    ) -> int:
        """
        Infer additional relationships between nodes.
        
        - Hook -> Emotion (if hook evokes emotion)
        - Speaker -> Object (if speaker uses object)
        """
        relationships_created = 0
        
        # Link hooks to emotions (assume first hook evokes primary emotion)
        if hook_ids and emotion_ids:
            # Simple heuristic: link first hook to all emotions
            for emotion_id in emotion_ids:
                self._neo4j.link_hook_to_emotion(hook_ids[0], emotion_id)
                relationships_created += 1
        
        # Link speakers to objects (if they appear together in video)
        # Simple heuristic: if there's one speaker and one main product
        if speaker_ids and object_ids:
            # Link first speaker to first object (likely the product)
            for speaker_id in speaker_ids[:1]:
                for object_id in object_ids[:2]:  # First 2 objects
                    self._neo4j.link_speaker_to_object(speaker_id, object_id)
                    relationships_created += 1
        
        return relationships_created
    
    async def delete_creative_graph(self, creative_id: str) -> None:
        """Delete all graph data for a creative."""
        self._neo4j.delete_creative_subgraph(creative_id)
        logger.info(f"Deleted graph for creative {creative_id}")
    
    async def get_graph_statistics(self) -> dict:
        """Get statistics about the knowledge graph."""
        return self._neo4j.get_graph_stats()
    
    async def sync_competitor(
        self,
        competitor_id: str,
        name: str,
        website: Optional[str] = None,
    ) -> None:
        """Sync a competitor to the graph."""
        self._neo4j.create_competitor_node(
            competitor_id=competitor_id,
            name=name,
            website=website,
        )


# Singleton instance
_graph_builder: Optional[GraphBuilder] = None


def get_graph_builder() -> GraphBuilder:
    """Get the graph builder singleton."""
    global _graph_builder
    if _graph_builder is None:
        _graph_builder = GraphBuilder()
    return _graph_builder

