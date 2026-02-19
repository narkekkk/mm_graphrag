"""Neo4j graph database client and operations."""

import json
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase, Driver, Session
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


class Neo4jClient:
    """Client for Neo4j graph database operations."""
    
    def __init__(self):
        self._driver: Optional[Driver] = None
    
    def _get_driver(self) -> Driver:
        """Get or create Neo4j driver."""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                settings.neo4j_uri,
                auth=(settings.neo4j_user, settings.neo4j_password),
            )
        return self._driver
    
    def close(self):
        """Close the driver connection."""
        if self._driver:
            self._driver.close()
            self._driver = None
    
    @contextmanager
    def session(self):
        """Get a Neo4j session context manager."""
        driver = self._get_driver()
        session = driver.session()
        try:
            yield session
        finally:
            session.close()
    
    def verify_connectivity(self) -> bool:
        """Verify connection to Neo4j."""
        try:
            driver = self._get_driver()
            driver.verify_connectivity()
            return True
        except Exception as e:
            logger.error(f"Neo4j connectivity check failed: {e}")
            return False
    
    async def initialize_schema(self) -> None:
        """Create indexes and constraints for the graph schema."""
        constraints = [
            # Unique constraints
            "CREATE CONSTRAINT creative_id IF NOT EXISTS FOR (c:Creative) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT competitor_id IF NOT EXISTS FOR (c:Competitor) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT hook_id IF NOT EXISTS FOR (h:Hook) REQUIRE h.id IS UNIQUE",
            "CREATE CONSTRAINT speaker_id IF NOT EXISTS FOR (s:Speaker) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT object_id IF NOT EXISTS FOR (o:Object) REQUIRE o.id IS UNIQUE",
            "CREATE CONSTRAINT emotion_id IF NOT EXISTS FOR (e:Emotion) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT cta_id IF NOT EXISTS FOR (c:CTA) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT scenario_id IF NOT EXISTS FOR (s:Scenario) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT context_id IF NOT EXISTS FOR (c:Context) REQUIRE c.id IS UNIQUE",

            # Tag nodes (canonical taxonomy)
            "CREATE CONSTRAINT hook_type_id IF NOT EXISTS FOR (h:HookType) REQUIRE h.id IS UNIQUE",
            "CREATE CONSTRAINT emotion_type_id IF NOT EXISTS FOR (e:EmotionType) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT object_type_id IF NOT EXISTS FOR (o:ObjectType) REQUIRE o.id IS UNIQUE",
            "CREATE CONSTRAINT speaker_role_id IF NOT EXISTS FOR (s:SpeakerRole) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT setting_type_id IF NOT EXISTS FOR (s:SettingType) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT cta_type_id IF NOT EXISTS FOR (c:CTAType) REQUIRE c.id IS UNIQUE",

            # MMGraphRAG node types
            "CREATE CONSTRAINT scene_node_id IF NOT EXISTS FOR (s:SceneNode) REQUIRE s.id IS UNIQUE",
            "CREATE CONSTRAINT text_node_id IF NOT EXISTS FOR (t:TextNode) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT text_entity_id IF NOT EXISTS FOR (t:TextEntity) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT image_entity_id IF NOT EXISTS FOR (i:ImageEntity) REQUIRE i.id IS UNIQUE",
            "CREATE CONSTRAINT feature_block_id IF NOT EXISTS FOR (f:FeatureBlock) REQUIRE f.id IS UNIQUE",
            "CREATE CONSTRAINT image_global_id IF NOT EXISTS FOR (g:ImageGlobal) REQUIRE g.id IS UNIQUE",
            "CREATE CONSTRAINT mm_entity_id IF NOT EXISTS FOR (m:MMEntity) REQUIRE m.id IS UNIQUE",

            # Community nodes for hierarchical summarization
            "CREATE CONSTRAINT community_id IF NOT EXISTS FOR (c:Community) REQUIRE c.id IS UNIQUE",
        ]

        indexes = [
            # Indexes for common queries
            "CREATE INDEX creative_status IF NOT EXISTS FOR (c:Creative) ON (c.status)",
            "CREATE INDEX creative_media_type IF NOT EXISTS FOR (c:Creative) ON (c.media_type)",
            "CREATE INDEX hook_confidence IF NOT EXISTS FOR (h:Hook) ON (h.confidence)",
            "CREATE INDEX emotion_primary IF NOT EXISTS FOR (e:Emotion) ON (e.primary_emotion)",

            # MMGraphRAG indexes
            "CREATE INDEX scene_node_type IF NOT EXISTS FOR (s:SceneNode) ON (s.type)",
            "CREATE INDEX text_node_type IF NOT EXISTS FOR (t:TextNode) ON (t.type)",
            "CREATE INDEX text_entity_type IF NOT EXISTS FOR (t:TextEntity) ON (t.type)",
            "CREATE INDEX image_entity_type IF NOT EXISTS FOR (i:ImageEntity) ON (i.type)",
            "CREATE INDEX feature_block_type IF NOT EXISTS FOR (f:FeatureBlock) ON (f.block_type)",

            # Community indexes for global search
            "CREATE INDEX community_level IF NOT EXISTS FOR (c:Community) ON (c.level)",
            "CREATE INDEX community_size IF NOT EXISTS FOR (c:Community) ON (c.size)",
        ]
        
        with self.session() as session:
            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    logger.debug(f"Constraint may already exist: {e}")
            
            for index in indexes:
                try:
                    session.run(index)
                except Exception as e:
                    logger.debug(f"Index may already exist: {e}")
        
        logger.info("Neo4j schema initialized")
    
    def run_query(self, query: str, parameters: Optional[Dict] = None) -> List[Dict]:
        """Execute a Cypher query and return results."""
        with self.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]
    
    def run_write_query(self, query: str, parameters: Optional[Dict] = None) -> Any:
        """Execute a write Cypher query."""
        with self.session() as session:
            result = session.run(query, parameters or {})
            return result.consume()
    
    # Node creation methods
    
    def create_creative_node(
        self,
        creative_id: str,
        file_name: str,
        media_type: str,
        source: str,
        status: str,
        competitor_id: Optional[str] = None,
    ) -> None:
        """Create a Creative node."""
        query = """
        MERGE (c:Creative {id: $id})
        SET c.file_name = $file_name,
            c.media_type = $media_type,
            c.source = $source,
            c.status = $status,
            c.updated_at = datetime()
        """
        self.run_write_query(query, {
            "id": creative_id,
            "file_name": file_name,
            "media_type": media_type,
            "source": source,
            "status": status,
        })
        
        # Link to competitor if exists
        if competitor_id:
            self.link_creative_to_competitor(creative_id, competitor_id)
    
    def create_competitor_node(
        self,
        competitor_id: str,
        name: str,
        website: Optional[str] = None,
    ) -> None:
        """Create a Competitor node."""
        query = """
        MERGE (c:Competitor {id: $id})
        SET c.name = $name,
            c.website = $website,
            c.updated_at = datetime()
        """
        self.run_write_query(query, {
            "id": competitor_id,
            "name": name,
            "website": website,
        })
    
    def create_hook_node(
        self,
        hook_id: str,
        creative_id: str,
        description: str,
        hook_type: Optional[str] = None,
        text_content: Optional[str] = None,
        confidence: float = 1.0,
        timestamp_start: Optional[float] = None,
    ) -> None:
        """Create a Hook node and link to Creative."""
        query = """
        MERGE (h:Hook {id: $hook_id})
        SET h.description = $description,
            h.text_content = $text_content,
            h.confidence = $confidence,
            h.timestamp_start = $timestamp_start
        WITH h
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:STARTS_WITH]->(h)
        """
        self.run_write_query(query, {
            "hook_id": hook_id,
            "creative_id": creative_id,
            "description": description,
            "text_content": text_content,
            "confidence": confidence,
            "timestamp_start": timestamp_start,
        })
        
        # Link to hook type if provided
        if hook_type:
            self.link_to_type_node(hook_id, "Hook", hook_type, "HookType", "IS_TYPE")
    
    def create_speaker_node(
        self,
        speaker_id: str,
        creative_id: str,
        description: str,
        gender: Optional[str] = None,
        age_range: Optional[str] = None,
        role: Optional[str] = None,
        confidence: float = 1.0,
        # Extended visual attributes
        perceived_ethnicity: Optional[str] = None,
        skin_tone: Optional[str] = None,
        body_type: Optional[str] = None,
        hair_color: Optional[str] = None,
        hair_style: Optional[str] = None,
        clothing_style: Optional[str] = None,
        clothing_type: Optional[str] = None,
        clothing_color: Optional[str] = None,
        clothing_description: Optional[str] = None,
        accessories: Optional[list] = None,
        expression_detail: Optional[str] = None,
    ) -> None:
        """Create a Speaker node with detailed visual attributes and link to Creative."""
        query = """
        MERGE (s:Speaker {id: $speaker_id})
        SET s.description = $description,
            s.gender = $gender,
            s.age_range = $age_range,
            s.confidence = $confidence,
            s.perceived_ethnicity = $perceived_ethnicity,
            s.skin_tone = $skin_tone,
            s.body_type = $body_type,
            s.hair_color = $hair_color,
            s.hair_style = $hair_style,
            s.clothing_style = $clothing_style,
            s.clothing_type = $clothing_type,
            s.clothing_color = $clothing_color,
            s.clothing_description = $clothing_description,
            s.accessories = $accessories,
            s.expression_detail = $expression_detail
        WITH s
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:FEATURES]->(s)
        """
        self.run_write_query(query, {
            "speaker_id": speaker_id,
            "creative_id": creative_id,
            "description": description,
            "gender": gender,
            "age_range": age_range,
            "confidence": confidence,
            "perceived_ethnicity": perceived_ethnicity,
            "skin_tone": skin_tone,
            "body_type": body_type,
            "hair_color": hair_color,
            "hair_style": hair_style,
            "clothing_style": clothing_style,
            "clothing_type": clothing_type,
            "clothing_color": clothing_color,
            "clothing_description": clothing_description,
            "accessories": accessories or [],
            "expression_detail": expression_detail,
        })
        
        # Link to role if provided
        if role:
            self.link_to_type_node(speaker_id, "Speaker", role, "SpeakerRole", "HAS_ROLE")
    
    def create_object_node(
        self,
        object_id: str,
        creative_id: str,
        description: str,
        object_type: Optional[str] = None,
        brand: Optional[str] = None,
        confidence: float = 1.0,
        # Extended visual attributes
        color: Optional[str] = None,
        secondary_color: Optional[str] = None,
        material: Optional[str] = None,
        size: Optional[str] = None,
        condition: Optional[str] = None,
        prominence: Optional[str] = None,
        position: Optional[str] = None,
        interacted_by: Optional[str] = None,
        interaction_type: Optional[str] = None,
    ) -> None:
        """Create an Object node with detailed visual attributes and link to Creative."""
        query = """
        MERGE (o:Object {id: $object_id})
        SET o.description = $description,
            o.brand = $brand,
            o.confidence = $confidence,
            o.color = $color,
            o.secondary_color = $secondary_color,
            o.material = $material,
            o.size = $size,
            o.condition = $condition,
            o.prominence = $prominence,
            o.position = $position,
            o.interacted_by = $interacted_by,
            o.interaction_type = $interaction_type
        WITH o
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:SHOWS]->(o)
        """
        self.run_write_query(query, {
            "object_id": object_id,
            "creative_id": creative_id,
            "description": description,
            "brand": brand,
            "confidence": confidence,
            "color": color,
            "secondary_color": secondary_color,
            "material": material,
            "size": size,
            "condition": condition,
            "prominence": prominence,
            "position": position,
            "interacted_by": interacted_by,
            "interaction_type": interaction_type,
        })
        
        # Link to object type if provided
        if object_type:
            self.link_to_type_node(object_id, "Object", object_type, "ObjectType", "IS_TYPE")
    
    def create_emotion_node(
        self,
        emotion_id: str,
        creative_id: str,
        description: str,
        primary_emotion: str,
        intensity: Optional[str] = None,
        confidence: float = 1.0,
    ) -> None:
        """Create an Emotion node and link to Creative."""
        query = """
        MERGE (e:Emotion {id: $emotion_id})
        SET e.description = $description,
            e.primary_emotion = $primary_emotion,
            e.intensity = $intensity,
            e.confidence = $confidence
        WITH e
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:EVOKES]->(e)
        """
        self.run_write_query(query, {
            "emotion_id": emotion_id,
            "creative_id": creative_id,
            "description": description,
            "primary_emotion": primary_emotion,
            "intensity": intensity,
            "confidence": confidence,
        })
        
        # Link to emotion type
        self.link_to_type_node(emotion_id, "Emotion", primary_emotion, "EmotionType", "IS_TYPE")
    
    def create_cta_node(
        self,
        cta_id: str,
        creative_id: str,
        description: str,
        text_content: Optional[str] = None,
        cta_type: Optional[str] = None,
        urgency_level: Optional[str] = None,
        confidence: float = 1.0,
    ) -> None:
        """Create a CTA node and link to Creative."""
        query = """
        MERGE (cta:CTA {id: $cta_id})
        SET cta.description = $description,
            cta.text_content = $text_content,
            cta.urgency_level = $urgency_level,
            cta.confidence = $confidence
        WITH cta
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:ENDS_WITH]->(cta)
        """
        self.run_write_query(query, {
            "cta_id": cta_id,
            "creative_id": creative_id,
            "description": description,
            "text_content": text_content,
            "urgency_level": urgency_level,
            "confidence": confidence,
        })
        
        # Link to CTA type if provided
        if cta_type:
            self.link_to_type_node(cta_id, "CTA", cta_type, "CTAType", "IS_TYPE")
    
    def create_scenario_node(
        self,
        scenario_id: str,
        creative_id: str,
        description: str,
        setting: Optional[str] = None,
        narrative_type: Optional[str] = None,
        confidence: float = 1.0,
    ) -> None:
        """Create a Scenario node and link to Creative."""
        query = """
        MERGE (s:Scenario {id: $scenario_id})
        SET s.description = $description,
            s.setting = $setting,
            s.narrative_type = $narrative_type,
            s.confidence = $confidence
        WITH s
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:HAS_SCENARIO]->(s)
        """
        self.run_write_query(query, {
            "scenario_id": scenario_id,
            "creative_id": creative_id,
            "description": description,
            "setting": setting,
            "narrative_type": narrative_type,
            "confidence": confidence,
        })
    
    def create_context_node(
        self,
        context_id: str,
        creative_id: str,
        description: str,
        location_type: Optional[str] = None,
        mood: Optional[str] = None,
        lighting: Optional[str] = None,
        confidence: float = 1.0,
        # Extended attributes
        color_scheme: Optional[str] = None,
        indoor_outdoor: Optional[str] = None,
        time_of_day: Optional[str] = None,
        weather: Optional[str] = None,
        season: Optional[str] = None,
        room_type: Optional[str] = None,
        decor_style: Optional[str] = None,
        camera_angle: Optional[str] = None,
        shot_type: Optional[str] = None,
    ) -> None:
        """Create a Context node with detailed attributes and link to Creative."""
        query = """
        MERGE (ctx:Context {id: $context_id})
        SET ctx.description = $description,
            ctx.location_type = $location_type,
            ctx.mood = $mood,
            ctx.lighting = $lighting,
            ctx.confidence = $confidence,
            ctx.color_scheme = $color_scheme,
            ctx.indoor_outdoor = $indoor_outdoor,
            ctx.time_of_day = $time_of_day,
            ctx.weather = $weather,
            ctx.season = $season,
            ctx.room_type = $room_type,
            ctx.decor_style = $decor_style,
            ctx.camera_angle = $camera_angle,
            ctx.shot_type = $shot_type
        WITH ctx
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:SET_IN]->(ctx)
        """
        self.run_write_query(query, {
            "context_id": context_id,
            "creative_id": creative_id,
            "description": description,
            "location_type": location_type,
            "mood": mood,
            "lighting": lighting,
            "confidence": confidence,
            "color_scheme": color_scheme,
            "indoor_outdoor": indoor_outdoor,
            "time_of_day": time_of_day,
            "weather": weather,
            "season": season,
            "room_type": room_type,
            "decor_style": decor_style,
            "camera_angle": camera_angle,
            "shot_type": shot_type,
        })
        
        # Link to setting type if provided
        if location_type:
            self.link_to_type_node(context_id, "Context", location_type, "SettingType", "IS_TYPE")
    
    # Relationship methods
    
    def link_creative_to_competitor(self, creative_id: str, competitor_id: str) -> None:
        """Link a Creative to a Competitor."""
        query = """
        MATCH (c:Creative {id: $creative_id})
        MATCH (comp:Competitor {id: $competitor_id})
        MERGE (c)-[:BY_COMPETITOR]->(comp)
        """
        self.run_write_query(query, {
            "creative_id": creative_id,
            "competitor_id": competitor_id,
        })
    
    def link_to_type_node(
        self,
        source_id: str,
        source_label: str,
        type_id: str,
        type_label: str,
        relationship: str,
    ) -> None:
        """Link a node to its type node (taxonomy)."""
        query = f"""
        MERGE (t:{type_label} {{id: $type_id}})
        WITH t
        MATCH (s:{source_label} {{id: $source_id}})
        MERGE (s)-[:{relationship}]->(t)
        """
        self.run_write_query(query, {
            "source_id": source_id,
            "type_id": type_id,
        })
    
    def link_hook_to_emotion(self, hook_id: str, emotion_id: str) -> None:
        """Link a Hook to an Emotion it evokes."""
        query = """
        MATCH (h:Hook {id: $hook_id})
        MATCH (e:Emotion {id: $emotion_id})
        MERGE (h)-[:EVOKES]->(e)
        """
        self.run_write_query(query, {
            "hook_id": hook_id,
            "emotion_id": emotion_id,
        })
    
    def link_speaker_to_object(self, speaker_id: str, object_id: str) -> None:
        """Link a Speaker to an Object they use."""
        query = """
        MATCH (s:Speaker {id: $speaker_id})
        MATCH (o:Object {id: $object_id})
        MERGE (s)-[:USES]->(o)
        """
        self.run_write_query(query, {
            "speaker_id": speaker_id,
            "object_id": object_id,
        })
    
    # Cross-creative linking methods
    
    def link_similar_scene_nodes(
        self,
        source_node_id: str,
        target_node_id: str,
        similarity_score: float,
    ) -> None:
        """Create a SIMILAR_TO relationship between two SceneNodes."""
        query = """
        MATCH (s1:SceneNode {id: $source_id})
        MATCH (s2:SceneNode {id: $target_id})
        MERGE (s1)-[r:SIMILAR_TO]->(s2)
        SET r.similarity_score = $score,
            r.created_at = datetime()
        """
        self.run_write_query(query, {
            "source_id": source_node_id,
            "target_id": target_node_id,
            "score": similarity_score,
        })
    
    def get_similar_scene_nodes(
        self,
        node_id: str,
        limit: int = 10,
    ) -> List[Dict]:
        """Get scene nodes similar to a given node."""
        query = """
        MATCH (s1:SceneNode {id: $node_id})-[r:SIMILAR_TO]->(s2:SceneNode)
        MATCH (s2)<-[:HAS_SCENE_ELEMENT]-(c:Creative)
        RETURN s2.id as node_id, s2.label as label, s2.type as node_type,
               r.similarity_score as score, c.id as creative_id, c.file_name as file_name
        ORDER BY r.similarity_score DESC
        LIMIT $limit
        """
        return self.run_query(query, {
            "node_id": node_id,
            "limit": limit,
        })
    
    # Delete methods
    
    def delete_creative_subgraph(self, creative_id: str) -> None:
        """Delete a Creative and all its connected nodes."""
        query = """
        MATCH (c:Creative {id: $creative_id})
        OPTIONAL MATCH (c)-[r1]->(n)
        WHERE n:Hook OR n:Speaker OR n:Object OR n:Emotion OR n:CTA OR n:Scenario OR n:Context OR n:SceneNode
        DETACH DELETE n
        DETACH DELETE c
        """
        self.run_write_query(query, {"creative_id": creative_id})
    
    # Query methods for analysis
    
    def get_creative_subgraph(self, creative_id: str) -> List[Dict]:
        """Get the full subgraph for a creative."""
        query = """
        MATCH (c:Creative {id: $creative_id})
        OPTIONAL MATCH (c)-[r]->(n)
        RETURN c, type(r) as relationship, n
        """
        return self.run_query(query, {"creative_id": creative_id})
    
    def get_competitor_patterns(self, competitor_id: str) -> List[Dict]:
        """Get patterns for a specific competitor."""
        query = """
        MATCH (comp:Competitor {id: $competitor_id})<-[:BY_COMPETITOR]-(c:Creative)
        OPTIONAL MATCH (c)-[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
        OPTIONAL MATCH (c)-[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType)
        RETURN ht.id as hook_type, et.id as emotion_type, count(c) as count
        ORDER BY count DESC
        """
        return self.run_query(query, {"competitor_id": competitor_id})
    
    def get_graph_stats(self) -> Dict:
        """Get statistics about the graph."""
        query = """
        MATCH (n)
        WITH labels(n) as labels, count(*) as count
        RETURN labels[0] as label, count
        ORDER BY count DESC
        """
        results = self.run_query(query)
        return {r["label"]: r["count"] for r in results}
    
    # =========================================================================
    # UNIFIED SEMANTIC GRAPH METHODS
    # =========================================================================
    
    def create_unified_node(
        self,
        creative_id: str,
        node_id: str,
        node_type: str,
        label: str,
        properties: Dict,
    ) -> None:
        """
        Create a unified semantic node with dynamic labels.
        
        The node will have labels: UnifiedNode, <node_type> (e.g., SPEAKER, OBJECT)
        This allows queries like:
        - MATCH (n:SPEAKER) WHERE n.clothing_color = 'red'
        - MATCH (n:UnifiedNode) WHERE n.type = 'SPEAKER'
        """
        # Build property string dynamically
        prop_keys = list(properties.keys())
        set_clauses = ", ".join([f"n.{k} = ${k}" for k in prop_keys])
        
        query = f"""
        MERGE (n:UnifiedNode:{node_type} {{id: $node_id}})
        SET {set_clauses}
        WITH n
        MATCH (c:Creative {{id: $creative_id}})
        MERGE (c)-[:HAS_ELEMENT]->(n)
        """
        
        params = {"node_id": node_id, "creative_id": creative_id, **properties}
        self.run_write_query(query, params)
    
    def create_semantic_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        properties: Optional[Dict] = None,
    ) -> None:
        """
        Create a relationship between two unified nodes.
        
        Uses dynamic relationship type for queries like:
        - MATCH (s:SPEAKER)-[:HOLDS]->(o:OBJECT)
        """
        props = properties or {}
        
        if props:
            prop_keys = list(props.keys())
            set_clause = "SET " + ", ".join([f"r.{k} = ${k}" for k in prop_keys])
        else:
            set_clause = ""
        
        query = f"""
        MATCH (s:UnifiedNode {{id: $source_id}})
        MATCH (t:UnifiedNode {{id: $target_id}})
        MERGE (s)-[r:{relation_type}]->(t)
        {set_clause}
        """
        
        params = {"source_id": source_id, "target_id": target_id, **props}
        self.run_write_query(query, params)
    
    def save_semantic_graph(
        self,
        creative_id: str,
        nodes: List[Dict],
        edges: List[Dict],
        metadata: Optional[Dict] = None,
    ) -> Dict[str, int]:
        """
        Save a complete semantic graph to Neo4j.
        
        Args:
            creative_id: Creative this graph belongs to
            nodes: List of node dicts with id, type, and properties
            edges: List of edge dicts with source, target, relation
            metadata: Optional creative-level metadata
            
        Returns:
            Stats about created nodes and edges
        """
        stats = {"nodes": 0, "edges": 0}
        
        # Update creative with metadata
        if metadata:
            meta_props = ", ".join([f"c.{k} = ${k}" for k in metadata.keys()])
            self.run_write_query(
                f"MATCH (c:Creative {{id: $cid}}) SET {meta_props}",
                {"cid": creative_id, **metadata}
            )
        
        # Create nodes
        for node in nodes:
            node_id = node.get("id")
            node_type = node.get("type", "OBJECT")
            label = node.get("label", "Unknown")
            
            # Flatten properties
            props = {
                "label": label,
                "type": node_type,
            }
            
            # Add all other properties
            for key, value in node.items():
                if key not in ("id", "type") and value is not None:
                    if isinstance(value, dict):
                        # Flatten nested dicts
                        for sub_key, sub_val in value.items():
                            if sub_val is not None:
                                props[sub_key] = sub_val
                    elif isinstance(value, list):
                        props[key] = value
                    else:
                        props[key] = value
            
            self.create_unified_node(creative_id, node_id, node_type, label, props)
            stats["nodes"] += 1
        
        # Create edges
        for edge in edges:
            source = edge.get("source")
            target = edge.get("target")
            relation = edge.get("relation", "RELATED_TO")
            
            edge_props = {
                k: v for k, v in edge.items() 
                if k not in ("source", "target", "relation") and v is not None
            }
            
            self.create_semantic_edge(source, target, relation, edge_props)
            stats["edges"] += 1
        
        return stats

    def save_paper_mmkg(
        self,
        creative_id: str,
        text_entities: List[Dict[str, Any]],
        text_relations: List[Dict[str, Any]],
        image_entities: List[Dict[str, Any]],
        image_relations: List[Dict[str, Any]],
        feature_blocks: List[Dict[str, Any]],
        block_links: List[Dict[str, Any]],
        global_entity: Optional[Dict[str, Any]] = None,
        aligned_pairs: Optional[List[Dict[str, Any]]] = None,
        enhanced_entities: Optional[Dict[str, str]] = None,
    ) -> Dict[str, int]:
        """
        Save a paper-style MMKG graph.

        Creates/updates nodes:
        - TextEntity, ImageEntity, FeatureBlock, ImageGlobal, MMEntity
        and relationships:
        - TEXT_REL, IMAGE_REL, BLOCK_OF, REFERS_TO, ALIGNED_TO, ENHANCED_BY,
          GLOBAL_OF, CONTAINS_ENTITY, MERGED_AS, HAS_MM_ENTITY.
        """
        stats = {
            "text_entities": 0,
            "image_entities": 0,
            "feature_blocks": 0,
            "text_relations": 0,
            "image_relations": 0,
            "block_links": 0,
            "aligned_pairs": 0,
            "mm_entities": 0,
            "global_entities": 0,
        }

        # Text entities
        for entity in text_entities:
            query = """
            MERGE (t:TextEntity {id: $id})
            SET t.name = $name,
                t.type = $type,
                t.description = $description,
                t.source_chunk = $source_chunk,
                t.updated_at = datetime()
            WITH t
            MATCH (c:Creative {id: $creative_id})
            MERGE (c)-[:HAS_TEXT_ENTITY]->(t)
            """
            self.run_write_query(query, {
                "id": entity.get("id"),
                "name": entity.get("name", entity.get("label", "")),
                "type": entity.get("type", "entity"),
                "description": entity.get("description", ""),
                "source_chunk": entity.get("source_chunk", ""),
                "creative_id": creative_id,
            })
            stats["text_entities"] += 1

        # Image entities
        for entity in image_entities:
            query = """
            MERGE (i:ImageEntity {id: $id})
            SET i.label = $label,
                i.type = $type,
                i.description = $description,
                i.attributes = $attributes,
                i.updated_at = datetime()
            WITH i
            MATCH (c:Creative {id: $creative_id})
            MERGE (c)-[:HAS_IMAGE_ENTITY]->(i)
            """
            raw_attrs = entity.get("attributes", {})
            attrs_str = json.dumps(raw_attrs, default=str) if isinstance(raw_attrs, dict) else str(raw_attrs)
            self.run_write_query(query, {
                "id": entity.get("id"),
                "label": entity.get("label", entity.get("name", "")),
                "type": entity.get("type", "entity"),
                "description": entity.get("description", ""),
                "attributes": attrs_str,
                "creative_id": creative_id,
            })
            stats["image_entities"] += 1

        # Feature blocks
        for block in feature_blocks:
            query = """
            MERGE (f:FeatureBlock {id: $id})
            SET f.label = $label,
                f.block_type = $block_type,
                f.description = $description,
                f.timestamp_start = $timestamp_start,
                f.timestamp_end = $timestamp_end,
                f.source_ref = $source_ref,
                f.bbox = $bbox,
                f.frame_index = $frame_index,
                f.track_id = $track_id,
                f.modality = $modality,
                f.evidence_confidence = $evidence_confidence,
                f.image_base64 = $image_base64,
                f.updated_at = datetime()
            WITH f
            MATCH (c:Creative {id: $creative_id})
            MERGE (f)-[:BLOCK_OF]->(c)
            """
            raw_bbox = block.get("bbox")
            bbox_str = json.dumps(raw_bbox, default=str) if isinstance(raw_bbox, dict) else raw_bbox
            self.run_write_query(query, {
                "id": block.get("id"),
                "label": block.get("label", ""),
                "block_type": block.get("block_type", "segment"),
                "description": block.get("description", ""),
                "timestamp_start": block.get("timestamp_start"),
                "timestamp_end": block.get("timestamp_end"),
                "source_ref": block.get("source_ref"),
                "bbox": bbox_str,
                "frame_index": block.get("frame_index"),
                "track_id": block.get("track_id"),
                "modality": block.get("modality", "visual"),
                "evidence_confidence": block.get("evidence_confidence", 1.0),
                "image_base64": block.get("image_base64"),
                "creative_id": creative_id,
            })
            stats["feature_blocks"] += 1

        # Text relations
        for rel in text_relations:
            query = """
            MATCH (s:TextEntity {id: $source})
            MATCH (t:TextEntity {id: $target})
            MERGE (s)-[r:TEXT_REL {rel_kind: $rel_kind}]->(t)
            SET r.weight = $weight,
                r.description = $description
            """
            self.run_write_query(query, {
                "source": rel.get("source"),
                "target": rel.get("target"),
                "rel_kind": rel.get("relation", "RELATED"),
                "weight": rel.get("weight", 1.0),
                "description": rel.get("description", ""),
            })
            stats["text_relations"] += 1

        # Image relations
        for rel in image_relations:
            query = """
            MATCH (s:ImageEntity {id: $source})
            MATCH (t:ImageEntity {id: $target})
            MERGE (s)-[r:IMAGE_REL {rel_kind: $rel_kind}]->(t)
            SET r.weight = $weight,
                r.description = $description
            """
            self.run_write_query(query, {
                "source": rel.get("source"),
                "target": rel.get("target"),
                "rel_kind": rel.get("relation", "RELATED"),
                "weight": rel.get("weight", 1.0),
                "description": rel.get("description", ""),
            })
            stats["image_relations"] += 1

        visual_to_mm_ids: Dict[str, List[str]] = {}
        for pair in aligned_pairs or []:
            visual_id = pair.get("visual_id")
            text_id = pair.get("text_id")
            if not visual_id or not text_id:
                continue
            mm_id = pair.get("mm_entity_id", f"mm_{visual_id}_{text_id}")
            visual_to_mm_ids.setdefault(visual_id, []).append(mm_id)

        # Feature block -> image entity links + evidence links
        for link in block_links:
            query = """
            MATCH (f:FeatureBlock {id: $block_id})
            MATCH (i:ImageEntity {id: $entity_id})
            MERGE (f)-[r:REFERS_TO]->(i)
            SET r.confidence = $confidence,
                r.method = $method,
                r.evidence_ref = $evidence_ref
            MERGE (f)-[e:EVIDENCE_FOR]->(i)
            SET e.confidence = $confidence,
                e.method = $method,
                e.evidence_ref = $evidence_ref
            """
            self.run_write_query(query, {
                "block_id": link.get("block_id"),
                "entity_id": link.get("entity_id"),
                "confidence": link.get("confidence", 1.0),
                "method": link.get("method", "block_linking"),
                "evidence_ref": link.get("evidence_ref"),
            })

            for mm_id in visual_to_mm_ids.get(link.get("entity_id"), []):
                mm_query = """
                MATCH (f:FeatureBlock {id: $block_id})
                MATCH (m:MMEntity {id: $mm_id})
                MERGE (f)-[e:EVIDENCE_FOR]->(m)
                SET e.confidence = $confidence,
                    e.method = $method,
                    e.evidence_ref = $evidence_ref
                """
                self.run_write_query(mm_query, {
                    "block_id": link.get("block_id"),
                    "mm_id": mm_id,
                    "confidence": link.get("confidence", 1.0),
                    "method": link.get("method", "block_linking"),
                    "evidence_ref": link.get("evidence_ref"),
                })

            stats["block_links"] += 1

        # Global image entity
        if global_entity:
            query = """
            MERGE (g:ImageGlobal {id: $id})
            SET g.scene_description = $scene_description,
                g.main_subject = $main_subject,
                g.scene_type = $scene_type,
                g.mood = $mood,
                g.visual_style = $visual_style,
                g.dominant_colors = $dominant_colors,
                g.aligned_text_entity_id = $aligned_text_entity_id,
                g.alignment_confidence = $alignment_confidence,
                g.source = $source,
                g.updated_at = datetime()
            WITH g
            MATCH (c:Creative {id: $creative_id})
            MERGE (g)-[:GLOBAL_OF]->(c)
            """
            self.run_write_query(query, {
                "id": global_entity.get("id"),
                "scene_description": global_entity.get("scene_description", ""),
                "main_subject": global_entity.get("main_subject"),
                "scene_type": global_entity.get("scene_type"),
                "mood": global_entity.get("mood"),
                "visual_style": global_entity.get("visual_style"),
                "dominant_colors": global_entity.get("dominant_colors", []),
                "aligned_text_entity_id": global_entity.get("aligned_text_entity_id"),
                "alignment_confidence": global_entity.get("alignment_confidence", 0.0),
                "source": global_entity.get("source", "unknown"),
                "creative_id": creative_id,
            })
            stats["global_entities"] += 1

            aligned_text_entity_id = global_entity.get("aligned_text_entity_id")
            alignment_confidence = float(global_entity.get("alignment_confidence", 0.0) or 0.0)

            # Paper UPDATE step: connect global visual context to text context.
            if aligned_text_entity_id:
                align_global_query = """
                MATCH (g:ImageGlobal {id: $global_id})
                MERGE (t:TextEntity {id: $text_id})
                ON CREATE SET
                    t.name = $fallback_name,
                    t.type = 'global_context',
                    t.description = $fallback_description,
                    t.source_chunk = 'global_entity_alignment',
                    t.updated_at = datetime()
                WITH g, t
                MATCH (c:Creative {id: $creative_id})
                MERGE (c)-[:HAS_TEXT_ENTITY]->(t)
                MERGE (g)-[r:ALIGNED_TO]->(t)
                SET r.score = $score,
                    r.source = 'global_entity_update'
                """
                self.run_write_query(align_global_query, {
                    "global_id": global_entity.get("id"),
                    "text_id": aligned_text_entity_id,
                    "creative_id": creative_id,
                    "score": alignment_confidence,
                    "fallback_name": global_entity.get("main_subject") or "global_context",
                    "fallback_description": global_entity.get("scene_description", ""),
                })
            else:
                fallback_text_id = f"tkg_global_{creative_id}"
                fallback_align_query = """
                MATCH (g:ImageGlobal {id: $global_id})
                MERGE (t:TextEntity {id: $text_id})
                ON CREATE SET
                    t.name = $name,
                    t.type = 'global_context',
                    t.description = $description,
                    t.source_chunk = 'global_entity_fallback',
                    t.updated_at = datetime()
                WITH g, t
                MATCH (c:Creative {id: $creative_id})
                MERGE (c)-[:HAS_TEXT_ENTITY]->(t)
                MERGE (g)-[r:ALIGNED_TO]->(t)
                SET r.score = $score,
                    r.source = 'global_entity_fallback',
                    g.aligned_text_entity_id = $text_id,
                    g.alignment_confidence = $score
                """
                fallback_score = 0.45
                self.run_write_query(fallback_align_query, {
                    "global_id": global_entity.get("id"),
                    "text_id": fallback_text_id,
                    "creative_id": creative_id,
                    "name": global_entity.get("main_subject") or "global_context",
                    "description": global_entity.get("scene_description", ""),
                    "score": fallback_score,
                })

            # Link global entity to its constituent local entities
            for local_id in global_entity.get("local_entity_ids", []):
                link_query = """
                MATCH (g:ImageGlobal {id: $global_id})
                OPTIONAL MATCH (ie:ImageEntity {id: $local_id})
                OPTIONAL MATCH (te:TextEntity {id: $local_id})
                WITH g, coalesce(ie, te) AS local
                WHERE local IS NOT NULL
                MERGE (g)-[:CONTAINS_ENTITY]->(local)
                """
                self.run_write_query(link_query, {
                    "global_id": global_entity.get("id"),
                    "local_id": local_id,
                })

        # Cross-modal alignments + merged entities
        for pair in aligned_pairs or []:
            visual_id = pair.get("visual_id")
            text_id = pair.get("text_id")
            score = pair.get("score", 0.0)
            mm_id = pair.get("mm_entity_id", f"mm_{visual_id}_{text_id}")

            align_query = """
            MATCH (i:ImageEntity {id: $visual_id})
            MATCH (t:TextEntity {id: $text_id})
            MERGE (i)-[r:ALIGNED_TO]->(t)
            SET r.score = $score
            """
            self.run_write_query(align_query, {
                "visual_id": visual_id,
                "text_id": text_id,
                "score": score,
            })
            stats["aligned_pairs"] += 1

            merge_query = """
            MERGE (m:MMEntity {id: $mm_id})
            SET m.visual_id = $visual_id,
                m.text_id = $text_id,
                m.alignment_score = $score,
                m.updated_at = datetime()
            WITH m
            MATCH (i:ImageEntity {id: $visual_id})
            MATCH (t:TextEntity {id: $text_id})
            MATCH (c:Creative {id: $creative_id})
            MERGE (i)-[:MERGED_AS]->(m)
            MERGE (t)-[:MERGED_AS]->(m)
            MERGE (c)-[:HAS_MM_ENTITY]->(m)
            """
            self.run_write_query(merge_query, {
                "mm_id": mm_id,
                "visual_id": visual_id,
                "text_id": text_id,
                "score": score,
                "creative_id": creative_id,
            })
            stats["mm_entities"] += 1

        # Enhanced visual entities
        for entity_id, enhanced_description in (enhanced_entities or {}).items():
            enhance_query = """
            MATCH (i:ImageEntity {id: $entity_id})
            SET i.enhanced_description = $enhanced_description
            WITH i
            MATCH (c:Creative {id: $creative_id})
            MERGE (i)-[:ENHANCED_BY]->(c)
            """
            self.run_write_query(enhance_query, {
                "entity_id": entity_id,
                "enhanced_description": enhanced_description,
                "creative_id": creative_id,
            })

        return stats
    
    def query_speakers_by_attributes(
        self,
        clothing_color: Optional[str] = None,
        gender: Optional[str] = None,
        hair_color: Optional[str] = None,
    ) -> List[Dict]:
        """
        Query speakers by visual attributes.
        
        Now uses unified nodes with direct attribute access.
        """
        conditions = ["n:SPEAKER"]
        params = {}
        
        if clothing_color:
            conditions.append("(n.clothing_color CONTAINS $clothing_color OR n.clothing_description CONTAINS $clothing_color)")
            params["clothing_color"] = clothing_color.lower()
        
        if gender:
            conditions.append("n.gender = $gender")
            params["gender"] = gender.lower()
        
        if hair_color:
            conditions.append("n.hair_color CONTAINS $hair_color")
            params["hair_color"] = hair_color.lower()
        
        where_clause = " AND ".join(conditions)
        
        query = f"""
        MATCH (c:Creative)-[:HAS_ELEMENT]->(n:UnifiedNode)
        WHERE {where_clause}
        RETURN c.id as creative_id,
               c.file_name as file_name,
               n.id as speaker_id,
               n.label as speaker_label,
               n.clothing_color as clothing_color,
               n.clothing_description as clothing_description,
               n.gender as gender,
               n.hair_color as hair_color
        """
        
        return self.run_query(query, params)
    
    def find_interactions(
        self,
        speaker_attribute: Optional[str] = None,
        object_type: Optional[str] = None,
        relation: str = "HOLDS",
    ) -> List[Dict]:
        """
        Find speaker-object interactions.
        
        Example: "speakers holding phones"
        """
        speaker_cond = ""
        object_cond = ""
        params = {"relation": relation}
        
        if speaker_attribute:
            speaker_cond = f"AND (s.clothing_color CONTAINS $speaker_attr OR s.label CONTAINS $speaker_attr)"
            params["speaker_attr"] = speaker_attribute.lower()
        
        if object_type:
            object_cond = f"AND (o.category CONTAINS $object_type OR o.label CONTAINS $object_type)"
            params["object_type"] = object_type.lower()
        
        query = f"""
        MATCH (c:Creative)-[:HAS_ELEMENT]->(s:SPEAKER)
        MATCH (s)-[r:{relation}]->(o:OBJECT)
        WHERE 1=1 {speaker_cond} {object_cond}
        RETURN c.id as creative_id,
               s.label as speaker,
               s.clothing_color as speaker_clothing,
               r as relation,
               o.label as object,
               o.brand as object_brand
        """
        
        return self.run_query(query, params)


# Singleton instance
_neo4j_client: Optional[Neo4jClient] = None


def get_neo4j_client() -> Neo4jClient:
    """Get the Neo4j client singleton."""
    global _neo4j_client
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    return _neo4j_client
