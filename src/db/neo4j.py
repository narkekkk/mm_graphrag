"""Neo4j graph database client and operations."""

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
    ) -> None:
        """Create a Speaker node and link to Creative."""
        query = """
        MERGE (s:Speaker {id: $speaker_id})
        SET s.description = $description,
            s.gender = $gender,
            s.age_range = $age_range,
            s.confidence = $confidence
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
    ) -> None:
        """Create an Object node and link to Creative."""
        query = """
        MERGE (o:Object {id: $object_id})
        SET o.description = $description,
            o.brand = $brand,
            o.confidence = $confidence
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
    ) -> None:
        """Create a Context node and link to Creative."""
        query = """
        MERGE (ctx:Context {id: $context_id})
        SET ctx.description = $description,
            ctx.location_type = $location_type,
            ctx.mood = $mood,
            ctx.lighting = $lighting,
            ctx.confidence = $confidence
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
    
    # Delete methods
    
    def delete_creative_subgraph(self, creative_id: str) -> None:
        """Delete a Creative and all its connected nodes."""
        query = """
        MATCH (c:Creative {id: $creative_id})
        OPTIONAL MATCH (c)-[r1]->(n)
        WHERE n:Hook OR n:Speaker OR n:Object OR n:Emotion OR n:CTA OR n:Scenario OR n:Context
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


# Singleton instance
_neo4j_client: Optional[Neo4jClient] = None


def get_neo4j_client() -> Neo4jClient:
    """Get the Neo4j client singleton."""
    global _neo4j_client
    if _neo4j_client is None:
        _neo4j_client = Neo4jClient()
    return _neo4j_client

