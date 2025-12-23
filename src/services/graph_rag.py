"""GraphRAG service for natural language queries over the knowledge graph."""

import json
from typing import Any, Dict, List, Optional

import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


# Graph schema description for LLM
GRAPH_SCHEMA = """
## Knowledge Graph Schema

### Node Types:
- Creative: {id, file_name, media_type, source, status}
- Competitor: {id, name, website}
- Hook: {id, description, text_content, confidence, timestamp_start}
- Speaker: {id, description, gender, age_range, confidence}
- Object: {id, description, brand, confidence}
- Emotion: {id, description, primary_emotion, intensity, confidence}
- CTA: {id, description, text_content, urgency_level, confidence}
- Scenario: {id, description, setting, narrative_type, confidence}
- Context: {id, description, location_type, mood, lighting, confidence}

### Type Nodes (Taxonomy):
- HookType: {id} - e.g., HOOK_QUESTION_DIRECT, HOOK_EMOTION_SHOCK
- EmotionType: {id} - e.g., JOY, FEAR, CURIOSITY, FOMO
- ObjectType: {id} - e.g., SMARTPHONE, COSMETICS, FOOD_PREPARED
- SpeakerRole: {id} - e.g., ROLE_PRESENTER, ROLE_USER, ROLE_EXPERT
- SettingType: {id} - e.g., SETTING_HOME, SETTING_STUDIO, SETTING_OUTDOOR_NATURE
- CTAType: {id} - e.g., CTA_SHOP_NOW, CTA_LEARN_MORE, CTA_FREE_TRIAL

### Relationships:
- (Creative)-[:STARTS_WITH]->(Hook)
- (Creative)-[:FEATURES]->(Speaker)
- (Creative)-[:SHOWS]->(Object)
- (Creative)-[:EVOKES]->(Emotion)
- (Creative)-[:ENDS_WITH]->(CTA)
- (Creative)-[:HAS_SCENARIO]->(Scenario)
- (Creative)-[:SET_IN]->(Context)
- (Creative)-[:BY_COMPETITOR]->(Competitor)
- (Hook)-[:IS_TYPE]->(HookType)
- (Hook)-[:EVOKES]->(Emotion)
- (Speaker)-[:HAS_ROLE]->(SpeakerRole)
- (Speaker)-[:USES]->(Object)
- (Object)-[:IS_TYPE]->(ObjectType)
- (Emotion)-[:IS_TYPE]->(EmotionType)
- (CTA)-[:IS_TYPE]->(CTAType)
- (Context)-[:IS_TYPE]->(SettingType)
"""

CYPHER_GENERATION_PROMPT = """You are a Cypher query expert for Neo4j. Generate a Cypher query to answer the user's question about advertising creatives.

{schema}

## Rules:
1. Use only the node types and relationships defined in the schema
2. Always return relevant properties, not just counts
3. Use OPTIONAL MATCH for paths that might not exist
4. Limit results to prevent overwhelming output (max 20 unless specifically asked for more)
5. Use aggregations (count, collect) when asking about patterns or frequencies
6. For competitor comparisons, group results by competitor

## Examples:

Question: "What hook types does competitor X use most?"
Cypher:
```cypher
MATCH (comp:Competitor {{name: "X"}})<-[:BY_COMPETITOR]-(c:Creative)
      -[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
RETURN ht.id as hook_type, count(*) as usage_count
ORDER BY usage_count DESC
LIMIT 10
```

Question: "Show me creatives that use fear-based emotions"
Cypher:
```cypher
MATCH (c:Creative)-[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType {{id: "FEAR"}})
RETURN c.id, c.file_name, e.description, e.intensity
LIMIT 20
```

Question: "What objects appear most often with female speakers?"
Cypher:
```cypher
MATCH (c:Creative)-[:FEATURES]->(s:Speaker {{gender: "female"}})
MATCH (c)-[:SHOWS]->(o:Object)-[:IS_TYPE]->(ot:ObjectType)
RETURN ot.id as object_type, count(*) as count
ORDER BY count DESC
LIMIT 10
```

Question: "Compare hook strategies between competitor A and B"
Cypher:
```cypher
MATCH (comp:Competitor)<-[:BY_COMPETITOR]-(c:Creative)
      -[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
WHERE comp.name IN ["A", "B"]
RETURN comp.name as competitor, ht.id as hook_type, count(*) as count
ORDER BY competitor, count DESC
```

Now generate a Cypher query for this question:
Question: "{question}"

Return ONLY the Cypher query, no explanation. If the question cannot be answered with the schema, return "CANNOT_ANSWER".
"""

ANSWER_GENERATION_PROMPT = """You are an advertising creative analyst. Based on the query results from a knowledge graph, provide a clear and insightful answer.

## Original Question:
{question}

## Query Results:
{results}

## Instructions:
1. Provide a direct answer to the question
2. Highlight key patterns or insights
3. Use specific numbers and examples from the results
4. If results are empty, explain what that means
5. Keep the answer concise but informative (2-4 paragraphs max)
6. If relevant, suggest follow-up questions or actions

Provide your analysis:
"""


class GraphRAGService:
    """Service for natural language queries over the knowledge graph."""
    
    def __init__(self):
        self._neo4j = get_neo4j_client()
        self._model = genai.GenerativeModel(settings.normalizer_model)  # Use Flash for speed
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def generate_cypher(self, question: str) -> str:
        """
        Generate a Cypher query from a natural language question.
        
        Args:
            question: Natural language question about creatives
            
        Returns:
            Cypher query string or "CANNOT_ANSWER"
        """
        prompt = CYPHER_GENERATION_PROMPT.format(
            schema=GRAPH_SCHEMA,
            question=question,
        )
        
        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=500,
                ),
            )
            
            cypher = response.text.strip()
            
            # Clean up the response
            if cypher.startswith("```cypher"):
                cypher = cypher[9:]
            if cypher.startswith("```"):
                cypher = cypher[3:]
            if cypher.endswith("```"):
                cypher = cypher[:-3]
            
            return cypher.strip()
            
        except Exception as e:
            logger.error(f"Failed to generate Cypher: {e}")
            raise
    
    async def execute_query(self, cypher: str) -> List[Dict]:
        """
        Execute a Cypher query and return results.
        
        Args:
            cypher: Cypher query string
            
        Returns:
            List of result records
        """
        if cypher == "CANNOT_ANSWER":
            return []
        
        try:
            return self._neo4j.run_query(cypher)
        except Exception as e:
            logger.error(f"Failed to execute Cypher query: {e}")
            logger.error(f"Query was: {cypher}")
            raise
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def generate_answer(
        self,
        question: str,
        results: List[Dict],
    ) -> str:
        """
        Generate a natural language answer from query results.
        
        Args:
            question: Original question
            results: Query results from Neo4j
            
        Returns:
            Natural language answer
        """
        # Format results for the prompt
        if not results:
            results_str = "No results found."
        else:
            results_str = json.dumps(results[:20], indent=2, default=str)
        
        prompt = ANSWER_GENERATION_PROMPT.format(
            question=question,
            results=results_str,
        )
        
        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=1000,
                ),
            )
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            # Fallback to raw results
            if results:
                return f"Found {len(results)} results. Top result: {results[0]}"
            return "No results found for your query."
    
    async def query(
        self,
        question: str,
        return_cypher: bool = False,
        return_raw_results: bool = False,
    ) -> Dict[str, Any]:
        """
        Full GraphRAG pipeline: question -> Cypher -> results -> answer.
        
        Args:
            question: Natural language question
            return_cypher: Include generated Cypher in response
            return_raw_results: Include raw query results in response
            
        Returns:
            Dict with answer and optional debug info
        """
        logger.info(f"GraphRAG query: {question}")
        
        # Step 1: Generate Cypher
        cypher = await self.generate_cypher(question)
        
        if cypher == "CANNOT_ANSWER":
            return {
                "answer": "I cannot answer this question with the available data. Please rephrase or ask about creative elements, competitors, hooks, emotions, or other aspects captured in the knowledge graph.",
                "success": False,
            }
        
        # Step 2: Execute query
        try:
            results = await self.execute_query(cypher)
        except Exception as e:
            return {
                "answer": f"Error executing query: {str(e)}. The generated query may have syntax issues.",
                "success": False,
                "cypher": cypher if return_cypher else None,
            }
        
        # Step 3: Generate answer
        answer = await self.generate_answer(question, results)
        
        response = {
            "answer": answer,
            "success": True,
            "result_count": len(results),
        }
        
        if return_cypher:
            response["cypher"] = cypher
        
        if return_raw_results:
            response["raw_results"] = results[:50]  # Limit for response size
        
        return response
    
    # Pre-built analytical queries
    
    async def get_hook_distribution(self, competitor_id: Optional[str] = None) -> Dict:
        """Get distribution of hook types."""
        if competitor_id:
            cypher = """
            MATCH (comp:Competitor {id: $competitor_id})<-[:BY_COMPETITOR]-(c:Creative)
                  -[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
            RETURN ht.id as hook_type, count(*) as count
            ORDER BY count DESC
            """
            results = self._neo4j.run_query(cypher, {"competitor_id": competitor_id})
        else:
            cypher = """
            MATCH (c:Creative)-[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
            RETURN ht.id as hook_type, count(*) as count
            ORDER BY count DESC
            """
            results = self._neo4j.run_query(cypher)
        
        return {"hook_distribution": results}
    
    async def get_emotion_patterns(self, competitor_id: Optional[str] = None) -> Dict:
        """Get emotion patterns across creatives."""
        if competitor_id:
            cypher = """
            MATCH (comp:Competitor {id: $competitor_id})<-[:BY_COMPETITOR]-(c:Creative)
                  -[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType)
            RETURN et.id as emotion, count(*) as count, 
                   collect(DISTINCT e.intensity)[0..3] as intensities
            ORDER BY count DESC
            """
            results = self._neo4j.run_query(cypher, {"competitor_id": competitor_id})
        else:
            cypher = """
            MATCH (c:Creative)-[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType)
            RETURN et.id as emotion, count(*) as count,
                   collect(DISTINCT e.intensity)[0..3] as intensities
            ORDER BY count DESC
            """
            results = self._neo4j.run_query(cypher)
        
        return {"emotion_patterns": results}
    
    async def get_hook_emotion_correlation(self) -> Dict:
        """Find which hook types correlate with which emotions."""
        cypher = """
        MATCH (h:Hook)-[:IS_TYPE]->(ht:HookType)
        MATCH (h)-[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType)
        RETURN ht.id as hook_type, et.id as emotion, count(*) as count
        ORDER BY count DESC
        LIMIT 20
        """
        results = self._neo4j.run_query(cypher)
        return {"hook_emotion_correlation": results}
    
    async def get_competitor_comparison(self, competitor_ids: List[str]) -> Dict:
        """Compare strategies between competitors."""
        cypher = """
        MATCH (comp:Competitor)<-[:BY_COMPETITOR]-(c:Creative)
        WHERE comp.id IN $competitor_ids
        OPTIONAL MATCH (c)-[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
        OPTIONAL MATCH (c)-[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType)
        OPTIONAL MATCH (c)-[:ENDS_WITH]->(cta:CTA)-[:IS_TYPE]->(ct:CTAType)
        WITH comp.name as competitor,
             collect(DISTINCT ht.id) as hook_types,
             collect(DISTINCT et.id) as emotions,
             collect(DISTINCT ct.id) as cta_types,
             count(DISTINCT c) as creative_count
        RETURN competitor, creative_count, hook_types[0..5] as top_hooks,
               emotions[0..5] as top_emotions, cta_types[0..3] as top_ctas
        """
        results = self._neo4j.run_query(cypher, {"competitor_ids": competitor_ids})
        return {"competitor_comparison": results}
    
    async def find_similar_creatives(self, creative_id: str, limit: int = 5) -> Dict:
        """Find creatives with similar patterns (same hooks, emotions, etc.)."""
        cypher = """
        MATCH (c1:Creative {id: $creative_id})-[:STARTS_WITH]->(h1:Hook)-[:IS_TYPE]->(ht:HookType)
        MATCH (c1)-[:EVOKES]->(e1:Emotion)-[:IS_TYPE]->(et:EmotionType)
        MATCH (c2:Creative)-[:STARTS_WITH]->(h2:Hook)-[:IS_TYPE]->(ht)
        MATCH (c2)-[:EVOKES]->(e2:Emotion)-[:IS_TYPE]->(et)
        WHERE c1 <> c2
        WITH c2, count(DISTINCT ht) + count(DISTINCT et) as similarity
        ORDER BY similarity DESC
        LIMIT $limit
        RETURN c2.id as creative_id, c2.file_name as file_name, similarity
        """
        results = self._neo4j.run_query(cypher, {
            "creative_id": creative_id,
            "limit": limit,
        })
        return {"similar_creatives": results}
    
    async def get_trending_patterns(self) -> Dict:
        """Get most common patterns across all creatives."""
        # Hook types
        hook_cypher = """
        MATCH (c:Creative)-[:STARTS_WITH]->(h:Hook)-[:IS_TYPE]->(ht:HookType)
        RETURN "hook" as category, ht.id as pattern, count(*) as count
        ORDER BY count DESC LIMIT 5
        """
        
        # Emotions
        emotion_cypher = """
        MATCH (c:Creative)-[:EVOKES]->(e:Emotion)-[:IS_TYPE]->(et:EmotionType)
        RETURN "emotion" as category, et.id as pattern, count(*) as count
        ORDER BY count DESC LIMIT 5
        """
        
        # Objects
        object_cypher = """
        MATCH (c:Creative)-[:SHOWS]->(o:Object)-[:IS_TYPE]->(ot:ObjectType)
        RETURN "object" as category, ot.id as pattern, count(*) as count
        ORDER BY count DESC LIMIT 5
        """
        
        hooks = self._neo4j.run_query(hook_cypher)
        emotions = self._neo4j.run_query(emotion_cypher)
        objects = self._neo4j.run_query(object_cypher)
        
        return {
            "trending_patterns": {
                "hooks": hooks,
                "emotions": emotions,
                "objects": objects,
            }
        }


# Singleton instance
_graph_rag_service: Optional[GraphRAGService] = None


def get_graph_rag_service() -> GraphRAGService:
    """Get the GraphRAG service singleton."""
    global _graph_rag_service
    if _graph_rag_service is None:
        _graph_rag_service = GraphRAGService()
    return _graph_rag_service

