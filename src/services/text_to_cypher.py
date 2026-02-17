"""Text-to-Cypher service for converting natural language queries to graph queries."""

import json
import re
from typing import Optional, List, Dict, Any

from google import genai
from google.genai import types
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client

settings = get_settings()
logger = structlog.get_logger()

# Graph schema description for LLM
GRAPH_SCHEMA = """
## Neo4j Graph Schema

### Node Types and Properties:

**Creative** (central node for each video/image)
- id: string (unique identifier)
- file_name: string
- media_type: string (video/image)
- scene_type: string
- visual_style: string

**Speaker** (people appearing in creatives)
- id: string
- description: string
- gender: string (male|female|other)
- age_range: string (18-25|25-35|35-45|45-55|55+)
- role: string (presenter|user|expert|influencer|celebrity)
- skin_tone: string (light|medium|tan|dark)
- body_type: string (slim|athletic|average|curvy|plus_size)
- hair_color: string
- hair_style: string
- clothing_style: string (casual|business|athletic|formal|trendy|uniform)
- clothing_type: string (shirt|dress|suit|t-shirt|hoodie|etc)
- clothing_color: string (red|blue|white|black|etc)
- clothing_description: string
- accessories: list of strings
- expression_detail: string

**Object** (items/products in creatives)
- id: string
- description: string
- object_type: string (phone|laptop|furniture|etc)
- brand: string
- color: string
- material: string (metal|plastic|wood|fabric|glass)
- size: string (small|medium|large)
- prominence: string (foreground|background|handheld)

**Hook** (attention-grabbing elements)
- id: string
- description: string
- hook_type: string (question|statement|shock|curiosity|problem|benefit)
- text_content: string

**CTA** (call-to-action)
- id: string
- description: string
- text_content: string
- cta_type: string (button|verbal|text)
- urgency_level: string

**Context** (setting/environment)
- id: string
- description: string
- location_type: string (home|office|outdoor|studio|store|gym)
- mood: string
- lighting: string (natural|studio|dramatic|soft|harsh)
- indoor_outdoor: string (indoor|outdoor|mixed)
- room_type: string (living_room|bedroom|kitchen|office)
- decor_style: string (modern|traditional|minimalist|bohemian|industrial)

**Emotion** (emotional elements)
- id: string
- description: string
- primary_emotion: string
- intensity: string (low|medium|high)

### Relationships:
- (Creative)-[:FEATURES]->(Speaker)
- (Creative)-[:SHOWS]->(Object)
- (Creative)-[:STARTS_WITH]->(Hook)
- (Creative)-[:ENDS_WITH]->(CTA)
- (Creative)-[:SET_IN]->(Context)
- (Creative)-[:EVOKES]->(Emotion)
- (Speaker)-[:USES]->(Object)
- (Hook)-[:EVOKES]->(Emotion)
"""

TEXT_TO_CYPHER_PROMPT = """You are an expert at converting natural language questions about advertising creatives into Neo4j Cypher queries.

{schema}

## Instructions:
1. Analyze the user's question to understand what data they need
2. Generate a valid Cypher query that answers the question
3. Use appropriate WHERE clauses for filtering
4. Use CONTAINS or =~ for partial string matching when appropriate
5. Always return relevant properties that help answer the question
6. For aggregation questions, use COUNT, collect, or other aggregation functions
7. Return ONLY the Cypher query, no explanations

## Examples:

Question: "Show me creatives with speakers wearing red shirts"
```cypher
MATCH (c:Creative)-[:FEATURES]->(s:Speaker)
WHERE s.clothing_color = 'red' OR s.clothing_description CONTAINS 'red'
RETURN c.id as creative_id, c.scene_type, s.description, s.clothing_color, s.clothing_description
```

Question: "What types of creatives have the most hooks?"
```cypher
MATCH (c:Creative)-[:STARTS_WITH]->(h:Hook)
RETURN c.scene_type as scene_type, count(h) as hook_count
ORDER BY hook_count DESC
```

Question: "Find speakers with blonde hair in office settings"
```cypher
MATCH (c:Creative)-[:FEATURES]->(s:Speaker)
MATCH (c)-[:SET_IN]->(ctx:Context)
WHERE (s.hair_color CONTAINS 'blonde' OR s.hair_color CONTAINS 'blond')
  AND (ctx.location_type = 'office' OR ctx.room_type = 'office')
RETURN c.id, s.description, s.hair_color, ctx.description
```

Question: "How many creatives feature women in casual clothing?"
```cypher
MATCH (c:Creative)-[:FEATURES]->(s:Speaker)
WHERE s.gender = 'female' AND s.clothing_style = 'casual'
RETURN count(DISTINCT c) as creative_count
```

Question: "List all unique clothing colors used by speakers"
```cypher
MATCH (s:Speaker)
WHERE s.clothing_color IS NOT NULL
RETURN DISTINCT s.clothing_color as color, count(*) as count
ORDER BY count DESC
```

Now generate a Cypher query for this question:
{question}

Return ONLY the Cypher query:"""


class TextToCypherService:
    """Service for converting natural language to Cypher queries."""
    
    def __init__(self):
        self._client = genai.Client(api_key=settings.google_api_key)
        # Model name should not have 'models/' prefix if already in settings
        model_name = settings.normalizer_model
        if not model_name.startswith("models/"):
            model_name = f"models/{model_name}"
        self._model_name = model_name
        self._neo4j = get_neo4j_client()
        
        logger.info(f"Initialized TextToCypherService with model: {self._model_name}")
    
    async def query(
        self,
        question: str,
        execute: bool = True,
        return_cypher: bool = True,
    ) -> Dict[str, Any]:
        """
        Convert a natural language question to Cypher and optionally execute it.
        
        Args:
            question: Natural language question about creatives
            execute: Whether to execute the generated query
            return_cypher: Whether to include the generated Cypher in response
            
        Returns:
            Dict with 'cypher', 'results', 'answer' keys
        """
        logger.info(f"Processing NL query: {question[:100]}...")
        
        # Generate Cypher query using LLM
        cypher = await self._generate_cypher(question)
        
        result = {
            "question": question,
            "cypher": cypher if return_cypher else None,
            "results": None,
            "answer": None,
            "error": None,
        }
        
        if not execute:
            return result
        
        # Execute the query
        try:
            results = self._neo4j.run_query(cypher)
            result["results"] = results
            
            # Generate natural language answer
            if results:
                result["answer"] = await self._generate_answer(question, cypher, results)
            else:
                result["answer"] = "No matching data found for your query."
                
        except Exception as e:
            logger.error(f"Error executing Cypher: {e}")
            result["error"] = str(e)
            result["answer"] = f"Error executing query: {str(e)}"
        
        return result
    
    async def _generate_cypher(self, question: str) -> str:
        """Generate Cypher query from natural language."""
        prompt = TEXT_TO_CYPHER_PROMPT.format(
            schema=GRAPH_SCHEMA,
            question=question,
        )
        
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
            ),
        )
        
        cypher = response.text.strip()
        
        # Clean up the response - extract just the Cypher
        cypher = self._extract_cypher(cypher)
        
        logger.debug(f"Generated Cypher: {cypher}")
        return cypher
    
    def _extract_cypher(self, text: str) -> str:
        """Extract Cypher query from LLM response."""
        # Remove markdown code blocks
        text = re.sub(r'```cypher\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        
        # Remove any explanation text before/after the query
        lines = text.strip().split('\n')
        cypher_lines = []
        in_query = False
        
        for line in lines:
            line = line.strip()
            if line.upper().startswith(('MATCH', 'OPTIONAL', 'WITH', 'RETURN', 'WHERE', 'ORDER', 'LIMIT', 'CREATE', 'MERGE')):
                in_query = True
            if in_query:
                cypher_lines.append(line)
                if line.upper().startswith(('RETURN', 'LIMIT')) or (cypher_lines and not line):
                    if not line:
                        break
        
        return '\n'.join(cypher_lines).strip()
    
    async def _generate_answer(
        self,
        question: str,
        cypher: str,
        results: List[Dict],
    ) -> str:
        """Generate natural language answer from query results."""
        # Limit results for prompt
        results_str = json.dumps(results[:20], indent=2, default=str)
        
        prompt = f"""Based on the following query results, provide a clear, concise answer to the user's question.

Question: {question}

Query Results:
{results_str}

Instructions:
- Directly answer the question based on the data
- Include specific numbers and examples from the results
- Be concise but informative
- If the results are empty, say no matching data was found

Answer:"""
        
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,
            ),
        )
        
        return response.text.strip()
    
    async def get_aggregation(
        self,
        entity: str,
        attribute: str,
        filter_by: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        """
        Get aggregation statistics for an entity attribute.
        
        Args:
            entity: Node type (Speaker, Object, Context, etc.)
            attribute: Attribute to aggregate (clothing_color, gender, etc.)
            filter_by: Optional filters {attribute: value}
            
        Returns:
            List of {value, count} dicts
        """
        where_clause = ""
        if filter_by:
            conditions = [f"n.{k} = '{v}'" for k, v in filter_by.items()]
            where_clause = "WHERE " + " AND ".join(conditions)
        
        cypher = f"""
        MATCH (n:{entity})
        {where_clause}
        WHERE n.{attribute} IS NOT NULL
        RETURN n.{attribute} as value, count(*) as count
        ORDER BY count DESC
        LIMIT 20
        """
        
        return self._neo4j.run_query(cypher)
    
    async def find_creatives_by_speaker_attributes(
        self,
        clothing_color: Optional[str] = None,
        gender: Optional[str] = None,
        age_range: Optional[str] = None,
        hair_color: Optional[str] = None,
        clothing_style: Optional[str] = None,
    ) -> List[Dict]:
        """
        Find creatives matching speaker visual attributes.
        
        This is a helper method for common queries like
        "creatives with speakers in red shirts".
        """
        conditions = []
        params = {}
        
        if clothing_color:
            conditions.append("(s.clothing_color CONTAINS $clothing_color OR s.clothing_description CONTAINS $clothing_color)")
            params["clothing_color"] = clothing_color.lower()
        
        if gender:
            conditions.append("s.gender = $gender")
            params["gender"] = gender.lower()
        
        if age_range:
            conditions.append("s.age_range = $age_range")
            params["age_range"] = age_range
        
        if hair_color:
            conditions.append("(s.hair_color CONTAINS $hair_color)")
            params["hair_color"] = hair_color.lower()
        
        if clothing_style:
            conditions.append("s.clothing_style = $clothing_style")
            params["clothing_style"] = clothing_style.lower()
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        cypher = f"""
        MATCH (c:Creative)-[:FEATURES]->(s:Speaker)
        WHERE {where_clause}
        RETURN c.id as creative_id, 
               c.scene_type as scene_type,
               c.file_name as file_name,
               s.description as speaker_description,
               s.clothing_color as clothing_color,
               s.clothing_description as clothing_description,
               s.gender as gender,
               s.hair_color as hair_color
        """
        
        return self._neo4j.run_query(cypher, params)


    # ============================================
    # Pre-built Aggregation Query Templates
    # ============================================
    
    async def get_speaker_clothing_distribution(self) -> List[Dict]:
        """Get distribution of speaker clothing colors across creatives."""
        cypher = """
        MATCH (c:Creative)-[:FEATURES]->(s:Speaker)
        WHERE s.clothing_color IS NOT NULL
        RETURN s.clothing_color as clothing_color,
               count(DISTINCT c) as creative_count,
               count(s) as speaker_count
        ORDER BY creative_count DESC
        """
        return self._neo4j.run_query(cypher)
    
    async def get_speaker_demographics(self) -> Dict[str, List[Dict]]:
        """Get aggregated speaker demographics."""
        result = {}
        
        # Gender distribution
        result["gender"] = self._neo4j.run_query("""
            MATCH (s:Speaker)
            WHERE s.gender IS NOT NULL
            RETURN s.gender as value, count(*) as count
            ORDER BY count DESC
        """)
        
        # Age distribution
        result["age_range"] = self._neo4j.run_query("""
            MATCH (s:Speaker)
            WHERE s.age_range IS NOT NULL
            RETURN s.age_range as value, count(*) as count
            ORDER BY count DESC
        """)
        
        # Clothing style distribution
        result["clothing_style"] = self._neo4j.run_query("""
            MATCH (s:Speaker)
            WHERE s.clothing_style IS NOT NULL
            RETURN s.clothing_style as value, count(*) as count
            ORDER BY count DESC
        """)
        
        return result
    
    async def get_creative_type_analysis(self) -> List[Dict]:
        """Analyze which creative types use which speaker attributes most."""
        cypher = """
        MATCH (c:Creative)-[:FEATURES]->(s:Speaker)
        WITH c.scene_type as scene_type,
             collect(DISTINCT s.gender) as genders,
             collect(DISTINCT s.clothing_style) as clothing_styles,
             collect(DISTINCT s.clothing_color) as clothing_colors,
             count(DISTINCT s) as speaker_count
        RETURN scene_type, genders, clothing_styles, clothing_colors, speaker_count
        ORDER BY speaker_count DESC
        """
        return self._neo4j.run_query(cypher)
    
    async def find_pattern_by_attribute(
        self,
        entity: str,
        attribute: str,
        value: str,
    ) -> Dict[str, Any]:
        """
        Find pattern: which creative types most commonly have this attribute value.
        
        Example: find_pattern_by_attribute("Speaker", "clothing_color", "red")
        Returns which scene_types most commonly have speakers in red.
        """
        cypher = f"""
        MATCH (c:Creative)-[]->(n:{entity})
        WHERE n.{attribute} CONTAINS $value OR n.{attribute} = $value
        WITH c.scene_type as scene_type, count(DISTINCT c) as count
        ORDER BY count DESC
        RETURN scene_type, count
        """
        
        results = self._neo4j.run_query(cypher, {"value": value.lower()})
        
        total = sum(r["count"] for r in results) if results else 0
        
        return {
            "entity": entity,
            "attribute": attribute,
            "value": value,
            "total_matches": total,
            "distribution_by_scene_type": results,
            "most_common_scene_type": results[0]["scene_type"] if results else None,
        }
    
    async def compare_attributes_across_creatives(
        self,
        attribute1: str,
        attribute2: str,
        entity: str = "Speaker",
    ) -> List[Dict]:
        """
        Cross-tabulate two attributes to find correlations.
        
        Example: compare_attributes_across_creatives("clothing_color", "gender")
        Shows which clothing colors are most common for each gender.
        """
        cypher = f"""
        MATCH (n:{entity})
        WHERE n.{attribute1} IS NOT NULL AND n.{attribute2} IS NOT NULL
        RETURN n.{attribute1} as attr1, n.{attribute2} as attr2, count(*) as count
        ORDER BY count DESC
        LIMIT 50
        """
        return self._neo4j.run_query(cypher)


# Singleton
_text_to_cypher: Optional[TextToCypherService] = None


def get_text_to_cypher_service() -> TextToCypherService:
    """Get the Text-to-Cypher service singleton."""
    global _text_to_cypher
    if _text_to_cypher is None:
        _text_to_cypher = TextToCypherService()
    return _text_to_cypher
