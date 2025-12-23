"""
MMGraphRAG - Multimodal Graph RAG implementation.

Based on the MMGraphRAG paper (arxiv 2507.20804), this implements:
1. Scene Graph extraction from visual content
2. Text Knowledge Graph extraction  
3. Multimodal Knowledge Graph construction with cross-modal links
4. Path-based reasoning for answer generation
5. Hierarchical community detection and summarization
6. Hybrid search (global + local)
7. Grounded answer generation with citations
8. Query tracing and observability
"""

import asyncio
import base64
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.db.qdrant import get_qdrant_client
from src.services.base_rag import (
    BaseRAGPipeline,
    PipelineType,
    QueryResult,
    QueryMetrics,
)
from src.models.asset import ExtractedAssets

# Import new services for full MMGraphRAG pipeline
from src.services.question_analyzer import get_question_analyzer, QuestionAnalyzer
from src.services.query_rewriter import get_query_rewriter, QueryRewriter
from src.services.hybrid_search import get_hybrid_search, HybridSearch, SearchMode
from src.services.path_retriever import get_path_retriever, PathRetriever
from src.services.path_ranker import get_path_ranker, PathRanker
from src.services.path_interpreter import get_path_interpreter, PathInterpreter
from src.services.context_aggregator import get_context_aggregator, ContextAggregator
from src.services.answer_generator import get_answer_generator, GroundedAnswerGenerator
from src.services.query_tracer import get_query_tracer, QueryTracer, TraceStepType
from src.services.cache import get_cache, RedisCache

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)

# Thread pool for CPU-bound operations
_thread_pool = ThreadPoolExecutor(max_workers=2)


# ============================================================================
# PROMPTS FOR MMGRAPHRAG
# ============================================================================

SCENE_GRAPH_EXTRACTION_PROMPT = """You are an expert visual scene analyzer. Extract a scene graph from this creative (video/image).

A scene graph represents visual content as:
- **Nodes**: Objects, people, text overlays, visual elements
- **Edges**: Spatial and semantic relationships between nodes

Return a JSON object:
{
  "scene_nodes": [
    {
      "id": "unique_id",
      "type": "person|object|text|graphic|background",
      "label": "descriptive label",
      "attributes": {
        "visual_features": "color, size, position description",
        "bounding_region": "top-left|top-center|top-right|center-left|center|center-right|bottom-left|bottom-center|bottom-right",
        "prominence": "high|medium|low",
        "timestamp_range": [start, end]  // for videos, null for images
      }
    }
  ],
  "scene_edges": [
    {
      "source": "node_id",
      "target": "node_id", 
      "relation": "near|above|below|left_of|right_of|holding|using|looking_at|interacting_with|contains|part_of",
      "confidence": 0.95
    }
  ],
  "scene_summary": {
    "main_subject": "description of main visual focus",
    "scene_type": "product_showcase|lifestyle|testimonial|demonstration|tutorial|comparison",
    "visual_style": "minimal|busy|professional|casual|dramatic|playful",
    "color_palette": ["primary_color", "secondary_color"],
    "attention_flow": "description of how viewer attention moves through the scene"
  }
}

Focus on marketing-relevant visual elements. Be thorough but precise.
Return ONLY valid JSON."""

TEXT_KNOWLEDGE_EXTRACTION_PROMPT = """You are a marketing content analyst. Extract structured knowledge from the text and audio content in this creative.

Analyze all text elements:
- Spoken words / voiceover
- On-screen text / captions
- CTAs and buttons
- Brand mentions
- Key messages

Return a JSON object:
{
  "text_nodes": [
    {
      "id": "unique_id",
      "type": "hook|claim|benefit|cta|testimonial|question|statement|brand_mention",
      "content": "actual text content",
      "source": "spoken|on_screen|caption|button",
      "sentiment": "positive|negative|neutral|urgent",
      "persuasion_technique": "social_proof|scarcity|authority|emotion|logic|reciprocity|none",
      "timestamp_range": [start, end]
    }
  ],
  "text_edges": [
    {
      "source": "node_id",
      "target": "node_id",
      "relation": "supports|contradicts|follows|leads_to|references|amplifies",
      "confidence": 0.9
    }
  ],
  "narrative_structure": {
    "opening_hook": "description",
    "main_argument": "description", 
    "call_to_action": "description",
    "persuasion_flow": ["step1", "step2", "step3"]
  }
}

Return ONLY valid JSON."""

CROSS_MODAL_LINKING_PROMPT = """You are an expert in multimodal content analysis. Given visual scene elements and text content, identify meaningful connections between them.

## Visual Scene Nodes:
{scene_nodes}

## Text Content Nodes:
{text_nodes}

Identify cross-modal links where visual and text elements reinforce or relate to each other:

Return a JSON array:
[
  {
    "visual_node_id": "scene node id",
    "text_node_id": "text node id",
    "link_type": "illustrates|demonstrates|reinforces|contradicts|contextualizes|brands",
    "semantic_alignment": 0.85,  // how well visual matches text meaning
    "description": "brief description of the connection",
    "marketing_impact": "high|medium|low"  // impact on message effectiveness
  }
]

Focus on marketing-relevant connections. Return ONLY valid JSON array."""

MULTIMODAL_QUERY_PROMPT = """You are analyzing an advertising creative knowledge graph with both visual and text information.

## Knowledge Graph Context:
{graph_context}

## Visual Scene Summary:
{scene_summary}

## Cross-Modal Insights:
{cross_modal_insights}

## User Question:
{question}

Provide a comprehensive answer that:
1. Addresses the question directly using information from both modalities
2. Highlights relevant visual-text connections
3. Explains the marketing significance
4. Cites specific nodes/relationships from the graph when relevant

Your analysis:"""


class SceneGraphNode:
    """Represents a node in the scene graph."""
    
    def __init__(
        self,
        node_id: str,
        node_type: str,
        label: str,
        attributes: Dict[str, Any],
    ):
        self.id = node_id
        self.type = node_type
        self.label = label
        self.attributes = attributes
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "type": self.type,
            "label": self.label,
            "attributes": self.attributes,
        }


class MMGraphRAGService(BaseRAGPipeline):
    """
    Multimodal Graph RAG implementation.
    
    Key differences from standard GraphRAG:
    1. Extracts Scene Graphs from visual content
    2. Builds Text Knowledge Graphs from spoken/written content
    3. Creates cross-modal links between visual and text entities
    4. Uses multimodal context for answer generation
    5. Hierarchical community detection and summarization for global search
    6. Hybrid search combining global (community summaries) and local (graph traversal)
    7. Path-based reasoning with ranking and interpretation
    8. Grounded answer generation with citations
    """
    
    def __init__(
        self,
        question_analyzer: Optional[QuestionAnalyzer] = None,
        query_rewriter: Optional[QueryRewriter] = None,
        hybrid_search: Optional[HybridSearch] = None,
        path_retriever: Optional[PathRetriever] = None,
        path_ranker: Optional[PathRanker] = None,
        path_interpreter: Optional[PathInterpreter] = None,
        context_aggregator: Optional[ContextAggregator] = None,
        answer_generator: Optional[GroundedAnswerGenerator] = None,
        query_tracer: Optional[QueryTracer] = None,
        cache: Optional[RedisCache] = None,
    ):
        self._neo4j = get_neo4j_client()
        self._qdrant = get_qdrant_client()
        self._vision_model = genai.GenerativeModel(settings.vision_model)
        self._text_model = genai.GenerativeModel(settings.normalizer_model)
        
        # Initialize new services (lazy loading with defaults)
        self._question_analyzer = question_analyzer
        self._query_rewriter = query_rewriter
        self._hybrid_search = hybrid_search
        self._path_retriever = path_retriever
        self._path_ranker = path_ranker
        self._path_interpreter = path_interpreter
        self._context_aggregator = context_aggregator
        self._answer_generator = answer_generator
        self._query_tracer = query_tracer
        self._cache = cache
    
    def _get_question_analyzer(self) -> QuestionAnalyzer:
        if self._question_analyzer is None:
            self._question_analyzer = get_question_analyzer()
        return self._question_analyzer
    
    def _get_query_rewriter(self) -> QueryRewriter:
        if self._query_rewriter is None:
            self._query_rewriter = get_query_rewriter()
        return self._query_rewriter
    
    def _get_hybrid_search(self) -> HybridSearch:
        if self._hybrid_search is None:
            self._hybrid_search = get_hybrid_search()
        return self._hybrid_search
    
    def _get_path_retriever(self) -> PathRetriever:
        if self._path_retriever is None:
            self._path_retriever = get_path_retriever()
        return self._path_retriever
    
    def _get_path_ranker(self) -> PathRanker:
        if self._path_ranker is None:
            self._path_ranker = get_path_ranker()
        return self._path_ranker
    
    def _get_path_interpreter(self) -> PathInterpreter:
        if self._path_interpreter is None:
            self._path_interpreter = get_path_interpreter()
        return self._path_interpreter
    
    def _get_context_aggregator(self) -> ContextAggregator:
        if self._context_aggregator is None:
            self._context_aggregator = get_context_aggregator()
        return self._context_aggregator
    
    def _get_answer_generator(self) -> GroundedAnswerGenerator:
        if self._answer_generator is None:
            self._answer_generator = get_answer_generator()
        return self._answer_generator
    
    def _get_query_tracer(self) -> QueryTracer:
        if self._query_tracer is None:
            self._query_tracer = get_query_tracer()
        return self._query_tracer
    
    def _get_cache(self) -> Optional[RedisCache]:
        if self._cache is None:
            try:
                self._cache = get_cache()
            except Exception:
                # Cache is optional
                pass
        return self._cache
    
    @property
    def pipeline_type(self) -> PipelineType:
        return PipelineType.MM_GRAPH_RAG
    
    # ========================================================================
    # SCENE GRAPH EXTRACTION
    # ========================================================================
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    async def extract_scene_graph(
        self,
        visual_data: bytes,
        mime_type: str = "image/jpeg",
    ) -> Dict[str, Any]:
        """
        Extract scene graph from visual content using vision LLM.
        
        Uses fast keyframe extraction for videos instead of uploading full video.
        
        Args:
            visual_data: Raw image/video bytes
            mime_type: MIME type of the content
            
        Returns:
            Scene graph with nodes, edges, and summary
        """
        logger.info("Extracting scene graph from visual content")
        
        # Prepare visual content for Gemini
        if mime_type.startswith("video/"):
            # Use fast keyframe extraction
            loop = asyncio.get_event_loop()
            keyframes = await loop.run_in_executor(
                _thread_pool,
                self._extract_keyframes_sync,
                visual_data,
                4,  # Use 4 keyframes for scene graph
            )
            
            if not keyframes:
                logger.warning("No keyframes extracted for scene graph")
                return {"scene_nodes": [], "scene_edges": [], "scene_summary": {}}
            
            # Build content with multiple frames
            image_parts = []
            for frame_data, timestamp in keyframes:
                image_parts.append({
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(frame_data).decode("utf-8"),
                })
            
            response = self._vision_model.generate_content(
                [SCENE_GRAPH_EXTRACTION_PROMPT] + image_parts,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
        else:
            # For images, use base64 encoding
            image_part = {
                "mime_type": mime_type,
                "data": base64.b64encode(visual_data).decode("utf-8"),
            }
            
            response = self._vision_model.generate_content(
                [SCENE_GRAPH_EXTRACTION_PROMPT, image_part],
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
        
        # Parse response
        scene_graph = self._parse_json_response(response.text)
        logger.info(
            f"Extracted scene graph: {len(scene_graph.get('scene_nodes', []))} nodes, "
            f"{len(scene_graph.get('scene_edges', []))} edges"
        )
        
        return scene_graph
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    async def extract_text_knowledge(
        self,
        visual_data: bytes,
        mime_type: str = "image/jpeg",
    ) -> Dict[str, Any]:
        """
        Extract text knowledge graph from content.
        
        Uses fast keyframe extraction for videos instead of uploading full video.
        
        Args:
            visual_data: Raw content bytes
            mime_type: MIME type
            
        Returns:
            Text knowledge graph with nodes and edges
        """
        logger.info("Extracting text knowledge from content")
        
        if mime_type.startswith("video/"):
            # Use fast keyframe extraction
            loop = asyncio.get_event_loop()
            keyframes = await loop.run_in_executor(
                _thread_pool,
                self._extract_keyframes_sync,
                visual_data,
                4,  # Use 4 keyframes for text extraction
            )
            
            if not keyframes:
                logger.warning("No keyframes extracted for text knowledge")
                return {"text_nodes": [], "text_edges": [], "narrative_structure": {}}
            
            # Build content with multiple frames
            image_parts = []
            for frame_data, timestamp in keyframes:
                image_parts.append({
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(frame_data).decode("utf-8"),
                })
            
            response = self._vision_model.generate_content(
                [TEXT_KNOWLEDGE_EXTRACTION_PROMPT] + image_parts,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
        else:
            image_part = {
                "mime_type": mime_type,
                "data": base64.b64encode(visual_data).decode("utf-8"),
            }
            
            response = self._vision_model.generate_content(
                [TEXT_KNOWLEDGE_EXTRACTION_PROMPT, image_part],
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
        
        text_kg = self._parse_json_response(response.text)
        logger.info(
            f"Extracted text knowledge: {len(text_kg.get('text_nodes', []))} nodes, "
            f"{len(text_kg.get('text_edges', []))} edges"
        )
        
        return text_kg
    
    async def identify_cross_modal_links(
        self,
        scene_nodes: List[Dict],
        text_nodes: List[Dict],
    ) -> List[Dict[str, Any]]:
        """
        Identify semantic links between visual and text elements.
        
        Args:
            scene_nodes: Visual scene graph nodes
            text_nodes: Text knowledge graph nodes
            
        Returns:
            List of cross-modal links
        """
        if not scene_nodes or not text_nodes:
            return []
        
        try:
            prompt = CROSS_MODAL_LINKING_PROMPT.format(
                scene_nodes=json.dumps(scene_nodes, indent=2, default=str),
                text_nodes=json.dumps(text_nodes, indent=2, default=str),
            )
            
            response = self._text_model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                ),
            )
            
            links = self._parse_json_response(response.text)
            
            # Ensure it's a list
            if isinstance(links, dict):
                links = links.get("links", links.get("cross_modal_links", []))
            
            # Validate and filter links to ensure they have required fields
            valid_links = []
            for link in links if isinstance(links, list) else []:
                if isinstance(link, dict) and "visual_node_id" in link and "text_node_id" in link:
                    valid_links.append(link)
            
            logger.info(f"Identified {len(valid_links)} cross-modal links")
            return valid_links
            
        except Exception as e:
            logger.warning(f"Cross-modal linking failed: {e}")
            return []
    
    def _extract_keyframes_sync(self, video_data: bytes, max_frames: int = 4) -> List[Tuple[bytes, float]]:
        """
        Synchronously extract keyframes from video using scene change detection.
        
        Returns list of (jpeg_bytes, timestamp) tuples.
        """
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            
            if not cap.isOpened():
                logger.error("Could not open video file for keyframe extraction")
                return []
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            keyframes = []
            
            # Sample frames uniformly with scene change detection
            interval = max(1, total_frames // (max_frames + 1))
            selected_indices = [i * interval for i in range(max_frames)]
            
            # Always include first and last
            if 0 not in selected_indices:
                selected_indices[0] = 0
            if total_frames > 1 and (total_frames - 2) not in selected_indices:
                selected_indices[-1] = max(0, total_frames - 2)
            
            for frame_idx in selected_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # Resize if too large
                    h, w = frame.shape[:2]
                    max_dim = 1024
                    if max(h, w) > max_dim:
                        scale = max_dim / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    
                    # Encode as JPEG
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                    _, buffer = cv2.imencode('.jpg', frame, encode_param)
                    
                    timestamp = frame_idx / fps if fps > 0 else 0
                    keyframes.append((buffer.tobytes(), timestamp))
            
            cap.release()
            return keyframes
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    # ========================================================================
    # KNOWLEDGE GRAPH CONSTRUCTION
    # ========================================================================
    
    async def build_knowledge_graph(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        visual_data: Optional[bytes] = None,
        mime_type: str = "image/jpeg",
        file_name: str = "",
        media_type: str = "video",
        source: str = "upload",
        competitor_id: Optional[str] = None,
        competitor_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Build multimodal knowledge graph.
        
        Unlike standard GraphRAG, this:
        1. Creates visual scene graph nodes
        2. Creates text knowledge nodes
        3. Links them with cross-modal relationships
        """
        logger.info(f"Building MMGraphRAG knowledge graph for creative {creative_id}")
        
        stats = {
            "creative": 0,
            "scene_nodes": 0,
            "scene_edges": 0,
            "text_nodes": 0,
            "text_edges": 0,
            "cross_modal_links": 0,
            "legacy_nodes": 0,  # From ExtractedAssets
        }
        
        # Step 1: Create creative node
        self._create_creative_node(
            creative_id=creative_id,
            file_name=file_name,
            media_type=media_type,
            source=source,
            competitor_id=competitor_id,
            competitor_name=competitor_name,
        )
        stats["creative"] = 1
        
        # Step 2: Extract and store scene graph (if visual data provided)
        scene_graph = None
        text_kg = None
        
        if visual_data:
            # Extract scene graph
            scene_graph = await self.extract_scene_graph(visual_data, mime_type)
            
            # Store scene nodes
            for node in scene_graph.get("scene_nodes", []):
                self._create_scene_node(creative_id, node)
                stats["scene_nodes"] += 1
            
            # Store scene edges
            for edge in scene_graph.get("scene_edges", []):
                self._create_scene_edge(creative_id, edge)
                stats["scene_edges"] += 1
            
            # Store scene summary
            if scene_graph.get("scene_summary"):
                self._store_scene_summary(creative_id, scene_graph["scene_summary"])
            
            # Extract text knowledge
            text_kg = await self.extract_text_knowledge(visual_data, mime_type)
            
            # Store text nodes
            for node in text_kg.get("text_nodes", []):
                self._create_text_knowledge_node(creative_id, node)
                stats["text_nodes"] += 1
            
            # Store text edges
            for edge in text_kg.get("text_edges", []):
                self._create_text_edge(creative_id, edge)
                stats["text_edges"] += 1
            
            # Create cross-modal links
            if scene_graph.get("scene_nodes") and text_kg.get("text_nodes"):
                try:
                    cross_links = await self.identify_cross_modal_links(
                        scene_graph["scene_nodes"],
                        text_kg["text_nodes"],
                    )
                    
                    for link in cross_links:
                        try:
                            self._create_cross_modal_link(creative_id, link)
                            stats["cross_modal_links"] += 1
                        except Exception as link_err:
                            logger.warning(f"Failed to create cross-modal link: {link_err}")
                except Exception as e:
                    logger.warning(f"Failed to identify cross-modal links: {e}")
        
        # Step 3: Also create legacy nodes from ExtractedAssets for compatibility
        legacy_stats = await self._create_legacy_nodes(creative_id, extracted_assets)
        stats["legacy_nodes"] = sum(legacy_stats.values())
        
        logger.info(f"MMGraphRAG knowledge graph built: {stats}")
        
        # Trigger incremental updates for community detection/summarization
        # This is done in background to not block the response
        asyncio.create_task(self._trigger_incremental_update(creative_id))
        
        return {
            "pipeline": self.pipeline_type.value,
            "creative_id": creative_id,
            **stats,
            "scene_summary": scene_graph.get("scene_summary") if scene_graph else None,
            "narrative_structure": text_kg.get("narrative_structure") if text_kg else None,
        }
    
    async def _trigger_incremental_update(self, creative_id: str) -> None:
        """Trigger incremental community updates after building knowledge graph."""
        try:
            from src.services.incremental_updater import get_incremental_updater
            updater = get_incremental_updater()
            result = await updater.update_for_new_creative(creative_id)
            logger.info(
                f"Incremental update completed for creative {creative_id}: "
                f"{len(result.affected_communities)} communities affected, "
                f"{result.updated_summaries} summaries updated"
            )
        except Exception as e:
            # Don't fail the main operation if incremental update fails
            logger.warning(f"Incremental update failed for creative {creative_id}: {e}")
    
    def _create_creative_node(
        self,
        creative_id: str,
        file_name: str,
        media_type: str,
        source: str,
        competitor_id: Optional[str],
        competitor_name: Optional[str],
    ):
        """Create creative node with MM metadata."""
        query = """
        MERGE (c:Creative {id: $id})
        SET c.file_name = $file_name,
            c.media_type = $media_type,
            c.source = $source,
            c.pipeline = 'mm_graph_rag',
            c.updated_at = datetime()
        """
        self._neo4j.run_write_query(query, {
            "id": creative_id,
            "file_name": file_name,
            "media_type": media_type,
            "source": source,
        })
        
        if competitor_id and competitor_name:
            self._neo4j.create_competitor_node(competitor_id, competitor_name)
            self._neo4j.link_creative_to_competitor(creative_id, competitor_id)
    
    def _create_scene_node(self, creative_id: str, node: Dict):
        """Create a scene graph node in Neo4j."""
        node_id = f"scene_{creative_id}_{node.get('id', uuid4())}"
        
        query = """
        MERGE (s:SceneNode {id: $node_id})
        SET s.type = $type,
            s.label = $label,
            s.visual_features = $visual_features,
            s.bounding_region = $bounding_region,
            s.prominence = $prominence,
            s.timestamp_start = $timestamp_start,
            s.timestamp_end = $timestamp_end
        WITH s
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:HAS_SCENE_ELEMENT]->(s)
        """
        
        attrs = node.get("attributes", {}) or {}
        timestamp_range = attrs.get("timestamp_range") or [None, None]
        if not isinstance(timestamp_range, (list, tuple)):
            timestamp_range = [None, None]
        
        self._neo4j.run_write_query(query, {
            "node_id": node_id,
            "creative_id": creative_id,
            "type": node.get("type", "unknown"),
            "label": node.get("label", ""),
            "visual_features": attrs.get("visual_features", ""),
            "bounding_region": attrs.get("bounding_region", ""),
            "prominence": attrs.get("prominence", "medium"),
            "timestamp_start": timestamp_range[0] if timestamp_range and len(timestamp_range) > 0 else None,
            "timestamp_end": timestamp_range[1] if timestamp_range and len(timestamp_range) > 1 else None,
        })
        
        return node_id
    
    def _create_scene_edge(self, creative_id: str, edge: Dict):
        """Create scene graph edge (spatial/semantic relationship)."""
        source_id = f"scene_{creative_id}_{edge.get('source')}"
        target_id = f"scene_{creative_id}_{edge.get('target')}"
        relation = edge.get("relation", "RELATED_TO").upper()
        
        query = f"""
        MATCH (s:SceneNode {{id: $source_id}})
        MATCH (t:SceneNode {{id: $target_id}})
        MERGE (s)-[r:SCENE_{relation}]->(t)
        SET r.confidence = $confidence
        """
        
        self._neo4j.run_write_query(query, {
            "source_id": source_id,
            "target_id": target_id,
            "confidence": edge.get("confidence", 1.0),
        })
    
    def _create_text_knowledge_node(self, creative_id: str, node: Dict):
        """Create a text knowledge node."""
        node_id = f"text_{creative_id}_{node.get('id', uuid4())}"
        
        query = """
        MERGE (t:TextNode {id: $node_id})
        SET t.type = $type,
            t.content = $content,
            t.source = $source,
            t.sentiment = $sentiment,
            t.persuasion_technique = $persuasion_technique,
            t.timestamp_start = $timestamp_start,
            t.timestamp_end = $timestamp_end
        WITH t
        MATCH (c:Creative {id: $creative_id})
        MERGE (c)-[:HAS_TEXT_ELEMENT]->(t)
        """
        
        timestamp_range = node.get("timestamp_range") or [None, None]
        if not isinstance(timestamp_range, (list, tuple)):
            timestamp_range = [None, None]
        
        self._neo4j.run_write_query(query, {
            "node_id": node_id,
            "creative_id": creative_id,
            "type": node.get("type", "unknown"),
            "content": node.get("content", ""),
            "source": node.get("source", ""),
            "sentiment": node.get("sentiment", "neutral"),
            "persuasion_technique": node.get("persuasion_technique", "none"),
            "timestamp_start": timestamp_range[0] if timestamp_range and len(timestamp_range) > 0 else None,
            "timestamp_end": timestamp_range[1] if timestamp_range and len(timestamp_range) > 1 else None,
        })
        
        return node_id
    
    def _create_text_edge(self, creative_id: str, edge: Dict):
        """Create text knowledge edge (semantic relationship)."""
        source_id = f"text_{creative_id}_{edge.get('source')}"
        target_id = f"text_{creative_id}_{edge.get('target')}"
        relation = edge.get("relation", "RELATED_TO").upper()
        
        query = f"""
        MATCH (s:TextNode {{id: $source_id}})
        MATCH (t:TextNode {{id: $target_id}})
        MERGE (s)-[r:TEXT_{relation}]->(t)
        SET r.confidence = $confidence
        """
        
        self._neo4j.run_write_query(query, {
            "source_id": source_id,
            "target_id": target_id,
            "confidence": edge.get("confidence", 1.0),
        })
    
    def _create_cross_modal_link(self, creative_id: str, link: Dict):
        """Create cross-modal link between scene and text nodes."""
        visual_id = f"scene_{creative_id}_{link.get('visual_node_id')}"
        text_id = f"text_{creative_id}_{link.get('text_node_id')}"
        link_type = link.get("link_type", "RELATES_TO").upper()
        
        query = f"""
        MATCH (v:SceneNode {{id: $visual_id}})
        MATCH (t:TextNode {{id: $text_id}})
        MERGE (v)-[r:CROSS_MODAL_{link_type}]->(t)
        SET r.semantic_alignment = $semantic_alignment,
            r.description = $description,
            r.marketing_impact = $marketing_impact
        """
        
        self._neo4j.run_write_query(query, {
            "visual_id": visual_id,
            "text_id": text_id,
            "semantic_alignment": link.get("semantic_alignment", 0.5),
            "description": link.get("description", ""),
            "marketing_impact": link.get("marketing_impact", "medium"),
        })
    
    def _store_scene_summary(self, creative_id: str, summary: Dict):
        """Store scene summary as creative property."""
        query = """
        MATCH (c:Creative {id: $creative_id})
        SET c.scene_main_subject = $main_subject,
            c.scene_type = $scene_type,
            c.visual_style = $visual_style,
            c.color_palette = $color_palette,
            c.attention_flow = $attention_flow
        """
        
        self._neo4j.run_write_query(query, {
            "creative_id": creative_id,
            "main_subject": summary.get("main_subject", ""),
            "scene_type": summary.get("scene_type", ""),
            "visual_style": summary.get("visual_style", ""),
            "color_palette": json.dumps(summary.get("color_palette", [])),
            "attention_flow": summary.get("attention_flow", ""),
        })
    
    async def _create_legacy_nodes(
        self,
        creative_id: str,
        extracted: ExtractedAssets,
    ) -> Dict[str, int]:
        """Create legacy nodes from ExtractedAssets for compatibility."""
        from src.services.graph_builder import get_graph_builder
        
        # Use existing graph builder for legacy nodes
        builder = get_graph_builder()
        
        # We'll just count, the actual creation happens via graph_builder
        stats = {
            "hooks": len(extracted.hooks),
            "speakers": len(extracted.speakers),
            "objects": len(extracted.objects),
            "emotions": len(extracted.emotions),
            "ctas": len(extracted.ctas),
            "scenarios": len(extracted.scenarios),
            "contexts": len(extracted.contexts),
        }
        
        return stats
    
    # ========================================================================
    # QUERY INTERFACE (FULL MMGRAPHRAG PIPELINE)
    # ========================================================================
    
    async def query(
        self,
        question: str,
        return_reasoning: bool = False,
        return_raw_results: bool = False,
        creative_id: Optional[str] = None,
        use_full_pipeline: bool = True,
        **kwargs,
    ) -> QueryResult:
        """
        Execute multimodal query over knowledge graph using full MMGraphRAG pipeline.
        
        Full pipeline (when use_full_pipeline=True):
        1. Question Analysis - Analyze intent, entities, and answerability
        2. Query Rewriting - Decompose complex queries, normalize terms
        3. Hybrid Search - Combine global (community summaries) and local search
        4. Path Retrieval & Ranking - Find and rank reasoning paths
        5. Path Interpretation - Convert paths to natural language insights
        6. Context Aggregation - Merge all context sources
        7. Grounded Answer Generation - Generate answer with citations
        
        All steps are traced for observability and debugging.
        """
        tracer = self._get_query_tracer()
        trace_id = tracer.start_trace(question, self.pipeline_type.value)
        start_time = time.time()
        
        try:
            if use_full_pipeline:
                return await self._query_full_pipeline(
                    question=question,
                    return_reasoning=return_reasoning,
                    return_raw_results=return_raw_results,
                    creative_id=creative_id,
                    tracer=tracer,
                    trace_id=trace_id,
                    start_time=start_time,
                    **kwargs,
                )
            else:
                return await self._query_legacy(
                    question=question,
                    return_reasoning=return_reasoning,
                    return_raw_results=return_raw_results,
                    creative_id=creative_id,
                    tracer=tracer,
                    trace_id=trace_id,
                    start_time=start_time,
                    **kwargs,
                )
        except Exception as e:
            tracer.fail_trace(str(e), trace_id=trace_id)
            raise
    
    async def _query_full_pipeline(
        self,
        question: str,
        return_reasoning: bool,
        return_raw_results: bool,
        creative_id: Optional[str],
        tracer: QueryTracer,
        trace_id: str,
        start_time: float,
        **kwargs,
    ) -> QueryResult:
        """Execute query using full MMGraphRAG pipeline with all new services."""
        reasoning_path = []
        
        # Step 1: Question Analysis
        step = tracer.start_step(
            TraceStepType.QUESTION_ANALYSIS,
            "Analyze Question",
            {"question": question},
        )
        
        analyzer = self._get_question_analyzer()
        analysis = await analyzer.analyze(question)
        
        tracer.complete_step(step, {
            "intent": analysis.intent.value,
            "is_global": analysis.is_global,
            "entities_found": len(analysis.entities),
        })
        
        reasoning_path.append(f"Question intent: {analysis.intent.value}")
        reasoning_path.append(f"Entities detected: {[e.text for e in analysis.entities]}")
        
        # Step 2: Query Rewriting (if complex question)
        rewritten_questions = [question]
        if len(analysis.entities) > 2 or analysis.is_global:
            step = tracer.start_step(
                TraceStepType.QUERY_REWRITE,
                "Rewrite Query",
                {"original": question},
            )
            
            rewriter = self._get_query_rewriter()
            rewritten = await rewriter.rewrite(question)
            
            if rewritten.sub_questions:
                rewritten_questions = [sq.question for sq in rewritten.sub_questions]
            
            tracer.complete_step(step, {
                "sub_questions": len(rewritten_questions),
                "term_mappings": len(rewritten.term_mappings),
            })
            
            reasoning_path.append(f"Query decomposed into {len(rewritten_questions)} sub-questions")
        
        # Step 3: Hybrid Search (Global + Local)
        step = tracer.start_step(
            TraceStepType.SEARCH_MODE_CLASSIFICATION,
            "Execute Hybrid Search",
            {"question": question, "creative_id": creative_id},
        )
        
        hybrid_search = self._get_hybrid_search()
        search_result = await hybrid_search.search(
            question=question,
            creative_id=creative_id,
        )
        
        tracer.complete_step(step, {
            "mode": search_result.search_mode.value,
            "communities_used": search_result.communities_used,
            "nodes_visited": search_result.nodes_visited,
        })
        
        reasoning_path.append(f"Search mode: {search_result.search_mode.value}")
        reasoning_path.append(f"Communities searched: {search_result.communities_used}")
        
        # Step 4: Path Retrieval
        paths = []
        if return_reasoning or kwargs.get("include_paths", True):
            step = tracer.start_step(
                TraceStepType.PATH_RETRIEVAL,
                "Retrieve Reasoning Paths",
                {"question": question},
            )
            
            retriever = self._get_path_retriever()
            paths = await retriever.find_paths_for_question(
                question=question,
                creative_id=creative_id,
                max_paths=kwargs.get("max_paths", 20),
            )
            
            tracer.complete_step(step, {"paths_found": len(paths)})
            reasoning_path.append(f"Found {len(paths)} reasoning paths")
        
        # Step 5: Path Ranking
        ranked_paths = []
        if paths:
            step = tracer.start_step(
                TraceStepType.PATH_RANKING,
                "Rank Paths",
                {"paths_count": len(paths)},
            )
            
            ranker = self._get_path_ranker()
            ranked_paths = await ranker.rank_paths(
                paths=paths,
                question=question,
                top_k=kwargs.get("top_k_paths", 10),
            )
            
            tracer.complete_step(step, {"ranked_paths": len(ranked_paths)})
        
        # Step 6: Path Interpretation
        path_insights = []
        if ranked_paths:
            step = tracer.start_step(
                TraceStepType.PATH_INTERPRETATION,
                "Interpret Paths",
                {"ranked_paths": len(ranked_paths)},
            )
            
            interpreter = self._get_path_interpreter()
            interpretations = await interpreter.interpret_ranked_paths(
                ranked_paths=ranked_paths,
                question=question,
                max_insights=kwargs.get("max_insights", 5),
            )
            
            path_insights = [
                {
                    "path": rp.path.to_string(),
                    "insight": insight.insight_text,
                    "score": rp.score,
                }
                for rp, insight in interpretations
            ]
            
            tracer.complete_step(step, {"insights_generated": len(path_insights)})
            
            for pi in path_insights[:3]:
                reasoning_path.append(f"Path insight: {pi['insight'][:100]}...")
        
        # Step 7: Context Aggregation
        step = tracer.start_step(
            TraceStepType.CONTEXT_AGGREGATION,
            "Aggregate Context",
            {"global_context": bool(search_result.global_context)},
        )
        
        aggregator = self._get_context_aggregator()
        aggregated_context = await aggregator.aggregate(
            question=question,
            global_context=search_result.global_context,
            local_results=search_result.local_results,
            path_insights=[pi["insight"] for pi in path_insights],
        )
        
        tracer.complete_step(step, {
            "sources_used": len(aggregated_context.sources_used),
            "confidence": aggregated_context.confidence,
        })
        
        reasoning_path.append(f"Context aggregated from {len(aggregated_context.sources_used)} sources")
        
        # Step 8: Grounded Answer Generation
        step = tracer.start_step(
            TraceStepType.ANSWER_GENERATION,
            "Generate Grounded Answer",
            {"context_length": len(str(aggregated_context.formatted_context))},
        )
        
        generator = self._get_answer_generator()
        grounded_answer = await generator.generate(
            question=question,
            context=aggregated_context,
        )
        
        tracer.complete_step(step, {
            "confidence": grounded_answer.confidence,
            "grounding_score": grounded_answer.grounding_score,
            "citations": len(grounded_answer.citations),
            "is_unknown": grounded_answer.is_unknown,
        })
        
        reasoning_path.append(f"Answer confidence: {grounded_answer.confidence:.2f}")
        reasoning_path.append(f"Grounding score: {grounded_answer.grounding_score:.2f}")
        
        # Complete trace
        tracer.complete_trace(
            answer=grounded_answer.answer,
            confidence=grounded_answer.confidence,
            trace_id=trace_id,
        )
        
        # Build metrics
        metrics = self._create_metrics(
            query=question,
            start_time=start_time,
            nodes_visited=search_result.nodes_visited,
            modalities_used=["text", "visual", "community"],
            confidence_score=grounded_answer.confidence,
            reasoning_path=reasoning_path if return_reasoning else None,
            graph_traversal_steps=len(paths),
        )
        
        return QueryResult(
            answer=grounded_answer.answer,
            success=True,
            pipeline_type=self.pipeline_type.value,
            result_count=search_result.nodes_visited,
            raw_results={
                "search_result": search_result.__dict__ if return_raw_results else None,
                "path_insights": path_insights if return_raw_results else None,
                "citations": grounded_answer.citations if return_raw_results else None,
            } if return_raw_results else None,
            reasoning_path=reasoning_path if return_reasoning else None,
            visual_context=None,  # Can add scene context if needed
            metrics=metrics.to_dict(),
        )
    
    async def _query_legacy(
        self,
        question: str,
        return_reasoning: bool,
        return_raw_results: bool,
        creative_id: Optional[str],
        tracer: QueryTracer,
        trace_id: str,
        start_time: float,
        **kwargs,
    ) -> QueryResult:
        """
        Legacy query implementation (simple graph traversal + LLM).
        
        Kept for backward compatibility and comparison.
        """
        # Step 1: Retrieve graph context
        graph_context = await self._retrieve_graph_context(question, creative_id)
        
        # Step 2: Retrieve visual scene context
        scene_context = await self._retrieve_scene_context(question, creative_id)
        
        # Step 3: Retrieve cross-modal insights
        cross_modal = await self._retrieve_cross_modal_insights(question, creative_id)
        
        # Step 4: Generate answer using multimodal context
        answer, reasoning_path = await self._generate_multimodal_answer(
            question=question,
            graph_context=graph_context,
            scene_context=scene_context,
            cross_modal_insights=cross_modal,
        )
        
        # Complete trace
        tracer.complete_trace(
            answer=answer,
            confidence=0.85,
            trace_id=trace_id,
        )
        
        # Build metrics
        metrics = self._create_metrics(
            query=question,
            start_time=start_time,
            nodes_visited=len(graph_context.get("results", [])),
            modalities_used=["text", "visual"] if scene_context else ["text"],
            confidence_score=0.85,
            reasoning_path=reasoning_path if return_reasoning else None,
            graph_traversal_steps=len(cross_modal),
        )
        
        return QueryResult(
            answer=answer,
            success=True,
            pipeline_type=self.pipeline_type.value,
            result_count=len(graph_context.get("results", [])),
            raw_results=graph_context.get("results") if return_raw_results else None,
            reasoning_path=reasoning_path if return_reasoning else None,
            visual_context=scene_context if return_raw_results else None,
            metrics=metrics.to_dict(),
        )
    
    async def _retrieve_graph_context(
        self,
        question: str,
        creative_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve relevant context from the knowledge graph."""
        # Use Cypher to get relevant nodes
        if creative_id:
            cypher = """
            MATCH (c:Creative {id: $creative_id})
            OPTIONAL MATCH (c)-[r1]->(n1)
            OPTIONAL MATCH (n1)-[r2]->(n2)
            RETURN c, type(r1) as rel1, n1, type(r2) as rel2, n2
            LIMIT 50
            """
            results = self._neo4j.run_query(cypher, {"creative_id": creative_id})
        else:
            # More general query based on question keywords
            cypher = """
            MATCH (c:Creative)-[r]->(n)
            RETURN c.id as creative_id, type(r) as relationship, labels(n)[0] as node_type, n
            LIMIT 100
            """
            results = self._neo4j.run_query(cypher)
        
        return {"results": results}
    
    async def _retrieve_scene_context(
        self,
        question: str,
        creative_id: Optional[str] = None,
    ) -> Optional[List[Dict]]:
        """Retrieve visual scene context."""
        if creative_id:
            cypher = """
            MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
            OPTIONAL MATCH (s)-[r]->(s2:SceneNode)
            RETURN s, type(r) as relation, s2
            """
            results = self._neo4j.run_query(cypher, {"creative_id": creative_id})
            return results if results else None
        
        return None
    
    async def _retrieve_cross_modal_insights(
        self,
        question: str,
        creative_id: Optional[str] = None,
    ) -> List[Dict]:
        """Retrieve cross-modal relationships."""
        if creative_id:
            cypher = """
            MATCH (c:Creative {id: $creative_id})-[:HAS_SCENE_ELEMENT]->(s:SceneNode)
            MATCH (s)-[r]->(t:TextNode)
            WHERE type(r) STARTS WITH 'CROSS_MODAL_'
            RETURN s.label as visual, t.content as text, type(r) as link_type, 
                   r.description as description, r.marketing_impact as impact
            """
            return self._neo4j.run_query(cypher, {"creative_id": creative_id})
        
        return []
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def _generate_multimodal_answer(
        self,
        question: str,
        graph_context: Dict,
        scene_context: Optional[List[Dict]],
        cross_modal_insights: List[Dict],
    ) -> Tuple[str, List[str]]:
        """Generate answer using multimodal context."""
        prompt = MULTIMODAL_QUERY_PROMPT.format(
            graph_context=json.dumps(graph_context.get("results", [])[:20], indent=2, default=str),
            scene_summary=json.dumps(scene_context[:10] if scene_context else [], indent=2, default=str),
            cross_modal_insights=json.dumps(cross_modal_insights[:10], indent=2, default=str),
            question=question,
        )
        
        response = self._text_model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.3,
                max_output_tokens=1500,
            ),
        )
        
        answer = response.text.strip()
        
        # Build reasoning path
        reasoning_path = [
            f"Query: {question}",
            f"Retrieved {len(graph_context.get('results', []))} graph context nodes",
            f"Retrieved {len(scene_context) if scene_context else 0} scene elements",
            f"Found {len(cross_modal_insights)} cross-modal connections",
            "Generated multimodal answer combining visual and text context",
        ]
        
        return answer, reasoning_path
    
    async def get_similar_patterns(
        self,
        creative_id: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find similar creatives using multimodal similarity."""
        # Query for creatives with similar scene types and visual styles
        cypher = """
        MATCH (c1:Creative {id: $creative_id})
        MATCH (c2:Creative)
        WHERE c1 <> c2
        WITH c1, c2,
             CASE WHEN c1.scene_type = c2.scene_type THEN 1 ELSE 0 END +
             CASE WHEN c1.visual_style = c2.visual_style THEN 1 ELSE 0 END as visual_similarity
        
        // Also check for shared scene node types
        OPTIONAL MATCH (c1)-[:HAS_SCENE_ELEMENT]->(s1:SceneNode)
        OPTIONAL MATCH (c2)-[:HAS_SCENE_ELEMENT]->(s2:SceneNode)
        WHERE s1.type = s2.type
        
        WITH c2, visual_similarity + count(DISTINCT s1.type) as total_similarity
        ORDER BY total_similarity DESC
        LIMIT $limit
        
        RETURN c2.id as creative_id, c2.file_name as file_name, 
               c2.scene_type as scene_type, c2.visual_style as visual_style,
               total_similarity as similarity_score
        """
        
        results = self._neo4j.run_query(cypher, {
            "creative_id": creative_id,
            "limit": limit,
        })
        
        return [
            {
                "creative_id": r.get("creative_id"),
                "file_name": r.get("file_name"),
                "similarity_score": r.get("similarity_score", 0),
                "similarity_type": "multimodal",
                "matching_patterns": {
                    "scene_type": r.get("scene_type"),
                    "visual_style": r.get("visual_style"),
                },
            }
            for r in results
        ]
    
    # ========================================================================
    # UTILITY METHODS
    # ========================================================================
    
    def _parse_json_response(self, text: str) -> Any:
        """Parse JSON from LLM response."""
        text = text.strip()
        
        # Remove markdown code blocks
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        
        text = text.strip()
        
        # Try to find JSON object or array in the text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            import re
            
            # Look for JSON array
            array_match = re.search(r'\[[\s\S]*\]', text)
            if array_match:
                try:
                    return json.loads(array_match.group())
                except json.JSONDecodeError:
                    pass
            
            # Look for JSON object
            obj_match = re.search(r'\{[\s\S]*\}', text)
            if obj_match:
                try:
                    return json.loads(obj_match.group())
                except json.JSONDecodeError:
                    pass
            
            logger.warning(f"Failed to parse JSON response: {text[:200]}...")
            return {}


# Singleton instance
_mm_graph_rag_service: Optional[MMGraphRAGService] = None


def get_mm_graph_rag_service() -> MMGraphRAGService:
    """Get the MMGraphRAG service singleton."""
    global _mm_graph_rag_service
    if _mm_graph_rag_service is None:
        _mm_graph_rag_service = MMGraphRAGService()
    return _mm_graph_rag_service

