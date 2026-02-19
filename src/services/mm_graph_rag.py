"""
MMGraphRAG - Multimodal Graph RAG implementation.

Based on the MMGraphRAG paper (arxiv 2507.20804), this implements:
1. Paper-style indexing (creative preprocessor + Text2KG + Img2Graph 5-step)
2. Cross-modal fusion with enhanced CMEL
3. Hybrid-granularity retrieval
4. Hybrid generation (paper-style LLM+MLLM orchestration)
5. Path/community extension layers
6. Query tracing and observability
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
)
from src.services.text_to_cypher import get_text_to_cypher_service, TextToCypherService
from src.models.asset import ExtractedAssets
from src.models.semantic_graph import SemanticGraph, UnifiedNode, GraphEdge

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
from src.services.asset_linker import get_asset_linker, AssetLinker
from src.services.cross_modal_linker import get_cross_modal_linker, CrossModalLinker
from src.services.creative_preprocessor import (
    CreativePreprocessor,
    get_creative_preprocessor,
)
from src.services.text2kg_builder import Text2KGBuilder, get_text2kg_builder
from src.services.img2graph_builder import Img2GraphBuilder, get_img2graph_builder
from src.services.mm_hybrid_generator import MMHybridGenerator, get_mm_hybrid_generator
from src.models.semantic_graph import CMELResult, GlobalEntity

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

VISUAL_QUERY_PROMPT = """You are analyzing an advertising creative knowledge graph with visual scene information.

## Knowledge Graph Context:
{graph_context}

## Visual Scene Summary:
{scene_summary}

## User Question:
{question}

Provide a comprehensive answer that:
1. Addresses the question directly using visual information from the scene graph
2. Explains the marketing significance of visual elements
3. Cites specific nodes/relationships from the graph when relevant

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
        mm_hybrid_generator: Optional[MMHybridGenerator] = None,
        query_tracer: Optional[QueryTracer] = None,
        cache: Optional[RedisCache] = None,
        creative_preprocessor: Optional[CreativePreprocessor] = None,
        text2kg_builder: Optional[Text2KGBuilder] = None,
        img2graph_builder: Optional[Img2GraphBuilder] = None,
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
        self._mm_hybrid_generator = mm_hybrid_generator
        self._query_tracer = query_tracer
        self._cache = cache
        self._creative_preprocessor = creative_preprocessor
        self._text2kg_builder = text2kg_builder
        self._img2graph_builder = img2graph_builder
    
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

    def _get_mm_hybrid_generator(self) -> MMHybridGenerator:
        if self._mm_hybrid_generator is None:
            self._mm_hybrid_generator = get_mm_hybrid_generator()
        return self._mm_hybrid_generator

    def _get_creative_preprocessor(self) -> CreativePreprocessor:
        if self._creative_preprocessor is None:
            self._creative_preprocessor = get_creative_preprocessor()
        return self._creative_preprocessor

    def _get_text2kg_builder(self) -> Text2KGBuilder:
        if self._text2kg_builder is None:
            self._text2kg_builder = get_text2kg_builder()
        return self._text2kg_builder

    def _get_img2graph_builder(self) -> Img2GraphBuilder:
        if self._img2graph_builder is None:
            self._img2graph_builder = get_img2graph_builder()
        return self._img2graph_builder
    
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
    
    def _get_cross_modal_linker(self) -> CrossModalLinker:
        """Get cross-modal linker for CMEL processing."""
        return get_cross_modal_linker()
    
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
    
    async def build_paper_mmkg(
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
        Canonical paper-style ingestion entrypoint.

        Flow:
        1. Creative preprocessing (text chunks + feature blocks)
        2. Text2KG
        3. Img2Graph (5-step adapted flow)
        4. Enhanced CMEL + fusion
        5. Store MMKG to Neo4j + entity vectors to Qdrant
        """
        logger.info("Building paper MMKG for creative %s", creative_id)

        self._create_creative_node(
            creative_id=creative_id,
            file_name=file_name,
            media_type=media_type,
            source=source,
            competitor_id=competitor_id,
            competitor_name=competitor_name,
        )

        preprocessor = self._get_creative_preprocessor()
        text2kg = self._get_text2kg_builder()
        img2graph = self._get_img2graph_builder()
        linker = self._get_cross_modal_linker()

        preprocessed = await preprocessor.preprocess(
            creative_id=creative_id,
            extracted_assets=extracted_assets,
            visual_data=visual_data,
            mime_type=mime_type,
        )

        text_kg = await text2kg.build(
            creative_id=creative_id,
            text_chunks=preprocessed.text_chunks,
            extracted_assets=extracted_assets,
        )

        image_kg = await img2graph.build(
            creative_id=creative_id,
            feature_blocks=preprocessed.feature_blocks,
            extracted_assets=extracted_assets,
        )

        scene_nodes_for_cmel = []
        for entity in image_kg.get("entities", []):
            attrs = dict(entity.get("attributes", {}))
            if "description" not in attrs and entity.get("description"):
                attrs["description"] = entity["description"]
            scene_nodes_for_cmel.append({
                "id": entity["id"],
                "type": entity.get("type", "object"),
                "label": entity.get("label", ""),
                "attributes": attrs,
            })

        text_nodes_for_cmel = [
            {
                "id": entity["id"],
                "type": entity.get("type", "text"),
                "content": entity.get("description", ""),
            }
            for entity in text_kg.get("entities", [])
        ]

        relation_mapping = {
            "LOCATED_IN": "LOCATED_IN",
            "NEXT_TO": "NEXT_TO",
            "IN_FRONT_OF": "IN_FRONT_OF",
            "ABOVE": "ABOVE",
            "BELOW": "BELOW",
            "HOLDS": "HOLDS",
            "USES": "USES",
            "POINTS_TO": "POINTS_TO",
            "LOOKS_AT": "LOOKS_AT",
            "WEARS": "WEARS",
            "SPEAKS_ABOUT": "SPEAKS_ABOUT",
            "DEMONSTRATES": "DEMONSTRATES",
            "PROMOTES": "PROMOTES",
            "EVOKES": "EVOKES",
            "LEADS_TO": "LEADS_TO",
            "FOLLOWS": "APPEARS_AFTER",
            "SUPPORTED_BY": "DEMONSTRATES",
            "APPEARS_BEFORE": "APPEARS_BEFORE",
            "APPEARS_AFTER": "APPEARS_AFTER",
            "APPEARS_WITH": "APPEARS_WITH",
            "BELONGS_TO_BRAND": "BELONGS_TO_BRAND",
            "SHOWS_LOGO": "SHOWS_LOGO",
        }

        # CMEL candidate generation should be text-graph-structure guided first.
        cmel_edges: List[GraphEdge] = []
        for rel in text_kg.get("relations", []):
            rel_type = relation_mapping.get((rel.get("relation") or "").upper(), "APPEARS_WITH")
            cmel_edges.append(GraphEdge(
                source=rel.get("source", ""),
                target=rel.get("target", ""),
                relation=rel_type,
                weight=rel.get("weight", 1.0),
                description=rel.get("description"),
            ))
        # Keep image relations as secondary signal.
        for rel in image_kg.get("relations", []):
            rel_type = relation_mapping.get((rel.get("relation") or "").upper(), "APPEARS_WITH")
            cmel_edges.append(GraphEdge(
                source=rel.get("source", ""),
                target=rel.get("target", ""),
                relation=rel_type,
                weight=rel.get("weight", 1.0),
                description=rel.get("description"),
            ))

        cmel_result = await linker.link_creative_enhanced(
            creative_id=creative_id,
            scene_nodes=scene_nodes_for_cmel,
            text_nodes=text_nodes_for_cmel,
            existing_relations=cmel_edges,
            context_chunks="\n".join(chunk.text for chunk in preprocessed.text_chunks),
            scene_metadata=image_kg.get("global_entity"),
        )

        aligned_pairs = []
        for visual_id, text_id in cmel_result.aligned_pairs:
            mm_entity_id = f"mm_{creative_id}_{visual_id}_{text_id}"
            aligned_pairs.append({
                "visual_id": visual_id,
                "text_id": text_id,
                "score": cmel_result.get_alignment_score(visual_id, text_id),
                "mm_entity_id": mm_entity_id,
            })

        canonical_global_entity = image_kg.get("global_entity")
        if cmel_result.global_entity:
            canonical_global_entity = {
                "id": cmel_result.global_entity.id,
                "scene_description": cmel_result.global_entity.scene_description,
                "main_subject": cmel_result.global_entity.main_subject,
                "scene_type": cmel_result.global_entity.scene_type,
                "mood": cmel_result.global_entity.mood,
                "visual_style": cmel_result.global_entity.visual_style,
                "dominant_colors": cmel_result.global_entity.dominant_colors,
                "local_entity_ids": cmel_result.global_entity.local_entity_ids,
                "aligned_text_entity_id": cmel_result.global_entity.aligned_text_entity_id,
                "alignment_confidence": cmel_result.global_entity.alignment_confidence,
                "source": "cmel_global_entity",
            }
        elif canonical_global_entity:
            canonical_global_entity = {
                **canonical_global_entity,
                "source": "img2graph_fallback",
            }

        save_stats = self._neo4j.save_paper_mmkg(
            creative_id=creative_id,
            text_entities=text_kg.get("entities", []),
            text_relations=text_kg.get("relations", []),
            image_entities=image_kg.get("entities", []),
            image_relations=image_kg.get("relations", []),
            feature_blocks=image_kg.get("feature_blocks", []),
            block_links=image_kg.get("block_links", []),
            global_entity=canonical_global_entity,
            aligned_pairs=aligned_pairs,
            enhanced_entities=cmel_result.enhanced_entities,
        )

        await self._embed_mmkg_entities(
            creative_id=creative_id,
            text_entities=text_kg.get("entities", []),
            image_entities=image_kg.get("entities", []),
            global_entity=canonical_global_entity,
            aligned_pairs=aligned_pairs,
            feature_blocks=image_kg.get("feature_blocks", []),
        )

        # Keep extension layers enabled
        asyncio.create_task(self._trigger_incremental_update(creative_id))

        block_links = image_kg.get("block_links", [])
        feature_blocks = image_kg.get("feature_blocks", [])
        block_link_rate = (
            len(block_links) / max(1, len(feature_blocks))
            if feature_blocks else 0.0
        )
        alignment_rate = len(cmel_result.aligned_pairs) / max(1, len(image_kg.get("entities", [])))
        mmkg_quality_score = min(
            1.0,
            (0.65 * alignment_rate) + (0.35 * block_link_rate),
        )
        multimodal_evidence_usage = min(1.0, len(block_links) / max(1, len(image_kg.get("entities", []))))

        return {
            "pipeline": "paper_mmkg",
            "creative_id": creative_id,
            "text_entities": save_stats.get("text_entities", 0),
            "image_entities": save_stats.get("image_entities", 0),
            "feature_blocks": save_stats.get("feature_blocks", 0),
            "text_relations": save_stats.get("text_relations", 0),
            "image_relations": save_stats.get("image_relations", 0),
            "cmel_aligned": len(cmel_result.aligned_pairs),
            "cmel_enhanced": len(cmel_result.enhanced_entities),
            "mm_entities": save_stats.get("mm_entities", 0),
            "has_global_entity": cmel_result.global_entity is not None,
            "block_entity_scores_count": len(image_kg.get("block_entity_scores", [])),
            "relation_evidences_count": len(image_kg.get("relation_evidences", [])),
            "global_entity_source": image_kg.get("global_entity_source"),
            "block_link_rate": block_link_rate,
            "cmel_alignment_rate": alignment_rate,
            "multimodal_evidence_usage": multimodal_evidence_usage,
            "paper_fallback_rate": 0.0 if cmel_result.global_entity else 1.0,
            "mmkg_quality_score": mmkg_quality_score,
        }

    async def _embed_mmkg_entities(
        self,
        creative_id: str,
        text_entities: List[Dict[str, Any]],
        image_entities: List[Dict[str, Any]],
        global_entity: Optional[Dict[str, Any]] = None,
        aligned_pairs: Optional[List[Dict[str, Any]]] = None,
        feature_blocks: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Embed paper MMKG entities into dedicated Qdrant collection."""
        try:
            from src.services.embedder import get_embedding_service
            embedder = get_embedding_service()

            points = []
            all_entities: list[tuple[str, dict]] = []
            all_entities.extend(("text", e) for e in text_entities)
            all_entities.extend(("image", e) for e in image_entities)
            if global_entity:
                all_entities.append(("global", global_entity))

            # MMEntities from aligned pairs
            for pair in (aligned_pairs or []):
                mm_id = pair.get("mm_entity_id", "")
                visual_id = pair.get("visual_id", "")
                text_id = pair.get("text_id", "")
                v_label = next(
                    (e.get("label", "") for e in image_entities if e.get("id") == visual_id),
                    visual_id,
                )
                t_label = next(
                    (e.get("name", "") or e.get("label", "") for e in text_entities if e.get("id") == text_id),
                    text_id,
                )
                all_entities.append(("mm_entity", {
                    "id": mm_id,
                    "label": f"{v_label} / {t_label}",
                    "description": f"Fused entity: visual '{v_label}' aligned with text '{t_label}' (score={pair.get('score', 0):.2f})",
                    "type": "mm_entity",
                }))

            # Feature blocks
            for block in (feature_blocks or []):
                all_entities.append(("feature_block", {
                    "id": block.get("id", ""),
                    "label": block.get("label", ""),
                    "description": block.get("description", ""),
                    "type": block.get("block_type", "segment"),
                }))

            texts = []
            for modality, entity in all_entities:
                label = entity.get("name") or entity.get("label") or entity.get("id", "")
                description = entity.get("description") or entity.get("scene_description", "")
                texts.append(f"[{modality}] {label}. {description}")

            if not texts:
                return

            embeddings = await embedder.generate_embeddings_batch(texts)
            for idx, ((modality, entity), embedding) in enumerate(zip(all_entities, embeddings)):
                entity_id = entity.get("id", f"{modality}_{idx}")
                points.append({
                    "id": str(uuid4()),
                    "vector": embedding,
                    "payload": {
                        "creative_id": creative_id,
                        "entity_id": entity_id,
                        "entity_type": entity.get("type", modality),
                        "modality": modality,
                        "label": entity.get("name") or entity.get("label"),
                        "description": entity.get("description") or entity.get("scene_description", ""),
                    },
                })

            if points:
                await self._qdrant.upsert_vectors_batch(
                    points=points,
                    collection_name=self._qdrant.mmkg_collection_name,
                )
        except Exception as exc:
            logger.warning("Failed to embed MMKG entities for %s: %s", creative_id, exc)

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
        Backward-compatible ingestion wrapper.

        If paper indexing mode is enabled, delegates to `build_paper_mmkg`.
        Otherwise falls back to legacy visual/scene graph path.
        """
        if (settings.mm_indexing_mode or "").lower().startswith("paper"):
            return await self.build_paper_mmkg(
                creative_id=creative_id,
                extracted_assets=extracted_assets,
                visual_data=visual_data,
                mime_type=mime_type,
                file_name=file_name,
                media_type=media_type,
                source=source,
                competitor_id=competitor_id,
                competitor_name=competitor_name,
                **kwargs,
            )
        return await self._build_legacy_knowledge_graph(
            creative_id=creative_id,
            extracted_assets=extracted_assets,
            visual_data=visual_data,
            mime_type=mime_type,
            file_name=file_name,
            media_type=media_type,
            source=source,
            competitor_id=competitor_id,
            competitor_name=competitor_name,
            **kwargs,
        )

    async def _build_legacy_knowledge_graph(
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
        """Legacy ingestion path kept for rollout fallback."""
        logger.info(f"Building MMGraphRAG legacy knowledge graph for creative {creative_id}")
        
        stats = {
            "creative": 0,
            "scene_nodes": 0,
            "scene_edges": 0,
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
        
        if visual_data:
            # Extract scene graph (visual only)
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
        
        # Step 3: Also create legacy nodes from ExtractedAssets for compatibility
        legacy_stats = await self._create_legacy_nodes(creative_id, extracted_assets)
        stats["legacy_nodes"] = sum(legacy_stats.values())
        
        # Step 4: Enhanced CMEL - Cross-Modal Entity Linking
        cmel_result = None
        if scene_graph and scene_graph.get("scene_nodes"):
            cmel_result = await self._run_enhanced_cmel(
                creative_id=creative_id,
                scene_graph=scene_graph,
                extracted_assets=extracted_assets,
                scene_metadata=scene_graph.get("scene_summary"),
            )
            if cmel_result:
                stats["cmel_aligned"] = len(cmel_result.aligned_pairs)
                stats["cmel_enhanced"] = len(cmel_result.enhanced_entities)
                stats["has_global_entity"] = cmel_result.global_entity is not None
        
        logger.info(f"MMGraphRAG knowledge graph built: {stats}")
        
        # Step 5: Link similar assets across creatives (runs in background)
        # This embeds scene nodes and creates SIMILAR_TO relationships
        asyncio.create_task(self._trigger_asset_linking(creative_id))
        
        # Trigger incremental updates for community detection/summarization
        # This is done in background to not block the response
        asyncio.create_task(self._trigger_incremental_update(creative_id))
        
        return {
            "pipeline": self.pipeline_type.value,
            "creative_id": creative_id,
            **stats,
            "scene_summary": scene_graph.get("scene_summary") if scene_graph else None,
            "cmel_result": cmel_result.to_summary() if cmel_result else None,
        }
    
    async def _trigger_asset_linking(self, creative_id: str) -> None:
        """Trigger cross-creative asset linking after building knowledge graph."""
        try:
            asset_linker = get_asset_linker()
            result = await asset_linker.link_similar_assets(creative_id)
            logger.info(
                f"Asset linking completed for creative {creative_id}: "
                f"{result.scene_nodes_embedded} nodes embedded, "
                f"{result.similar_assets_found} similar found, "
                f"{result.links_created} links created"
            )
        except Exception as e:
            # Don't fail the main operation if asset linking fails
            logger.warning(f"Asset linking failed for creative {creative_id}: {e}")
    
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
    
    # =========================================================================
    # ENHANCED CMEL (Cross-Modal Entity Linking)
    # =========================================================================
    
    async def _run_enhanced_cmel(
        self,
        creative_id: str,
        scene_graph: Dict[str, Any],
        extracted_assets: ExtractedAssets,
        scene_metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[CMELResult]:
        """
        Run enhanced CMEL (Cross-Modal Entity Linking) pipeline.
        
        This implements the MMGraphRAG paper's approach:
        1. Build weighted adjacency matrix with relation weights
        2. Laplacian spectral clustering with DBSCAN
        3. Two-stage linking: candidate generation + LLM alignment
        4. Entity enhancement for unaligned visual entities
        5. Global entity construction
        
        Args:
            creative_id: The creative ID
            scene_graph: Extracted scene graph with nodes and edges
            extracted_assets: Legacy extracted assets (for text nodes)
            scene_metadata: Scene summary metadata
            
        Returns:
            CMELResult with aligned pairs, enhancements, and global entity
        """
        logger.info(f"Running enhanced CMEL for creative {creative_id}")
        
        try:
            cross_modal_linker = self._get_cross_modal_linker()
            
            # Prepare scene nodes from scene graph
            scene_nodes = scene_graph.get("scene_nodes", [])
            if not scene_nodes:
                logger.info("No scene nodes available for CMEL")
                return None
            
            # Build text nodes from extracted assets (legacy format)
            text_nodes = self._build_text_nodes_from_assets(extracted_assets)
            
            # Build existing relations from scene edges
            existing_relations = self._build_relations_from_edges(
                scene_graph.get("scene_edges", [])
            )
            
            # Build context chunks from extracted assets descriptions
            context_chunks = self._build_context_chunks(extracted_assets)
            
            # Run enhanced CMEL pipeline
            cmel_result = await cross_modal_linker.link_creative_enhanced(
                creative_id=creative_id,
                scene_nodes=scene_nodes,
                text_nodes=text_nodes,
                existing_relations=existing_relations,
                context_chunks=context_chunks,
                scene_metadata=scene_metadata,
            )
            
            # Store results in Neo4j
            if cmel_result:
                await self._store_cmel_result(creative_id, cmel_result)
            
            logger.info(
                f"Enhanced CMEL completed for {creative_id}: "
                f"{len(cmel_result.aligned_pairs)} aligned, "
                f"{len(cmel_result.enhanced_entities)} enhanced"
            )
            
            return cmel_result
            
        except Exception as e:
            logger.warning(f"Enhanced CMEL failed for creative {creative_id}: {e}")
            return None
    
    def _build_text_nodes_from_assets(
        self,
        extracted: ExtractedAssets,
    ) -> List[Dict[str, Any]]:
        """Convert ExtractedAssets to text node format for CMEL."""
        text_nodes = []
        
        # Convert hooks to text nodes
        for i, hook in enumerate(extracted.hooks):
            text_nodes.append({
                "id": f"hook_{i}",
                "type": "hook",
                "content": hook.description or hook.text_content or "",
                "hook_type": hook.hook_type,
            })
        
        # Convert CTAs to text nodes
        for i, cta in enumerate(extracted.ctas):
            text_nodes.append({
                "id": f"cta_{i}",
                "type": "cta",
                "content": cta.text_content or cta.description or "",
                "cta_type": cta.cta_type,
            })
        
        # Convert scenarios to text nodes
        for i, scenario in enumerate(extracted.scenarios):
            text_nodes.append({
                "id": f"scenario_{i}",
                "type": "scenario",
                "content": scenario.description or "",
                "setting": scenario.setting,
            })
        
        # Convert emotions to text nodes
        for i, emotion in enumerate(extracted.emotions):
            text_nodes.append({
                "id": f"emotion_{i}",
                "type": "emotion",
                "content": f"{emotion.primary_emotion}: {emotion.description}",
                "intensity": emotion.intensity,
            })
        
        return text_nodes
    
    def _build_relations_from_edges(
        self,
        scene_edges: List[Dict[str, Any]],
    ) -> List[GraphEdge]:
        """Convert scene edges to GraphEdge objects for CMEL."""
        relations = []
        
        for edge in scene_edges:
            relation_type = edge.get("relation", "RELATED_TO").upper()
            
            # Map scene relations to our RelationType
            relation_mapping = {
                "NEAR": "NEXT_TO",
                "ABOVE": "ABOVE",
                "BELOW": "BELOW",
                "LEFT_OF": "NEXT_TO",
                "RIGHT_OF": "NEXT_TO",
                "HOLDING": "HOLDS",
                "USING": "USES",
                "LOOKING_AT": "LOOKS_AT",
                "INTERACTING_WITH": "USES",
                "CONTAINS": "LOCATED_IN",
                "PART_OF": "LOCATED_IN",
            }
            
            mapped_relation = relation_mapping.get(relation_type, "NEXT_TO")
            
            relations.append(GraphEdge(
                source=edge.get("source", ""),
                target=edge.get("target", ""),
                relation=mapped_relation,
                weight=edge.get("confidence", 1.0),
            ))
        
        return relations
    
    def _build_context_chunks(
        self,
        extracted: ExtractedAssets,
    ) -> str:
        """Build context text from extracted assets for entity enhancement."""
        chunks = []
        
        # Add hook descriptions
        for hook in extracted.hooks:
            if hook.description:
                chunks.append(f"Hook: {hook.description}")
        
        # Add scenario descriptions
        for scenario in extracted.scenarios:
            if scenario.description:
                chunks.append(f"Scenario: {scenario.description}")
        
        # Add context descriptions
        for context in extracted.contexts:
            if context.description:
                chunks.append(f"Context: {context.description}")
        
        # Add speaker descriptions
        for speaker in extracted.speakers:
            if speaker.description:
                chunks.append(f"Speaker: {speaker.description}")
        
        # Add object descriptions
        for obj in extracted.objects:
            if obj.description:
                chunks.append(f"Object: {obj.description}")
        
        return "\n".join(chunks)
    
    async def _store_cmel_result(
        self,
        creative_id: str,
        result: CMELResult,
    ) -> None:
        """Store CMEL result in Neo4j."""
        try:
            cross_modal_linker = self._get_cross_modal_linker()
            counts = await cross_modal_linker.store_cmel_result_in_neo4j(
                creative_id, result
            )
            logger.info(f"Stored CMEL result for {creative_id}: {counts}")
        except Exception as e:
            logger.warning(f"Failed to store CMEL result: {e}")
    
    # =========================================================================
    # UNIFIED SEMANTIC GRAPH (NEW APPROACH)
    # =========================================================================
    
    async def build_semantic_graph(
        self,
        creative_id: str,
        video_data: bytes,
        mime_type: str = "video/mp4",
        file_name: str = "",
        media_type: str = "video",
        source: str = "upload",
        competitor_id: Optional[str] = None,
        competitor_name: Optional[str] = None,
        use_yolo: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Build UNIFIED semantic graph from video.
        
        This is the NEW approach that:
        1. Makes ONE call to Gemini to extract semantic graph
        2. Each node has BOTH:
           - Rich attributes (clothing_color, brand, etc.)
           - Graph relationships (HOLDS, LOCATED_IN, etc.)
        3. Eliminates the legacy split between ExtractedAssets and SceneNodes
        
        When use_yolo=True (or settings.yolo_enabled):
        - First runs YOLOv8 to detect objects/people on frames
        - Crops each detection and sends to LLM individually
        - Merges YOLO-enriched analysis with semantic graph
        
        Use this instead of build_knowledge_graph() for better results.
        
        Args:
            use_yolo: If True, run YOLO pre-detection. None = use settings.yolo_enabled.
        """
        # Backward-compatible wrapper: route to canonical paper MMKG ingestion.
        if (settings.mm_indexing_mode or "").lower().startswith("paper"):
            logger.warning(
                "build_semantic_graph is deprecated in paper mode; routing to build_paper_mmkg"
            )
            from src.services.vision_analyzer import get_vision_analyzer

            vision = get_vision_analyzer()
            yolo_enabled = use_yolo if use_yolo is not None else settings.yolo_enabled
            if yolo_enabled:
                extracted_assets, _ = await vision.analyze_video_with_yolo(video_data, mime_type)
            else:
                extracted_assets = await vision.analyze_video(video_data, mime_type)

            return await self.build_paper_mmkg(
                creative_id=creative_id,
                extracted_assets=extracted_assets,
                visual_data=video_data,
                mime_type=mime_type,
                file_name=file_name,
                media_type=media_type,
                source=source,
                competitor_id=competitor_id,
                competitor_name=competitor_name,
            )

        # Determine if YOLO should be used
        yolo_enabled = use_yolo if use_yolo is not None else settings.yolo_enabled
        
        if yolo_enabled:
            return await self._build_semantic_graph_with_yolo(
                creative_id=creative_id,
                video_data=video_data,
                mime_type=mime_type,
                file_name=file_name,
                media_type=media_type,
                source=source,
                competitor_id=competitor_id,
                competitor_name=competitor_name,
            )
        
        logger.info(f"Building unified semantic graph for creative {creative_id}")
        
        stats = {
            "nodes": 0,
            "edges": 0,
            "scene_type": None,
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
        
        # Step 2: Extract semantic graph AND frames using VisionAnalyzer
        from src.services.vision_analyzer import get_vision_analyzer
        vision = get_vision_analyzer()
        
        semantic_graph, node_frames = await vision.extract_semantic_graph_with_frames(
            video_data, 
            mime_type,
            max_frame_dimension=512,  # Smaller frames for storage
        )
        
        # Attach frames to nodes
        attached_count = semantic_graph.attach_frames(node_frames)
        logger.info(f"Attached frames to {attached_count}/{len(semantic_graph.nodes)} nodes")
        
        # Step 3: CMEL - Check for existing similar nodes and deduplicate
        dedup_result = await self._deduplicate_nodes_cmel(
            creative_id=creative_id,
            semantic_graph=semantic_graph,
            similarity_threshold=0.92,  # High threshold to avoid false positives
        )
        
        # Step 4: Convert nodes to Neo4j format and save (now includes frame_base64)
        nodes_data = []
        for node in semantic_graph.nodes:
            # Skip nodes that were linked to existing ones
            if node.id in dedup_result.get("linked_to_existing", {}):
                continue
            node_dict = node.to_neo4j_properties(include_frame=True)
            nodes_data.append(node_dict)
        
        edges_data = []
        for edge in semantic_graph.edges:
            edges_data.append({
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation,
                "weight": edge.weight,
                "description": edge.description,
            })
        
        # Step 6: Save to Neo4j
        metadata = {
            "scene_type": semantic_graph.scene_type,
            "visual_style": semantic_graph.visual_style,
            "mood": semantic_graph.mood,
        }
        
        save_stats = self._neo4j.save_semantic_graph(
            creative_id=creative_id,
            nodes=nodes_data,
            edges=edges_data,
            metadata={k: v for k, v in metadata.items() if v},
        )
        
        # Create links to existing nodes (from deduplication)
        links_created = await self._create_existing_node_links(
            creative_id=creative_id,
            linked_nodes=dedup_result.get("linked_to_existing", {}),
        )
        
        stats["nodes"] = save_stats["nodes"]
        stats["edges"] = save_stats["edges"]
        stats["scene_type"] = semantic_graph.scene_type
        stats["nodes_with_frames"] = attached_count
        stats["deduplicated"] = dedup_result.get("deduplicated_count", 0)
        stats["linked_to_existing"] = links_created
        
        logger.info(f"Unified semantic graph built: {stats}")
        
        # Step 7: Embed nodes for similarity search
        asyncio.create_task(self._embed_semantic_nodes(creative_id, semantic_graph))
        
        return {
            "pipeline": "semantic_graph",
            "creative_id": creative_id,
            "nodes": stats["nodes"],
            "edges": stats["edges"],
            "nodes_with_frames": attached_count,
            "scene_type": stats["scene_type"],
            "visual_style": semantic_graph.visual_style,
            "mood": semantic_graph.mood,
            "deduplicated": stats.get("deduplicated", 0),
            "linked_to_existing": stats.get("linked_to_existing", 0),
            "summary": semantic_graph.to_summary(),
        }
    
    async def _build_semantic_graph_with_yolo(
        self,
        creative_id: str,
        video_data: bytes,
        mime_type: str = "video/mp4",
        file_name: str = "",
        media_type: str = "video",
        source: str = "upload",
        competitor_id: Optional[str] = None,
        competitor_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build semantic graph using YOLO pre-detection + per-crop LLM analysis.
        
        Pipeline:
        1. YOLOv8 detects objects/people on keyframes
        2. Crops each detection, tracks objects across frames
        3. Sends each crop to Gemini for focused analysis
        4. Also runs standard semantic graph extraction for relationships
        5. Merges YOLO-enriched nodes with semantic graph edges
        6. Saves to Neo4j + Qdrant
        
        This gives much richer per-object detail than whole-frame analysis.
        """
        logger.info(f"Building YOLO-enhanced semantic graph for creative {creative_id}")
        
        stats = {
            "nodes": 0,
            "edges": 0,
            "yolo_detections": 0,
            "yolo_tracked_objects": 0,
            "yolo_classes": {},
            "scene_type": None,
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
        
        # Step 2: Run YOLO-enhanced analysis via VisionAnalyzer
        from src.services.vision_analyzer import get_vision_analyzer
        vision = get_vision_analyzer()
        
        extracted_assets, yolo_result = await vision.analyze_video_with_yolo(
            video_data, mime_type
        )
        
        stats["yolo_detections"] = yolo_result.total_detections
        stats["yolo_tracked_objects"] = yolo_result.unique_objects
        stats["yolo_classes"] = yolo_result.class_counts
        
        # Step 3: Also extract semantic graph for relationship structure
        # (YOLO gives us better per-object detail, semantic graph gives edges)
        try:
            semantic_graph, node_frames = await vision.extract_semantic_graph_with_frames(
                video_data, mime_type, max_frame_dimension=512
            )
            stats["scene_type"] = semantic_graph.scene_type
        except Exception as e:
            logger.warning(f"Semantic graph extraction failed, using YOLO-only: {e}")
            semantic_graph = SemanticGraph()
            node_frames = {}
        
        # Step 4: Merge YOLO assets into semantic graph nodes
        yolo_nodes = self._convert_assets_to_unified_nodes(extracted_assets, yolo_result)
        
        # Combine: semantic graph nodes + YOLO-enriched nodes
        all_nodes = list(semantic_graph.nodes)
        existing_labels = {n.label.lower() for n in all_nodes}
        
        for yolo_node in yolo_nodes:
            if yolo_node.label.lower() not in existing_labels:
                all_nodes.append(yolo_node)
                existing_labels.add(yolo_node.label.lower())
        
        # Create a merged graph
        merged_graph = SemanticGraph(
            nodes=all_nodes,
            edges=list(semantic_graph.edges),
            scene_type=semantic_graph.scene_type,
            visual_style=semantic_graph.visual_style,
            dominant_colors=semantic_graph.dominant_colors,
            mood=semantic_graph.mood,
        )
        
        # Attach frames
        attached_count = merged_graph.attach_frames(node_frames)
        
        # Step 5: CMEL deduplication
        dedup_result = await self._deduplicate_nodes_cmel(
            creative_id=creative_id,
            semantic_graph=merged_graph,
            similarity_threshold=0.92,
        )
        
        # Step 6: Save to Neo4j
        nodes_data = []
        for node in merged_graph.nodes:
            if node.id in dedup_result.get("linked_to_existing", {}):
                continue
            node_dict = node.to_neo4j_properties(include_frame=True)
            nodes_data.append(node_dict)
        
        edges_data = []
        for edge in merged_graph.edges:
            edges_data.append({
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation,
                "weight": edge.weight,
                "description": edge.description,
            })
        
        metadata = {
            "scene_type": merged_graph.scene_type,
            "visual_style": merged_graph.visual_style,
            "mood": merged_graph.mood,
            "yolo_enhanced": True,
        }
        
        save_stats = self._neo4j.save_semantic_graph(
            creative_id=creative_id,
            nodes=nodes_data,
            edges=edges_data,
            metadata={k: v for k, v in metadata.items() if v is not None},
        )
        
        links_created = await self._create_existing_node_links(
            creative_id=creative_id,
            linked_nodes=dedup_result.get("linked_to_existing", {}),
        )
        
        stats["nodes"] = save_stats["nodes"]
        stats["edges"] = save_stats["edges"]
        stats["nodes_with_frames"] = attached_count
        stats["deduplicated"] = dedup_result.get("deduplicated_count", 0)
        stats["linked_to_existing"] = links_created
        
        logger.info(f"YOLO-enhanced semantic graph built: {stats}")
        
        # Step 7: Embed nodes for similarity search
        asyncio.create_task(self._embed_semantic_nodes(creative_id, merged_graph))
        
        # Step 8: Also create legacy nodes from ExtractedAssets for compatibility
        asyncio.create_task(self._create_legacy_nodes_async(creative_id, extracted_assets))
        
        return {
            "pipeline": "semantic_graph_yolo",
            "creative_id": creative_id,
            "nodes": stats["nodes"],
            "edges": stats["edges"],
            "nodes_with_frames": attached_count,
            "scene_type": stats["scene_type"],
            "visual_style": merged_graph.visual_style,
            "mood": merged_graph.mood,
            "yolo_enhanced": True,
            "yolo_detections": stats["yolo_detections"],
            "yolo_tracked_objects": stats["yolo_tracked_objects"],
            "yolo_classes": stats["yolo_classes"],
            "deduplicated": stats.get("deduplicated", 0),
            "linked_to_existing": stats.get("linked_to_existing", 0),
            "summary": merged_graph.to_summary(),
        }
    
    def _convert_assets_to_unified_nodes(
        self,
        assets: ExtractedAssets,
        yolo_result: Any,
    ) -> List[UnifiedNode]:
        """
        Convert YOLO-enriched ExtractedAssets into UnifiedNode objects
        for the semantic graph.
        """
        from src.models.semantic_graph import (
            SpeakerAttributes, ObjectAttributes, HookAttributes,
            CTAAttributes, EmotionAttributes, LocationAttributes,
        )
        
        nodes = []
        node_idx = 0
        
        # Convert speakers → SPEAKER nodes
        for speaker in assets.speakers:
            node = UnifiedNode(
                id=f"yolo_speaker_{node_idx}",
                type="SPEAKER",
                label=speaker.description[:80] if speaker.description else "Speaker",
                description=speaker.description,
                timestamp_start=speaker.timestamp_start,
                timestamp_end=speaker.timestamp_end,
                confidence=speaker.confidence,
                speaker_attrs=SpeakerAttributes(
                    gender=speaker.gender,
                    age_range=speaker.age_range,
                    role=speaker.role,
                    clothing_style=speaker.clothing_style,
                    clothing_color=speaker.clothing_color,
                    expression=speaker.expression_detail,
                ),
            )
            nodes.append(node)
            node_idx += 1
        
        # Convert objects → OBJECT nodes
        for obj in assets.objects:
            node = UnifiedNode(
                id=f"yolo_object_{node_idx}",
                type="OBJECT",
                label=obj.description[:80] if obj.description else obj.object_type,
                description=obj.description,
                timestamp_start=obj.timestamp_start,
                timestamp_end=obj.timestamp_end,
                confidence=obj.confidence,
                object_attrs=ObjectAttributes(
                    category=obj.object_type,
                    brand=obj.brand,
                    color=obj.color,
                    material=obj.material,
                    size=obj.size,
                ),
            )
            nodes.append(node)
            node_idx += 1
        
        # Convert hooks → HOOK nodes
        for hook in assets.hooks:
            node = UnifiedNode(
                id=f"yolo_hook_{node_idx}",
                type="HOOK",
                label=hook.text_content or hook.description[:80],
                description=hook.description,
                timestamp_start=hook.timestamp_start,
                timestamp_end=hook.timestamp_end,
                confidence=hook.confidence,
                hook_attrs=HookAttributes(
                    hook_type=hook.hook_type,
                    content=hook.text_content,
                ),
            )
            nodes.append(node)
            node_idx += 1
        
        # Convert CTAs → CTA nodes
        for cta in assets.ctas:
            node = UnifiedNode(
                id=f"yolo_cta_{node_idx}",
                type="CTA",
                label=cta.text_content or cta.description[:80],
                description=cta.description,
                timestamp_start=cta.timestamp_start,
                timestamp_end=cta.timestamp_end,
                confidence=cta.confidence,
                cta_attrs=CTAAttributes(
                    cta_type=cta.cta_type,
                    content=cta.text_content,
                    urgency=cta.urgency_level,
                ),
            )
            nodes.append(node)
            node_idx += 1
        
        return nodes
    
    async def _create_legacy_nodes_async(
        self,
        creative_id: str,
        assets: ExtractedAssets,
    ) -> None:
        """Create legacy nodes from ExtractedAssets (async wrapper)."""
        try:
            await self._create_legacy_nodes(creative_id, assets)
        except Exception as e:
            logger.warning(f"Failed to create legacy nodes: {e}")
    
    async def _embed_semantic_nodes(
        self,
        creative_id: str,
        graph: SemanticGraph,
    ) -> None:
        """Embed semantic nodes for similarity search."""
        try:
            from src.services.embedder import get_embedding_service
            from src.db.qdrant import get_qdrant_client
            
            embedder = get_embedding_service()
            qdrant = get_qdrant_client()
            
            for node in graph.nodes:
                # Create text representation for embedding
                text_parts = [f"[{node.type}] {node.label}"]
                if node.description:
                    text_parts.append(node.description)
                
                # Add key attributes
                attrs = node.get_attributes()
                if attrs:
                    for key, val in attrs.model_dump(exclude_none=True).items():
                        if isinstance(val, str):
                            text_parts.append(f"{key}: {val}")
                
                text = ". ".join(text_parts)
                
                # Generate embedding
                embedding = await embedder.generate_embedding(text)
                
                # Store in Qdrant with asset_type for filtering
                # Use UUID5 to generate deterministic UUID from creative_id + node.id
                import uuid
                point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{creative_id}_{node.id}"))
                
                await qdrant.upsert_vector(
                    point_id=point_uuid,
                    vector=embedding,
                    payload={
                        "creative_id": creative_id,
                        "node_id": node.id,
                        "node_type": node.type,
                        "asset_type": node.type,  # For filtering in search
                        "label": node.label,
                        "description": node.description or "",
                    },
                )
            
            logger.info(f"Embedded {len(graph.nodes)} semantic nodes for creative {creative_id}")
            
        except Exception as e:
            logger.warning(f"Failed to embed semantic nodes: {e}")
    
    async def _deduplicate_nodes_cmel(
        self,
        creative_id: str,
        semantic_graph: SemanticGraph,
        similarity_threshold: float = 0.92,
    ) -> Dict[str, Any]:
        """
        CMEL-style deduplication: find existing similar nodes and link to them.
        
        For each node in the new graph:
        1. Generate embedding
        2. Search for similar existing nodes in Qdrant
        3. If similarity > threshold, link to existing node instead of creating new
        
        Returns:
            Dict with:
            - linked_to_existing: {new_node_id: existing_node_id}
            - deduplicated_count: number of nodes linked to existing
        """
        result = {
            "linked_to_existing": {},
            "deduplicated_count": 0,
        }
        
        try:
            from src.services.embedder import get_embedding_service
            from src.db.qdrant import get_qdrant_client
            
            embedder = get_embedding_service()
            qdrant = get_qdrant_client()
            
            for node in semantic_graph.nodes:
                # Build text representation for embedding
                text_parts = [f"[{node.type}] {node.label}"]
                if node.description:
                    text_parts.append(node.description)
                
                # Add key attributes
                attrs = node.get_attributes()
                if attrs:
                    attr_dict = attrs.model_dump(exclude_none=True)
                    for key, val in attr_dict.items():
                        if isinstance(val, str) and val:
                            text_parts.append(f"{key}: {val}")
                
                text = ". ".join(text_parts)
                
                # Generate embedding
                embedding = await embedder.generate_embedding(text)
                
                # Search for similar existing nodes (excluding current creative)
                similar = await qdrant.search(
                    query_vector=embedding,
                    limit=3,
                    asset_type=node.type,  # Only match same type
                    score_threshold=similarity_threshold,
                )
                
                # Filter out nodes from the same creative
                for hit in similar:
                    existing_creative_id = hit.get("payload", {}).get("creative_id", "")
                    existing_node_id = hit.get("payload", {}).get("node_id", "")
                    
                    # Skip if from same creative
                    if existing_creative_id == creative_id:
                        continue
                    
                    # Found similar existing node - link to it
                    if hit["score"] >= similarity_threshold:
                        result["linked_to_existing"][node.id] = {
                            "existing_node_id": existing_node_id,
                            "existing_creative_id": existing_creative_id,
                            "similarity": hit["score"],
                            "label": hit.get("payload", {}).get("label", ""),
                        }
                        result["deduplicated_count"] += 1
                        logger.info(
                            f"CMEL: Linked {node.id} to existing {existing_node_id} "
                            f"(similarity: {hit['score']:.3f})"
                        )
                        break  # Only link to best match
            
            if result["deduplicated_count"] > 0:
                logger.info(
                    f"CMEL deduplication: {result['deduplicated_count']} nodes linked to existing"
                )
            
        except Exception as e:
            logger.warning(f"CMEL deduplication failed (continuing without dedup): {e}")
        
        return result
    
    async def _create_existing_node_links(
        self,
        creative_id: str,
        linked_nodes: Dict[str, Dict[str, Any]],
    ) -> int:
        """
        Create SIMILAR_TO relationships between creative and existing nodes.
        
        Instead of duplicating nodes, we create links to existing similar nodes
        in other creatives.
        """
        if not linked_nodes:
            return 0
        
        links_created = 0
        
        try:
            for new_node_id, link_info in linked_nodes.items():
                existing_node_id = link_info["existing_node_id"]
                existing_creative_id = link_info["existing_creative_id"]
                similarity = link_info.get("similarity", 0.0)
                
                # Create SHARES_PATTERN relationship from creative to existing node
                query = """
                MATCH (c:Creative {id: $creative_id})
                MATCH (n:UnifiedNode {id: $existing_node_id})
                MERGE (c)-[r:SHARES_PATTERN]->(n)
                SET r.similarity = $similarity,
                    r.original_node_id = $new_node_id,
                    r.source_creative_id = $existing_creative_id,
                    r.created_at = datetime()
                RETURN r
                """
                
                result = self._neo4j.run_write_query(query, {
                    "creative_id": creative_id,
                    "existing_node_id": existing_node_id,
                    "new_node_id": new_node_id,
                    "existing_creative_id": existing_creative_id,
                    "similarity": similarity,
                })
                
                if result:
                    links_created += 1
            
            logger.info(f"Created {links_created} SHARES_PATTERN links for creative {creative_id}")
            
        except Exception as e:
            logger.warning(f"Failed to create existing node links: {e}")
        
        return links_created
    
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
        """Create legacy nodes from ExtractedAssets for structured queries."""
        from uuid import uuid4
        
        stats = {
            "hooks": 0,
            "speakers": 0,
            "objects": 0,
            "emotions": 0,
            "ctas": 0,
            "scenarios": 0,
            "contexts": 0,
        }
        
        # Create Hook nodes
        for hook in extracted.hooks:
            hook_id = str(uuid4())
            self._neo4j.create_hook_node(
                hook_id=hook_id,
                creative_id=creative_id,
                description=hook.description,
                hook_type=hook.hook_type,
                text_content=hook.text_content,
                confidence=hook.confidence,
                timestamp_start=hook.timestamp_start,
            )
            stats["hooks"] += 1
        
        # Create Speaker nodes with all visual attributes
        for speaker in extracted.speakers:
            speaker_id = str(uuid4())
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
        
        # Create Object nodes with visual attributes
        for obj in extracted.objects:
            object_id = str(uuid4())
            self._neo4j.create_object_node(
                object_id=object_id,
                creative_id=creative_id,
                description=obj.description,
                object_type=obj.object_type,
                brand=obj.brand,
                confidence=obj.confidence,
                color=getattr(obj, 'color', None),
                secondary_color=getattr(obj, 'secondary_color', None),
                material=getattr(obj, 'material', None),
                size=getattr(obj, 'size', None),
                prominence=getattr(obj, 'prominence', None),
            )
            stats["objects"] += 1
        
        # Create Emotion nodes
        for emotion in extracted.emotions:
            emotion_id = str(uuid4())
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
        
        # Create Context nodes with attributes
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
                color_scheme=getattr(context, 'color_scheme', None),
                indoor_outdoor=getattr(context, 'indoor_outdoor', None),
                time_of_day=getattr(context, 'time_of_day', None),
                room_type=getattr(context, 'room_type', None),
                decor_style=getattr(context, 'decor_style', None),
            )
            stats["contexts"] += 1
        
        # Create Scenario nodes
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
        
        logger.info(f"Created legacy nodes for {creative_id}: {stats}")
        return stats
    
    # ========================================================================
    # QUERY INTERFACE (FULL MMGRAPHRAG PIPELINE)
    # ========================================================================
    
    def _is_structured_query(self, question: str) -> bool:
        """
        Detect if the question is about specific visual attributes.
        
        These questions are better answered with direct graph queries
        rather than semantic search.
        """
        attribute_keywords = [
            # Clothing
            'wearing', 'dressed', 'shirt', 'dress', 'suit', 'clothes', 'clothing',
            'red', 'blue', 'green', 'black', 'white', 'yellow', 'pink', 'color',
            # Physical
            'blonde', 'brunette', 'hair', 'tall', 'short',
            # Demographics
            'women', 'men', 'female', 'male', 'young', 'old',
            # Aggregation
            'how many', 'count', 'most common', 'frequently', 'distribution',
            'which type', 'what type', 'какой тип', 'сколько',
            # Russian
            'красн', 'син', 'зелен', 'чёрн', 'бел', 'одет', 'рубашк', 'платье',
            'волос', 'женщин', 'мужчин', 'спикер',
        ]
        
        question_lower = question.lower()
        return any(kw in question_lower for kw in attribute_keywords)
    
    async def query_structured(
        self,
        question: str,
        return_cypher: bool = True,
    ) -> QueryResult:
        """
        Execute a structured query using Text-to-Cypher.
        
        Best for questions about specific attributes like:
        - "Show creatives with speakers in red shirts"
        - "How many creatives feature women?"
        - "What clothing colors are most common?"
        """
        start_time = time.time()
        
        try:
            t2c = get_text_to_cypher_service()
            result = await t2c.query(question, execute=True, return_cypher=return_cypher)
            
            metrics = self._create_metrics(
                query=question,
                start_time=start_time,
                nodes_visited=len(result.get("results", [])),
                graph_traversal_steps=1,
                modalities_used=["graph"],
                confidence_score=0.8 if result.get("error") is None else 0.0,
                reasoning_path=[
                    "Query type: Structured (Text-to-Cypher)",
                    f"Generated Cypher: {result.get('cypher', 'N/A')[:200]}...",
                    f"Results count: {len(result.get('results', []))}",
                ],
            )
            
            return QueryResult(
                pipeline_type=self.pipeline_type.value,
                success=result.get("error") is None,
                answer=result.get("answer", "No answer generated"),
                reasoning_path=[
                    f"Query type: Structured (Text-to-Cypher)",
                    f"Generated Cypher: {result.get('cypher', 'N/A')[:200]}...",
                    f"Results count: {len(result.get('results', []))}",
                ],
                metrics=metrics.to_dict(),
                raw_results=result if return_cypher else None,
            )
        except Exception as e:
            logger.error(f"Structured query failed: {e}")
            metrics = self._create_metrics(
                query=question,
                start_time=start_time,
                nodes_visited=0,
                graph_traversal_steps=0,
                modalities_used=["graph"],
                confidence_score=0.0,
            )
            return QueryResult(
                pipeline_type=self.pipeline_type.value,
                success=False,
                answer=f"Query failed: {str(e)}",
                metrics=metrics.to_dict(),
            )
    
    async def query(
        self,
        question: str,
        return_reasoning: bool = False,
        return_raw_results: bool = False,
        creative_id: Optional[str] = None,
        use_full_pipeline: bool = True,
        use_structured: Optional[bool] = None,
        **kwargs,
    ) -> QueryResult:
        """
        Execute multimodal query over knowledge graph using full MMGraphRAG pipeline.
        
        The query method now auto-detects whether to use structured (Text-to-Cypher)
        or semantic (full pipeline) approach based on the question type.
        
        Structured queries are used for:
        - Questions about specific visual attributes (colors, clothing, etc.)
        - Aggregation questions (counts, distributions)
        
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
        # Auto-detect structured query if not specified
        if use_structured is None:
            if (settings.mm_indexing_mode or "").lower().startswith("paper"):
                use_structured = False
            else:
                use_structured = self._is_structured_query(question)
        
        # Use structured query path for attribute-based questions
        if use_structured:
            logger.info(f"Using structured query (Text-to-Cypher) for: {question[:50]}...")
            return await self.query_structured(question, return_cypher=return_raw_results)
        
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
            ranked_paths=ranked_paths if ranked_paths else None,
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
            {"context_length": len(str(aggregated_context.to_dict()))},
        )

        hybrid_generation_artifacts = None
        if (settings.mm_generation_mode or "").lower().startswith("paper_hybrid"):
            hybrid_generator = self._get_mm_hybrid_generator()
            local_results = search_result.local_results
            multimodal_context = {
                "global_context": search_result.global_context.__dict__ if search_result.global_context else None,
                "local_nodes_sample": (local_results.nodes[:15] if local_results else []),
                "path_insights": path_insights[:10],
                "feature_blocks": (local_results.feature_blocks[:20] if local_results else []),
                "global_entities": (local_results.global_entities[:10] if local_results else []),
                "evidence_refs": (local_results.evidence_refs[:30] if local_results else []),
            }
            grounded_answer, hybrid_artifacts = await hybrid_generator.generate_paper_hybrid(
                question=question,
                context=aggregated_context,
                multimodal_context=multimodal_context,
                media_inputs=self._build_media_inputs_from_blocks(
                    local_results.feature_blocks if local_results else []
                ),
                evidence_summary=self._build_evidence_summary_from_local(local_results),
            )
            hybrid_generation_artifacts = hybrid_artifacts.to_dict()
            reasoning_path.append("Paper hybrid generation step 1: text-first draft")
            reasoning_path.append("Paper hybrid generation step 2: multimodal drafts")
            reasoning_path.append("Paper hybrid generation step 3: multimodal fusion")
            reasoning_path.append("Paper hybrid generation step 4: text+multimodal integration")
            reasoning_path.append("Paper hybrid generation step 5: grounded final answer")
        else:
            generator = self._get_answer_generator()
            grounded_answer = await generator.generate(
                question=question,
                context=aggregated_context,
            )
        
        tracer.complete_step(step, {
            "confidence": grounded_answer.confidence,
            "grounding_score": grounded_answer.grounding_score,
            "citations": len(grounded_answer.citations),
            "is_complete": grounded_answer.is_complete,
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
        local_results = search_result.local_results
        block_link_rate_q = 0.0
        cmel_alignment_rate_q = 0.0
        multimodal_evidence_usage_q = 0.0
        paper_fallback_rate_q = 1.0
        if local_results:
            feature_blocks_count = len(local_results.feature_blocks)
            evidence_refs_count = len(local_results.evidence_refs)
            linked_blocks = {
                e.get("block_id")
                for e in local_results.evidence_refs
                if e.get("block_id") and e.get("target_id")
            }
            aligned_edges = [
                e for e in local_results.evidence_refs
                if (e.get("relationship") or "") in {"EVIDENCE_FOR", "ALIGNED_TO"}
            ]
            block_link_rate_q = (
                len(linked_blocks) / max(1, feature_blocks_count)
                if feature_blocks_count else 0.0
            )
            cmel_alignment_rate_q = (
                len(aligned_edges) / max(1, len(local_results.nodes))
                if local_results.nodes else 0.0
            )
            multimodal_evidence_usage_q = (
                evidence_refs_count / max(1, feature_blocks_count)
                if feature_blocks_count else 0.0
            )
            paper_fallback_rate_q = 0.0 if evidence_refs_count > 0 else 1.0

        metrics = self._create_metrics(
            query=question,
            start_time=start_time,
            nodes_visited=search_result.nodes_visited,
            modalities_used=["text", "visual", "community"],
            confidence_score=grounded_answer.confidence,
            answer_grounding_score=grounded_answer.grounding_score,
            block_link_rate=block_link_rate_q,
            cmel_alignment_rate=cmel_alignment_rate_q,
            multimodal_evidence_usage=multimodal_evidence_usage_q,
            paper_fallback_rate=paper_fallback_rate_q,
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
                "hybrid_generation_artifacts": hybrid_generation_artifacts if return_raw_results else None,
            } if return_raw_results else None,
            reasoning_path=reasoning_path if return_reasoning else None,
            visual_context=None,  # Can add scene context if needed
            metrics=metrics.to_dict(),
        )

    def _build_media_inputs_from_blocks(
        self,
        feature_blocks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        media_inputs: List[Dict[str, Any]] = []
        for block in feature_blocks[:6]:
            props = block.get("properties", {})
            image_base64 = props.get("image_base64")
            if not image_base64:
                continue
            try:
                media_inputs.append({
                    "mime_type": "image/jpeg",
                    "data": base64.b64decode(image_base64),
                    "source": props.get("source_ref") or block.get("id"),
                })
            except Exception:
                continue
        return media_inputs

    def _build_evidence_summary_from_local(
        self,
        local_results: Optional[Any],
    ) -> str:
        if not local_results:
            return ""
        return (
            f"nodes={len(local_results.nodes)}, "
            f"feature_blocks={len(local_results.feature_blocks)}, "
            f"global_entities={len(local_results.global_entities)}, "
            f"evidence_refs={len(local_results.evidence_refs)}"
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
        
        # Step 3: Generate answer using visual context
        answer, reasoning_path = await self._generate_visual_answer(
            question=question,
            graph_context=graph_context,
            scene_context=scene_context,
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
            modalities_used=["visual"] if scene_context else [],
            confidence_score=0.85,
            reasoning_path=reasoning_path if return_reasoning else None,
            graph_traversal_steps=len(scene_context) if scene_context else 0,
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
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=15),
    )
    async def _generate_visual_answer(
        self,
        question: str,
        graph_context: Dict,
        scene_context: Optional[List[Dict]],
    ) -> Tuple[str, List[str]]:
        """Generate answer using visual context only."""
        prompt = VISUAL_QUERY_PROMPT.format(
            graph_context=json.dumps(graph_context.get("results", [])[:20], indent=2, default=str),
            scene_summary=json.dumps(scene_context[:10] if scene_context else [], indent=2, default=str),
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
            "Generated answer using visual scene context",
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
