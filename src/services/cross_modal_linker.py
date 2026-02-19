"""
Cross-Modal Entity Linking (CMEL) using Spectral Clustering.

Enhanced implementation based on MMGraphRAG paper:
- Weighted adjacency matrix with LLM-assessed relation weights
- Laplacian eigen-decomposition with DBSCAN clustering
- Two-stage linking: candidate generation + LLM alignment
- Entity enhancement for non-aligned visual entities
- Global entity construction and fusion
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.services.embedder import get_embedding_service, EmbeddingService
from src.models.semantic_graph import (
    GlobalEntity,
    CMELResult,
    GraphEdge,
    RelationType,
)

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class SceneNode:
    """Visual scene node representation."""
    id: str
    node_type: str
    label: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None


@dataclass
class TextNode:
    """Text knowledge node representation."""
    id: str
    node_type: str
    content: str
    attributes: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None


@dataclass
class Cluster:
    """A cluster of related visual and text nodes."""
    cluster_id: int
    scene_nodes: List[SceneNode]
    text_nodes: List[TextNode]
    centroid: Optional[np.ndarray] = None
    cohesion: float = 0.0


@dataclass
class CrossModalLink:
    """A link between a visual and text node."""
    visual_node_id: str
    text_node_id: str
    link_type: str
    semantic_alignment: float
    confidence: float
    description: str
    marketing_impact: str
    cluster_id: Optional[int] = None


# ============================================================================
# Prompts
# ============================================================================

RELATION_WEIGHT_PROMPT = """Rate the importance of these relationship types for cross-modal entity linking between visual and text elements in advertising creatives.

Score each relationship type from 0.0 to 1.0, where:
- 1.0 = Very strong semantic connection (entities are tightly related)
- 0.5 = Moderate connection (entities may be related)
- 0.0 = Weak connection (entities rarely related)

Relationship types to rate:
{relation_types}

Return ONLY valid JSON in this format:
{{"HOLDS": 0.9, "LOCATED_IN": 0.7, "USES": 0.85, ...}}
"""

RELATION_DESCRIPTION_WEIGHT_PROMPT = """Rate the semantic importance of this specific relationship description for cross-modal entity linking.

Relationship type: {relation_type}
Relationship description: {relation_description}

Return ONLY valid JSON:
{{"weight": 0.0}}

Rules:
- 1.0 means highly informative and specific evidence for linking.
- 0.5 means moderately informative evidence.
- 0.0 means weak/noisy evidence for linking.
"""

ENTITY_ALIGNMENT_PROMPT = """You are an expert system for cross-modal entity linking in advertising creatives.

## Visual Entity:
- Name: {img_entity_name}
- Type: {img_entity_type}
- Description: {img_entity_description}
- Visual Features: {img_entity_features}

## Context:
{chunk_text}

## Candidate Text Entities:
{candidate_entities_json}

## Task:
Determine which candidate text entity best matches the visual entity based on:
1. Semantic matching: Do the names/descriptions refer to the same concept?
2. Contextual relevance: Does the context support this alignment?
3. Type compatibility: Are the entity types compatible?

## Output:
If a match is found, return ONLY the entity_name of the best matching candidate.
If no candidate meets the matching criteria (low similarity or poor contextual fit), return ONLY "no match".

Do not include explanations or additional text.
"""

ENTITY_ENHANCEMENT_PROMPT = """Enhance the description of this visual entity using context and related text entities.

## Image Entity:
- Name: {entity_name}
- Type: {entity_type}
- Current Description: {description}

## Context Text:
{chunk_text}

## Related Text Entities (for context, not to merge):
{related_entities}

## Task:
Enrich and expand the entity description by integrating relevant details from the context.
Keep entity_type unchanged, but modify entity_name and description to be more informative.

Return ONLY valid JSON:
{{
  "entity_name": "Enhanced name (may include context)",
  "entity_type": "{entity_type}",
  "description": "Expanded description with context details",
  "original_name": "{entity_name}"
}}
"""

LLM_VALIDATION_PROMPT = """Validate and refine this cross-modal link between visual and text elements in an advertising creative.

## Visual Element:
- Type: {visual_type}
- Label: {visual_label}
- Attributes: {visual_attrs}

## Text Element:
- Type: {text_type}
- Content: {text_content}
- Attributes: {text_attrs}

## Initial Assessment:
- Similarity Score: {similarity:.2f}
- Cluster ID: {cluster_id}

## Task:
Analyze if this visual-text pairing is meaningful for advertising analysis. Return a JSON object:
{{
  "is_valid": true/false,
  "link_type": "illustrates|demonstrates|reinforces|contradicts|contextualizes|brands",
  "confidence": 0.0-1.0,
  "description": "brief description of how visual relates to text",
  "marketing_impact": "high|medium|low"
}}

Only return valid JSON."""

GLOBAL_ENTITY_EXTRACTION_PROMPT = """Analyze this scene and create a global entity description.

## Local Entities Found:
{local_entities}

## Scene Metadata:
{scene_metadata}

## Task:
Create a global entity that describes the entire scene holistically:
1. Overall scene description (what's happening)
2. Main subject/focus
3. Scene type (indoor/outdoor/studio/mixed)
4. Dominant visual elements
5. Overall mood/atmosphere
6. Visual style

Return ONLY valid JSON:
{{
  "scene_description": "Comprehensive scene description",
  "main_subject": "Primary focus of the scene",
  "scene_type": "indoor|outdoor|studio|mixed",
  "dominant_elements": ["element1", "element2"],
  "mood": "Overall mood",
  "visual_style": "minimalist|vibrant|professional|casual",
  "color_palette": ["color1", "color2"]
}}
"""


# ============================================================================
# CrossModalLinker Class
# ============================================================================

class CrossModalLinker:
    """
    Enhanced Cross-Modal Entity Linking using spectral clustering.

    Key features (based on MMGraphRAG paper):
    - Weighted adjacency matrix with LLM-assessed relation importance
    - Laplacian eigen-decomposition for spectral embedding
    - DBSCAN clustering in eigenvector space
    - Two-stage process: candidate generation + LLM alignment
    - Entity enhancement for unaligned visual entities
    - Global entity construction
    """

    # Cached relation weights (computed once per session)
    _relation_weights_cache: Optional[Dict[str, float]] = None
    _relation_description_weights_cache: Dict[str, float] = {}

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        embedding_service: Optional[EmbeddingService] = None,
        confidence_threshold: float = 0.6,
        use_llm_validation: bool = True,
        use_enhanced_cmel: bool = True,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._embedder = embedding_service or get_embedding_service()
        self._model = genai.GenerativeModel(settings.normalizer_model)
        self._confidence_threshold = confidence_threshold
        self._use_llm_validation = use_llm_validation
        self._use_enhanced_cmel = use_enhanced_cmel

    # ========================================================================
    # Embedding Methods
    # ========================================================================

    async def embed_scene_nodes(
        self,
        nodes: List[Dict[str, Any]],
    ) -> List[SceneNode]:
        """
        Generate embeddings for visual scene nodes.

        Args:
            nodes: List of scene node dictionaries from extraction

        Returns:
            List of SceneNode objects with embeddings
        """
        logger.info(f"Embedding {len(nodes)} scene nodes")

        scene_nodes = []
        texts_to_embed = []

        for node in nodes:
            # Build text representation for embedding
            attrs = node.get("attributes", {})
            text_repr = f"{node.get('type', 'object')} - {node.get('label', '')}"
            if attrs.get("visual_features"):
                text_repr += f" ({attrs['visual_features']})"

            texts_to_embed.append(text_repr)

            scene_nodes.append(SceneNode(
                id=node.get("id", ""),
                node_type=node.get("type", "unknown"),
                label=node.get("label", ""),
                attributes=attrs,
            ))

        # Generate embeddings in batch
        if texts_to_embed:
            embeddings = await self._embedder.generate_embeddings_batch(texts_to_embed)
            for i, emb in enumerate(embeddings):
                scene_nodes[i].embedding = np.array(emb)

        return scene_nodes

    async def embed_text_nodes(
        self,
        nodes: List[Dict[str, Any]],
    ) -> List[TextNode]:
        """
        Generate embeddings for text knowledge nodes.

        Args:
            nodes: List of text node dictionaries from extraction

        Returns:
            List of TextNode objects with embeddings
        """
        logger.info(f"Embedding {len(nodes)} text nodes")

        text_nodes = []
        texts_to_embed = []

        for node in nodes:
            # Build text representation for embedding
            content = node.get("content", "")
            node_type = node.get("type", "text")
            text_repr = f"{node_type}: {content}"

            texts_to_embed.append(text_repr)

            text_nodes.append(TextNode(
                id=node.get("id", ""),
                node_type=node_type,
                content=content,
                attributes={
                    k: v for k, v in node.items()
                    if k not in ["id", "type", "content"]
                },
            ))

        # Generate embeddings in batch
        if texts_to_embed:
            embeddings = await self._embedder.generate_embeddings_batch(texts_to_embed)
            for i, emb in enumerate(embeddings):
                text_nodes[i].embedding = np.array(emb)

        return text_nodes

    # ========================================================================
    # Weighted Adjacency Matrix (Enhanced)
    # ========================================================================

    async def _get_relation_weights(
        self,
        relation_types: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Get LLM-assessed importance weights for relation types.
        
        Cached for reuse across multiple calls.
        """
        if CrossModalLinker._relation_weights_cache is not None:
            return CrossModalLinker._relation_weights_cache

        # Default relation types from our schema
        if relation_types is None:
            relation_types = [
                "LOCATED_IN", "NEXT_TO", "IN_FRONT_OF", "ABOVE", "BELOW",
                "HOLDS", "USES", "POINTS_TO", "LOOKS_AT", "WEARS",
                "SPEAKS_ABOUT", "DEMONSTRATES", "PROMOTES", "EVOKES", "LEADS_TO",
                "APPEARS_BEFORE", "APPEARS_AFTER", "APPEARS_WITH",
                "BELONGS_TO_BRAND", "SHOWS_LOGO",
            ]

        prompt = RELATION_WEIGHT_PROMPT.format(
            relation_types="\n".join(f"- {rt}" for rt in relation_types)
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            weights = json.loads(response.text.strip())
            CrossModalLinker._relation_weights_cache = weights
            logger.info(f"Loaded relation weights from LLM: {len(weights)} types")
            return weights

        except Exception as e:
            logger.warning(f"Failed to get relation weights from LLM: {e}")
            # Return default weights
            default_weights = {rt: 0.7 for rt in relation_types}
            # Boost known important relations
            default_weights.update({
                "HOLDS": 0.95, "USES": 0.9, "DEMONSTRATES": 0.9,
                "PROMOTES": 0.85, "BELONGS_TO_BRAND": 0.85,
                "SPEAKS_ABOUT": 0.8, "EVOKES": 0.8,
            })
            CrossModalLinker._relation_weights_cache = default_weights
            return default_weights

    async def build_weighted_adjacency(
        self,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
        existing_relations: Optional[List[GraphEdge]] = None,
    ) -> np.ndarray:
        """
        Build weighted adjacency matrix per paper formula:
        A_pq = sim(v_p, v_q) * weight(r_pq)

        Args:
            scene_nodes: List of SceneNode with embeddings
            text_nodes: List of TextNode with embeddings
            existing_relations: Optional list of existing graph edges

        Returns:
            Weighted adjacency matrix
        """
        n_scene = len(scene_nodes)
        n_text = len(text_nodes)
        n_total = n_scene + n_text

        if n_total == 0:
            return np.array([])

        # Collect all embeddings
        scene_embeddings = np.array([
            n.embedding if n.embedding is not None else np.zeros(settings.embedding_dimension)
            for n in scene_nodes
        ])
        text_embeddings = np.array([
            n.embedding if n.embedding is not None else np.zeros(settings.embedding_dimension)
            for n in text_nodes
        ])

        # Build combined embedding matrix
        if n_scene > 0 and n_text > 0:
            all_embeddings = np.vstack([scene_embeddings, text_embeddings])
        elif n_scene > 0:
            all_embeddings = scene_embeddings
        else:
            all_embeddings = text_embeddings

        # Step 1: Compute cosine similarity (base adjacency)
        adjacency = cosine_similarity(all_embeddings)

        # Ensure non-negative and symmetric
        adjacency = np.clip(adjacency, 0, 1)
        adjacency = (adjacency + adjacency.T) / 2
        np.fill_diagonal(adjacency, 1.0)

        # Step 2: Apply relation weights if edges provided
        if existing_relations:
            relation_weights = await self._get_relation_weights()
            
            # Build ID to index mapping
            id_to_idx = {}
            for i, node in enumerate(scene_nodes):
                id_to_idx[node.id] = i
            for i, node in enumerate(text_nodes):
                id_to_idx[node.id] = n_scene + i

            # Apply weights: A_pq = sim(v_p, v_q) * type_weight(r) * edge_weight
            for edge in existing_relations:
                src_idx = id_to_idx.get(edge.source)
                tgt_idx = id_to_idx.get(edge.target)
                
                if src_idx is not None and tgt_idx is not None:
                    type_weight = relation_weights.get(edge.relation, 1.0)
                    edge_weight = getattr(edge, "weight", 1.0) or 1.0
                    description_weight = await self._get_relation_description_weight(
                        edge.relation,
                        getattr(edge, "description", None),
                    )
                    combined = type_weight * edge_weight * description_weight
                    adjacency[src_idx, tgt_idx] *= combined
                    adjacency[tgt_idx, src_idx] *= combined  # Symmetric

        logger.info(f"Built weighted adjacency matrix of shape {adjacency.shape}")
        return adjacency

    async def _get_relation_description_weight(
        self,
        relation_type: str,
        relation_description: Optional[str],
    ) -> float:
        """Estimate per-edge relation importance from textual description."""
        description = (relation_description or "").strip()
        if not description:
            return 1.0

        cache_key = f"{relation_type}::{description.lower()}"
        cached = CrossModalLinker._relation_description_weights_cache.get(cache_key)
        if cached is not None:
            return cached

        fallback_weight = self._fallback_description_weight(description)
        if not settings.google_api_key:
            CrossModalLinker._relation_description_weights_cache[cache_key] = fallback_weight
            return fallback_weight

        try:
            prompt = RELATION_DESCRIPTION_WEIGHT_PROMPT.format(
                relation_type=relation_type,
                relation_description=description,
            )
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            raw = json.loads((response.text or "{}").strip())
            weight = raw.get("weight")
            if isinstance(weight, (int, float)):
                score = max(0.0, min(1.0, float(weight)))
            else:
                score = fallback_weight
        except Exception as exc:
            logger.debug("Relation description weighting fallback: %s", exc)
            score = fallback_weight

        CrossModalLinker._relation_description_weights_cache[cache_key] = score
        return score

    def _fallback_description_weight(self, description: str) -> float:
        """Heuristic score when per-edge LLM weighting is unavailable."""
        lowered = description.lower()
        uncertainty_markers = ("maybe", "possibly", "unclear", "appears", "seems")
        if any(marker in lowered for marker in uncertainty_markers):
            return 0.6

        token_count = len([t for t in lowered.split() if t])
        if token_count >= 16:
            return 0.85
        if token_count >= 8:
            return 0.75
        return 0.65

    # ========================================================================
    # Laplacian Spectral Clustering (Enhanced)
    # ========================================================================

    def spectral_cluster_laplacian(
        self,
        adjacency: np.ndarray,
        n_eigenvectors: Optional[int] = None,
        dbscan_eps: float = 0.3,
        dbscan_min_samples: int = 2,
    ) -> np.ndarray:
        """
        Spectral clustering using Laplacian eigen-decomposition + DBSCAN.
        
        Per MMGraphRAG paper:
        1. Construct normalized Laplacian
        2. Compute smallest m eigenvectors
        3. Row-normalize eigenvector matrix
        4. Apply DBSCAN in eigenvector space

        Args:
            adjacency: Weighted adjacency matrix
            n_eigenvectors: Number of eigenvectors (auto-determined if None)
            dbscan_eps: DBSCAN epsilon parameter
            dbscan_min_samples: DBSCAN min_samples parameter

        Returns:
            Cluster labels for each node
        """
        n = adjacency.shape[0]
        
        if n < 2:
            return np.zeros(n, dtype=int)

        # Auto-determine number of eigenvectors
        if n_eigenvectors is None:
            # Heuristic: sqrt(n) bounded by reasonable range
            n_eigenvectors = max(2, min(10, int(np.sqrt(n))))

        n_eigenvectors = min(n_eigenvectors, n - 1)

        try:
            # Step 1: Degree matrix
            degrees = adjacency.sum(axis=1)
            D = np.diag(degrees)

            # Step 2: Normalized Laplacian: L_sym = I - D^(-1/2) A D^(-1/2)
            # Handle zero degrees
            D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degrees, 1e-10)))
            L_sym = np.eye(n) - D_inv_sqrt @ adjacency @ D_inv_sqrt

            # Ensure symmetry
            L_sym = (L_sym + L_sym.T) / 2

            # Step 3: Eigen-decomposition (smallest m eigenvectors)
            eigenvalues, eigenvectors = np.linalg.eigh(L_sym)
            
            # Take smallest n_eigenvectors eigenvectors
            Q = eigenvectors[:, :n_eigenvectors]

            # Step 4: Row-normalize Q
            row_norms = np.linalg.norm(Q, axis=1, keepdims=True)
            row_norms = np.maximum(row_norms, 1e-10)  # Avoid division by zero
            Q_normalized = Q / row_norms

            # Step 5: DBSCAN clustering in eigenvector space
            clustering = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
            labels = clustering.fit_predict(Q_normalized)

            # Handle noise points (-1 labels) by assigning to nearest cluster
            noise_mask = labels == -1
            if noise_mask.any() and not noise_mask.all():
                valid_labels = labels[~noise_mask]
                valid_points = Q_normalized[~noise_mask]
                
                for i in np.where(noise_mask)[0]:
                    # Find nearest non-noise point
                    distances = np.linalg.norm(valid_points - Q_normalized[i], axis=1)
                    nearest_idx = np.argmin(distances)
                    labels[i] = valid_labels[nearest_idx]

            # If all points are noise, assign to single cluster
            if (labels == -1).all():
                labels = np.zeros(n, dtype=int)

            logger.info(f"Spectral clustering: {n} nodes -> {len(set(labels))} clusters")
            return labels

        except Exception as e:
            logger.warning(f"Laplacian spectral clustering failed: {e}, using fallback")
            return self._fallback_clustering(adjacency, n_eigenvectors)

    def _fallback_clustering(
        self,
        similarity_matrix: np.ndarray,
        n_clusters: int,
    ) -> np.ndarray:
        """Fallback clustering when spectral fails."""
        n_total = similarity_matrix.shape[0]
        labels = np.zeros(n_total, dtype=int)

        # Simple greedy clustering based on similarity threshold
        threshold = 0.5
        cluster_id = 0
        assigned = set()

        for i in range(n_total):
            if i in assigned:
                continue

            labels[i] = cluster_id
            assigned.add(i)

            for j in range(i + 1, n_total):
                if j not in assigned and similarity_matrix[i, j] > threshold:
                    labels[j] = cluster_id
                    assigned.add(j)

            cluster_id += 1
            if cluster_id >= n_clusters:
                cluster_id = 0

        return labels

    # ========================================================================
    # Cluster Formation
    # ========================================================================

    def form_clusters(
        self,
        labels: np.ndarray,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
        adjacency: np.ndarray,
    ) -> List[Cluster]:
        """
        Form Cluster objects from clustering labels.

        Args:
            labels: Cluster labels from spectral clustering
            scene_nodes: List of SceneNode
            text_nodes: List of TextNode
            adjacency: Adjacency matrix for cohesion calculation

        Returns:
            List of Cluster objects
        """
        n_scene = len(scene_nodes)
        clusters: Dict[int, Cluster] = {}

        for idx, label in enumerate(labels):
            label = int(label)
            if label not in clusters:
                clusters[label] = Cluster(
                    cluster_id=label,
                    scene_nodes=[],
                    text_nodes=[],
                )

            if idx < n_scene:
                clusters[label].scene_nodes.append(scene_nodes[idx])
            else:
                clusters[label].text_nodes.append(text_nodes[idx - n_scene])

        # Calculate cluster cohesion
        for cluster in clusters.values():
            cluster.cohesion = self._calculate_cohesion(
                cluster, adjacency, scene_nodes, text_nodes
            )

        return list(clusters.values())

    def _calculate_cohesion(
        self,
        cluster: Cluster,
        adjacency: np.ndarray,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
    ) -> float:
        """Calculate intra-cluster cohesion score."""
        n_scene = len(scene_nodes)
        
        # Get indices of cluster members
        indices = []
        
        scene_id_to_idx = {n.id: i for i, n in enumerate(scene_nodes)}
        text_id_to_idx = {n.id: i + n_scene for i, n in enumerate(text_nodes)}
        
        for node in cluster.scene_nodes:
            if node.id in scene_id_to_idx:
                indices.append(scene_id_to_idx[node.id])
        
        for node in cluster.text_nodes:
            if node.id in text_id_to_idx:
                indices.append(text_id_to_idx[node.id])

        if len(indices) < 2:
            return 0.5

        # Average pairwise similarity within cluster
        total_sim = 0.0
        count = 0
        
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                total_sim += adjacency[indices[i], indices[j]]
                count += 1

        return total_sim / count if count > 0 else 0.5

    # ========================================================================
    # Candidate Generation (Stage 1)
    # ========================================================================

    def generate_candidate_sets(
        self,
        clusters: List[Cluster],
    ) -> Dict[str, List[TextNode]]:
        """
        Generate candidate text entity sets for each visual entity.
        
        Stage 1 of two-stage CMEL process.

        Args:
            clusters: List of Cluster objects

        Returns:
            Mapping of visual entity ID to list of candidate TextNodes
        """
        candidates: Dict[str, List[TextNode]] = {}

        # Paper-style: generate candidates from text clusters first,
        # then assign each visual entity to the nearest text cluster.
        text_clusters = [c for c in clusters if c.text_nodes]
        if not text_clusters:
            return candidates

        for cluster in clusters:
            for scene_node in cluster.scene_nodes:
                if cluster.text_nodes:
                    candidates[scene_node.id] = cluster.text_nodes.copy()
                    continue

                nearest = self._nearest_text_cluster(scene_node, text_clusters)
                if nearest and nearest.text_nodes:
                    candidates[scene_node.id] = nearest.text_nodes.copy()

        logger.info(f"Generated candidate sets for {len(candidates)} visual entities")
        return candidates

    def _nearest_text_cluster(
        self,
        scene_node: SceneNode,
        text_clusters: List[Cluster],
    ) -> Optional[Cluster]:
        """Find nearest text cluster for a visual entity using embedding similarity."""
        if scene_node.embedding is None:
            return text_clusters[0] if text_clusters else None

        best_cluster = None
        best_score = -1.0

        for cluster in text_clusters:
            text_embeddings = [
                node.embedding for node in cluster.text_nodes
                if node.embedding is not None
            ]
            if not text_embeddings:
                continue
            centroid = np.mean(np.vstack(text_embeddings), axis=0)
            denom = (np.linalg.norm(scene_node.embedding) * np.linalg.norm(centroid))
            if denom <= 0:
                score = 0.0
            else:
                score = float(np.dot(scene_node.embedding, centroid) / denom)

            if score > best_score:
                best_score = score
                best_cluster = cluster

        return best_cluster

    # ========================================================================
    # LLM Entity Alignment (Stage 2)
    # ========================================================================

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def align_entity_with_llm(
        self,
        visual_entity: SceneNode,
        candidate_text_entities: List[TextNode],
        context_chunks: Optional[str] = None,
    ) -> Tuple[Optional[str], float]:
        """
        LLM-based alignment from candidate set.
        
        Stage 2 of two-stage CMEL process.

        Args:
            visual_entity: The visual entity to align
            candidate_text_entities: Candidate text entities
            context_chunks: Optional context text

        Returns:
            Tuple of (matched_text_entity_id or None, confidence)
        """
        if not candidate_text_entities:
            return None, 0.0

        # Build candidate entities JSON using human-readable names
        candidates_json = json.dumps([
            {
                "entity_name": t.content or t.id,
                "entity_type": t.node_type,
                "description": t.content,
                "entity_id": t.id,
            }
            for t in candidate_text_entities
        ], indent=2)

        visual_description = (
            visual_entity.attributes.get("description", "")
            or visual_entity.label
        )
        visual_features = visual_entity.attributes.get("visual_features", "")

        prompt = ENTITY_ALIGNMENT_PROMPT.format(
            img_entity_name=visual_entity.label,
            img_entity_type=visual_entity.node_type,
            img_entity_description=visual_description,
            img_entity_features=visual_features,
            chunk_text=context_chunks or "No additional context available.",
            candidate_entities_json=candidates_json,
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                ),
            )

            result = response.text.strip()
            
            if result.lower() == "no match":
                return None, 0.0

            result_lower = result.lower()

            # Exact match on content or id
            for text_entity in candidate_text_entities:
                if (text_entity.content and text_entity.content.lower() == result_lower) or \
                   text_entity.id == result:
                    return text_entity.id, 0.8

            # Substring match on content
            for text_entity in candidate_text_entities:
                content_lower = (text_entity.content or "").lower()
                if content_lower and (result_lower in content_lower or content_lower in result_lower):
                    return text_entity.id, 0.7

            return None, 0.0

        except Exception as e:
            logger.warning(f"LLM alignment failed: {e}")
            return None, 0.0

    # ========================================================================
    # Entity Enhancement
    # ========================================================================

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def enhance_entity(
        self,
        visual_entity: SceneNode,
        related_text_entities: List[TextNode],
        context_chunks: Optional[str] = None,
    ) -> str:
        """
        Enhance an unaligned visual entity description using context.

        Args:
            visual_entity: The visual entity to enhance
            related_text_entities: Semantically similar text entities
            context_chunks: Context text for enhancement

        Returns:
            Enhanced description string
        """
        related_json = json.dumps([
            {"name": t.id, "type": t.node_type, "content": t.content}
            for t in related_text_entities[:5]  # Limit to 5
        ], indent=2)

        prompt = ENTITY_ENHANCEMENT_PROMPT.format(
            entity_name=visual_entity.label,
            entity_type=visual_entity.node_type,
            description=visual_entity.attributes.get("description", visual_entity.label),
            chunk_text=context_chunks or "No additional context available.",
            related_entities=related_json,
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    response_mime_type="application/json",
                ),
            )

            result = json.loads(response.text.strip())
            return result.get("description", visual_entity.label)

        except Exception as e:
            logger.warning(f"Entity enhancement failed: {e}")
            return visual_entity.attributes.get("description", visual_entity.label)

    async def enhance_unaligned_entities(
        self,
        unaligned_visual: List[SceneNode],
        text_nodes: List[TextNode],
        adjacency: np.ndarray,
        scene_nodes: List[SceneNode],
        context_chunks: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Enhance all unaligned visual entities.

        Args:
            unaligned_visual: List of unaligned visual entities
            text_nodes: All text nodes for similarity lookup
            adjacency: Adjacency matrix
            scene_nodes: All scene nodes (for index lookup)
            context_chunks: Context text

        Returns:
            Mapping of entity_id to enhanced description
        """
        enhanced = {}
        n_scene = len(scene_nodes)

        # Build index mappings
        scene_id_to_idx = {n.id: i for i, n in enumerate(scene_nodes)}

        for visual_entity in unaligned_visual:
            scene_idx = scene_id_to_idx.get(visual_entity.id)
            if scene_idx is None:
                continue

            # Find semantically similar text entities
            text_similarities = []
            for i, text_node in enumerate(text_nodes):
                text_idx = n_scene + i
                sim = adjacency[scene_idx, text_idx] if text_idx < adjacency.shape[1] else 0.0
                text_similarities.append((text_node, sim))

            # Sort by similarity and take top related
            text_similarities.sort(key=lambda x: x[1], reverse=True)
            related = [t for t, s in text_similarities[:5] if s > 0.3]

            if related:
                enhanced_desc = await self.enhance_entity(
                    visual_entity, related, context_chunks
                )
                enhanced[visual_entity.id] = enhanced_desc

        logger.info(f"Enhanced {len(enhanced)} unaligned entities")
        return enhanced

    # ========================================================================
    # Global Entity Construction
    # ========================================================================

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def create_global_entity(
        self,
        creative_id: str,
        scene_nodes: List[SceneNode],
        scene_metadata: Optional[Dict[str, Any]] = None,
    ) -> GlobalEntity:
        """
        Create a global entity representing the entire scene.

        Args:
            creative_id: The creative ID
            scene_nodes: Local entities in the scene
            scene_metadata: Optional metadata about the scene

        Returns:
            GlobalEntity object
        """
        # Format local entities for prompt
        local_entities_text = "\n".join([
            f"- {n.node_type}: {n.label}"
            for n in scene_nodes[:20]  # Limit for prompt length
        ])

        metadata_text = json.dumps(scene_metadata or {}, indent=2)

        prompt = GLOBAL_ENTITY_EXTRACTION_PROMPT.format(
            local_entities=local_entities_text,
            scene_metadata=metadata_text,
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    response_mime_type="application/json",
                ),
            )

            result = json.loads(response.text.strip())

            global_entity = GlobalEntity(
                id=f"global_{creative_id}",
                scene_description=result.get("scene_description", ""),
                scene_type=result.get("scene_type"),
                mood=result.get("mood"),
                visual_style=result.get("visual_style"),
                dominant_colors=result.get("color_palette", []),
                main_subject=result.get("main_subject"),
                local_entity_ids=[n.id for n in scene_nodes],
            )

            logger.info(f"Created global entity for creative {creative_id}")
            return global_entity

        except Exception as e:
            logger.warning(f"Global entity creation failed: {e}")
            # Return minimal global entity
            return GlobalEntity(
                id=f"global_{creative_id}",
                scene_description="Scene with " + ", ".join(
                    n.node_type.lower() for n in scene_nodes[:5]
                ),
                local_entity_ids=[n.id for n in scene_nodes],
            )

    # ========================================================================
    # Link Extraction (Legacy Support)
    # ========================================================================

    def _infer_link_type(self, scene_node: SceneNode, text_node: TextNode) -> str:
        """Infer link type based on node types."""
        scene_type = scene_node.node_type.lower()
        text_type = text_node.node_type.lower()

        if text_type in ["benefit", "claim"]:
            if scene_type == "person":
                return "demonstrates"
            elif scene_type == "object":
                return "illustrates"
            return "reinforces"

        if text_type == "cta":
            return "reinforces"

        if text_type == "brand_mention":
            return "brands"

        if scene_type == "background":
            return "contextualizes"

        return "illustrates"

    def _infer_marketing_impact(self, similarity: float) -> str:
        """Infer marketing impact based on similarity score."""
        if similarity > 0.8:
            return "high"
        elif similarity > 0.5:
            return "medium"
        return "low"

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    async def _validate_link_with_llm(
        self,
        link: CrossModalLink,
        scene_node: SceneNode,
        text_node: TextNode,
    ) -> CrossModalLink:
        """Validate and refine a link using LLM."""
        prompt = LLM_VALIDATION_PROMPT.format(
            visual_type=scene_node.node_type,
            visual_label=scene_node.label,
            visual_attrs=json.dumps(scene_node.attributes, default=str),
            text_type=text_node.node_type,
            text_content=text_node.content,
            text_attrs=json.dumps(text_node.attributes, default=str),
            similarity=link.semantic_alignment,
            cluster_id=link.cluster_id,
        )

        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )

            result = json.loads(response.text.strip())

            if result.get("is_valid", True):
                link.link_type = result.get("link_type", link.link_type)
                link.confidence = float(result.get("confidence", link.confidence))
                link.description = result.get("description", link.description)
                link.marketing_impact = result.get("marketing_impact", link.marketing_impact)
            else:
                link.confidence = 0.0  # Mark as invalid

        except Exception as e:
            logger.warning(f"LLM validation failed: {e}")
            # Keep original values

        return link

    async def extract_links(
        self,
        clusters: List[Cluster],
        adjacency: np.ndarray,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
    ) -> List[CrossModalLink]:
        """
        Extract cross-modal links from clusters.

        Args:
            clusters: List of Cluster objects
            adjacency: Adjacency matrix
            scene_nodes: Original list of scene nodes
            text_nodes: Original list of text nodes

        Returns:
            List of CrossModalLink objects
        """
        logger.info(f"Extracting links from {len(clusters)} clusters")

        links = []
        n_scene = len(scene_nodes)

        # Build index mappings
        scene_id_to_idx = {n.id: i for i, n in enumerate(scene_nodes)}
        text_id_to_idx = {n.id: i for i, n in enumerate(text_nodes)}

        for cluster in clusters:
            # Skip clusters that don't have both types
            if not cluster.scene_nodes or not cluster.text_nodes:
                continue

            # Create links between scene and text nodes in the same cluster
            for scene_node in cluster.scene_nodes:
                for text_node in cluster.text_nodes:
                    # Get similarity score
                    scene_idx = scene_id_to_idx.get(scene_node.id)
                    text_idx = text_id_to_idx.get(text_node.id)

                    if scene_idx is not None and text_idx is not None:
                        sim_score = adjacency[scene_idx, n_scene + text_idx]
                    else:
                        sim_score = 0.5

                    # Determine link type based on node types
                    link_type = self._infer_link_type(scene_node, text_node)

                    link = CrossModalLink(
                        visual_node_id=scene_node.id,
                        text_node_id=text_node.id,
                        link_type=link_type,
                        semantic_alignment=float(sim_score),
                        confidence=float(sim_score * cluster.cohesion),
                        description=f"{scene_node.label} relates to {text_node.content[:50]}",
                        marketing_impact=self._infer_marketing_impact(sim_score),
                        cluster_id=cluster.cluster_id,
                    )

                    # Validate with LLM if confidence is borderline
                    if self._use_llm_validation and 0.4 < link.confidence < 0.7:
                        link = await self._validate_link_with_llm(link, scene_node, text_node)

                    if link.confidence >= self._confidence_threshold:
                        links.append(link)

        logger.info(f"Extracted {len(links)} cross-modal links")
        return links

    # ========================================================================
    # Main Pipeline Methods
    # ========================================================================

    async def link_creative(
        self,
        creative_id: str,
        scene_nodes: List[Dict[str, Any]],
        text_nodes: List[Dict[str, Any]],
    ) -> List[CrossModalLink]:
        """
        Legacy pipeline to create cross-modal links for a creative.
        Uses basic spectral clustering without enhanced CMEL.

        Args:
            creative_id: The creative ID
            scene_nodes: List of extracted scene nodes
            text_nodes: List of extracted text nodes

        Returns:
            List of CrossModalLink objects
        """
        logger.info(f"Creating cross-modal links for creative {creative_id}")

        if not scene_nodes or not text_nodes:
            logger.info("No nodes to link (missing scene or text nodes)")
            return []

        # Step 1: Embed all nodes
        embedded_scene = await self.embed_scene_nodes(scene_nodes)
        embedded_text = await self.embed_text_nodes(text_nodes)

        # Step 2: Build similarity matrix (simple cosine similarity)
        adjacency = await self.build_weighted_adjacency(
            embedded_scene, embedded_text, existing_relations=None
        )

        if adjacency.size == 0:
            return []

        # Step 3: Cluster entities
        labels = self.spectral_cluster_laplacian(adjacency)
        clusters = self.form_clusters(labels, embedded_scene, embedded_text, adjacency)

        # Step 4: Extract links
        links = await self.extract_links(
            clusters,
            adjacency,
            embedded_scene,
            embedded_text,
        )

        logger.info(f"Created {len(links)} cross-modal links for creative {creative_id}")
        return links

    async def link_creative_enhanced(
        self,
        creative_id: str,
        scene_nodes: List[Dict[str, Any]],
        text_nodes: List[Dict[str, Any]],
        existing_relations: Optional[List[GraphEdge]] = None,
        context_chunks: Optional[str] = None,
        scene_metadata: Optional[Dict[str, Any]] = None,
    ) -> CMELResult:
        """
        Enhanced CMEL pipeline based on MMGraphRAG paper.

        Features:
        - Weighted adjacency with LLM relation weights
        - Laplacian spectral clustering with DBSCAN
        - Two-stage linking: candidate generation + LLM alignment
        - Entity enhancement for unaligned visual entities
        - Global entity construction

        Args:
            creative_id: The creative ID
            scene_nodes: List of extracted scene nodes
            text_nodes: List of extracted text nodes
            existing_relations: Optional list of existing graph edges
            context_chunks: Optional context text for enhancement
            scene_metadata: Optional scene metadata for global entity

        Returns:
            CMELResult with aligned pairs, enhancements, and global entity
        """
        logger.info(f"Running enhanced CMEL for creative {creative_id}")

        result = CMELResult()

        if not scene_nodes:
            logger.info("No scene nodes to link")
            return result

        # Step 1: Embed all nodes
        embedded_scene = await self.embed_scene_nodes(scene_nodes)
        embedded_text = await self.embed_text_nodes(text_nodes) if text_nodes else []

        # Step 2 + 3: Adjacency and clustering
        if settings.cmel_text_first_clustering and embedded_text:
            # Paper-aligned: cluster text nodes first, then project scene nodes
            text_only_relations = [
                e for e in (existing_relations or [])
                if any(t.id == e.source for t in embedded_text)
                and any(t.id == e.target for t in embedded_text)
            ]
            text_adjacency = await self.build_weighted_adjacency(
                [], embedded_text, text_only_relations,
            )
            if text_adjacency.size == 0:
                return result

            text_labels = self.spectral_cluster_laplacian(text_adjacency)
            text_clusters = self.form_clusters(text_labels, [], embedded_text, text_adjacency)

            # Project scene nodes onto nearest text cluster by embedding similarity
            for scene_node in embedded_scene:
                nearest = self._nearest_text_cluster(scene_node, text_clusters)
                if nearest is not None:
                    nearest.scene_nodes.append(scene_node)
                elif text_clusters:
                    text_clusters[0].scene_nodes.append(scene_node)

            clusters = text_clusters
            # Rebuild full adjacency for later enhancement / cohesion
            adjacency = await self.build_weighted_adjacency(
                embedded_scene, embedded_text, existing_relations,
            )
            for cluster in clusters:
                cluster.cohesion = self._calculate_cohesion(
                    cluster, adjacency, embedded_scene, embedded_text,
                )
        else:
            adjacency = await self.build_weighted_adjacency(
                embedded_scene, embedded_text, existing_relations,
            )
            if adjacency.size == 0:
                return result

            labels = self.spectral_cluster_laplacian(adjacency)
            clusters = self.form_clusters(labels, embedded_scene, embedded_text, adjacency)

        result.n_clusters = len(clusters)
        result.cluster_cohesion_avg = (
            sum(c.cohesion for c in clusters) / len(clusters)
            if clusters else 0.0
        )

        # Step 4: Two-stage linking
        if embedded_text:
            # Stage 1: Generate candidate sets
            candidate_sets = self.generate_candidate_sets(clusters)

            # Stage 2: LLM alignment for each visual entity
            aligned_visual_ids = set()
            aligned_text_ids = set()

            for visual_id, candidates in candidate_sets.items():
                # Find the visual entity
                visual_entity = next(
                    (n for n in embedded_scene if n.id == visual_id), None
                )
                if not visual_entity:
                    continue

                matched_id, confidence = await self.align_entity_with_llm(
                    visual_entity, candidates, context_chunks
                )

                if matched_id and confidence >= self._confidence_threshold:
                    result.add_aligned_pair(visual_id, matched_id, confidence)
                    aligned_visual_ids.add(visual_id)
                    aligned_text_ids.add(matched_id)

            # Identify unaligned entities
            result.unaligned_visual = [
                n.id for n in embedded_scene if n.id not in aligned_visual_ids
            ]
            result.unaligned_text = [
                n.id for n in embedded_text if n.id not in aligned_text_ids
            ]

            # Step 5: Enhance unaligned visual entities
            unaligned_nodes = [
                n for n in embedded_scene if n.id in result.unaligned_visual
            ]
            if unaligned_nodes:
                result.enhanced_entities = await self.enhance_unaligned_entities(
                    unaligned_nodes, embedded_text, adjacency,
                    embedded_scene, context_chunks
                )
        else:
            # No text nodes - all visual entities are unaligned
            result.unaligned_visual = [n.id for n in embedded_scene]

        # Step 6: Create global entity
        result.global_entity = await self.create_global_entity(
            creative_id, embedded_scene, scene_metadata
        )

        # Set aligned_text_entity_id: pick best-aligned text entity
        if result.global_entity and result.aligned_pairs:
            best_text_id = None
            best_score = 0.0
            for visual_id, text_id in result.aligned_pairs:
                score = result.get_alignment_score(visual_id, text_id)
                if score > best_score:
                    best_score = score
                    best_text_id = text_id
            if best_text_id:
                result.global_entity.aligned_text_entity_id = best_text_id
                result.global_entity.alignment_confidence = best_score

        # Populate fusion stats
        result.fusion_stats = {
            "total_visual": len(embedded_scene),
            "total_text": len(embedded_text),
            "aligned_count": len(result.aligned_pairs),
            "enhanced_count": len(result.enhanced_entities),
            "alignment_rate": (
                len(result.aligned_pairs) / len(embedded_scene)
                if embedded_scene else 0.0
            ),
        }

        logger.info(
            f"Enhanced CMEL complete: {len(result.aligned_pairs)} aligned, "
            f"{len(result.enhanced_entities)} enhanced, "
            f"global entity: {result.global_entity.id if result.global_entity else 'None'}"
        )

        return result

    # ========================================================================
    # Neo4j Storage
    # ========================================================================

    async def store_links_in_neo4j(
        self,
        creative_id: str,
        links: List[CrossModalLink],
    ) -> int:
        """
        Store cross-modal links in Neo4j.

        Args:
            creative_id: The creative ID
            links: List of CrossModalLink objects

        Returns:
            Number of links stored
        """
        count = 0

        for link in links:
            visual_id = f"scene_{creative_id}_{link.visual_node_id}"
            text_id = f"text_{creative_id}_{link.text_node_id}"
            link_type = link.link_type.upper()

            query = f"""
            MATCH (v:SceneNode {{id: $visual_id}})
            MATCH (t:TextNode {{id: $text_id}})
            MERGE (v)-[r:CROSS_MODAL_{link_type}]->(t)
            SET r.semantic_alignment = $semantic_alignment,
                r.confidence = $confidence,
                r.description = $description,
                r.marketing_impact = $marketing_impact,
                r.cluster_id = $cluster_id,
                r.method = 'spectral_clustering'
            """

            try:
                self._neo4j.run_write_query(query, {
                    "visual_id": visual_id,
                    "text_id": text_id,
                    "semantic_alignment": link.semantic_alignment,
                    "confidence": link.confidence,
                    "description": link.description,
                    "marketing_impact": link.marketing_impact,
                    "cluster_id": link.cluster_id,
                })
                count += 1
            except Exception as e:
                logger.warning(f"Failed to store link: {e}")

        return count

    async def store_cmel_result_in_neo4j(
        self,
        creative_id: str,
        result: CMELResult,
    ) -> Dict[str, int]:
        """
        Store enhanced CMEL result in Neo4j.

        Args:
            creative_id: The creative ID
            result: CMELResult from enhanced CMEL

        Returns:
            Counts of stored entities
        """
        counts = {"aligned": 0, "enhanced": 0, "global": 0}

        # Store aligned pairs
        for visual_id, text_id in result.aligned_pairs:
            score = result.get_alignment_score(visual_id, text_id)
            
            query = """
            MATCH (v:SceneNode {id: $visual_id})
            MATCH (t) WHERE t.id = $text_id
            MERGE (v)-[r:CMEL_ALIGNED]->(t)
            SET r.alignment_score = $score,
                r.method = 'enhanced_cmel'
            """
            
            try:
                self._neo4j.run_write_query(query, {
                    "visual_id": f"scene_{creative_id}_{visual_id}",
                    "text_id": text_id,
                    "score": score,
                })
                counts["aligned"] += 1
            except Exception as e:
                logger.warning(f"Failed to store aligned pair: {e}")

        # Store enhanced descriptions
        for entity_id, enhanced_desc in result.enhanced_entities.items():
            query = """
            MATCH (n:SceneNode {id: $node_id})
            SET n.enhanced_description = $enhanced_desc,
                n.cmel_enhanced = true
            """
            
            try:
                self._neo4j.run_write_query(query, {
                    "node_id": f"scene_{creative_id}_{entity_id}",
                    "enhanced_desc": enhanced_desc,
                })
                counts["enhanced"] += 1
            except Exception as e:
                logger.warning(f"Failed to store enhanced entity: {e}")

        # Store global entity
        if result.global_entity:
            ge = result.global_entity
            
            query = """
            MERGE (g:GlobalEntity {id: $id})
            SET g.scene_description = $scene_description,
                g.scene_type = $scene_type,
                g.mood = $mood,
                g.visual_style = $visual_style,
                g.dominant_colors = $colors,
                g.main_subject = $main_subject
            WITH g
            MATCH (c:Creative {id: $creative_id})
            MERGE (c)-[:HAS_GLOBAL_ENTITY]->(g)
            """
            
            try:
                self._neo4j.run_write_query(query, {
                    "id": ge.id,
                    "scene_description": ge.scene_description,
                    "scene_type": ge.scene_type,
                    "mood": ge.mood,
                    "visual_style": ge.visual_style,
                    "colors": ge.dominant_colors,
                    "main_subject": ge.main_subject,
                    "creative_id": creative_id,
                })
                counts["global"] = 1
            except Exception as e:
                logger.warning(f"Failed to store global entity: {e}")

            # Link global entity to local entities
            for local_id in ge.local_entity_ids:
                link_query = """
                MATCH (g:GlobalEntity {id: $global_id})
                MATCH (n:SceneNode {id: $local_id})
                MERGE (g)-[:CONTAINS_ENTITY]->(n)
                """
                
                try:
                    self._neo4j.run_write_query(link_query, {
                        "global_id": ge.id,
                        "local_id": f"scene_{creative_id}_{local_id}",
                    })
                except Exception:
                    pass  # Non-critical

        return counts


# ============================================================================
# Singleton Instance
# ============================================================================

_cross_modal_linker: Optional[CrossModalLinker] = None


def get_cross_modal_linker() -> CrossModalLinker:
    """Get the cross-modal linker singleton."""
    global _cross_modal_linker
    if _cross_modal_linker is None:
        _cross_modal_linker = CrossModalLinker()
    return _cross_modal_linker
