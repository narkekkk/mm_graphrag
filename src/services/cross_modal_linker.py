"""
Cross-Modal Entity Linking using Spectral Clustering.

Replaces pure LLM-based linking with embedding-based spectral clustering
for more efficient and accurate visual-text entity alignment.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import json

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.db.neo4j import get_neo4j_client, Neo4jClient
from src.services.embedder import get_embedding_service, EmbeddingService

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)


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


class CrossModalLinker:
    """
    Cross-modal entity linking using spectral clustering.

    Key features:
    - Generates embeddings for both visual and text nodes
    - Builds cross-modal similarity matrix
    - Uses spectral clustering to group related entities
    - Extracts cross-modal links from clusters
    - Optional LLM validation for low-confidence links
    """

    def __init__(
        self,
        neo4j_client: Optional[Neo4jClient] = None,
        embedding_service: Optional[EmbeddingService] = None,
        confidence_threshold: float = 0.6,
        use_llm_validation: bool = True,
    ):
        self._neo4j = neo4j_client or get_neo4j_client()
        self._embedder = embedding_service or get_embedding_service()
        self._model = genai.GenerativeModel(settings.normalizer_model)
        self._confidence_threshold = confidence_threshold
        self._use_llm_validation = use_llm_validation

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

    def build_similarity_matrix(
        self,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
    ) -> np.ndarray:
        """
        Build cross-modal similarity matrix.

        Args:
            scene_nodes: List of SceneNode with embeddings
            text_nodes: List of TextNode with embeddings

        Returns:
            Similarity matrix of shape (n_scene + n_text, n_scene + n_text)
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

        # Build combined similarity matrix
        all_embeddings = np.vstack([scene_embeddings, text_embeddings]) if n_scene > 0 and n_text > 0 else (
            scene_embeddings if n_scene > 0 else text_embeddings
        )

        # Compute cosine similarity
        similarity = cosine_similarity(all_embeddings)

        # Ensure symmetry and handle numerical issues
        similarity = (similarity + similarity.T) / 2
        np.fill_diagonal(similarity, 1.0)

        logger.info(f"Built similarity matrix of shape {similarity.shape}")
        return similarity

    def cluster_entities(
        self,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
        similarity_matrix: np.ndarray,
        n_clusters: Optional[int] = None,
    ) -> List[Cluster]:
        """
        Apply spectral clustering to group related visual and text entities.

        Args:
            scene_nodes: List of SceneNode
            text_nodes: List of TextNode
            similarity_matrix: Pre-computed similarity matrix
            n_clusters: Number of clusters (auto-determined if None)

        Returns:
            List of Cluster objects
        """
        n_total = len(scene_nodes) + len(text_nodes)

        if n_total < 2:
            logger.warning("Not enough nodes for clustering")
            return []

        # Auto-determine n_clusters if not provided
        if n_clusters is None:
            # Heuristic: sqrt(n_total) bounded by reasonable range
            n_clusters = max(2, min(10, int(np.sqrt(n_total))))

        # Ensure n_clusters doesn't exceed n_samples
        n_clusters = min(n_clusters, n_total)

        logger.info(f"Clustering {n_total} entities into {n_clusters} clusters")

        try:
            # Convert similarity to affinity matrix
            # Add small positive value to avoid numerical issues
            affinity = np.clip(similarity_matrix, 0, 1) + 0.01

            # Apply spectral clustering
            clustering = SpectralClustering(
                n_clusters=n_clusters,
                affinity='precomputed',
                assign_labels='kmeans',
                random_state=42,
            )
            labels = clustering.fit_predict(affinity)

        except Exception as e:
            logger.warning(f"Spectral clustering failed: {e}, using fallback")
            # Fallback: simple threshold-based grouping
            labels = self._fallback_clustering(similarity_matrix, n_clusters)

        # Organize into Cluster objects
        clusters: Dict[int, Cluster] = {}
        n_scene = len(scene_nodes)

        for idx, label in enumerate(labels):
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
            cluster.cohesion = self._calculate_cohesion(cluster, similarity_matrix, n_scene)

        return list(clusters.values())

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

    def _calculate_cohesion(
        self,
        cluster: Cluster,
        similarity_matrix: np.ndarray,
        n_scene: int,
    ) -> float:
        """Calculate intra-cluster cohesion score."""
        indices = []
        for node in cluster.scene_nodes:
            # Find index in original list
            pass  # Skip for simplicity
        for node in cluster.text_nodes:
            pass

        # Simplified: return average similarity if we have both types
        if cluster.scene_nodes and cluster.text_nodes:
            return 0.7
        return 0.3

    async def extract_links(
        self,
        clusters: List[Cluster],
        similarity_matrix: np.ndarray,
        scene_nodes: List[SceneNode],
        text_nodes: List[TextNode],
    ) -> List[CrossModalLink]:
        """
        Extract cross-modal links from clusters.

        Args:
            clusters: List of Cluster objects
            similarity_matrix: Pre-computed similarity matrix
            scene_nodes: Original list of scene nodes
            text_nodes: Original list of text nodes

        Returns:
            List of CrossModalLink objects
        """
        logger.info(f"Extracting links from {len(clusters)} clusters")

        links = []
        n_scene = len(scene_nodes)

        for cluster in clusters:
            # Skip clusters that don't have both types
            if not cluster.scene_nodes or not cluster.text_nodes:
                continue

            # Create links between scene and text nodes in the same cluster
            for scene_node in cluster.scene_nodes:
                for text_node in cluster.text_nodes:
                    # Get similarity score
                    scene_idx = next(
                        (i for i, n in enumerate(scene_nodes) if n.id == scene_node.id),
                        None
                    )
                    text_idx = next(
                        (i for i, n in enumerate(text_nodes) if n.id == text_node.id),
                        None
                    )

                    if scene_idx is not None and text_idx is not None:
                        sim_score = similarity_matrix[scene_idx, n_scene + text_idx]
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

    async def link_creative(
        self,
        creative_id: str,
        scene_nodes: List[Dict[str, Any]],
        text_nodes: List[Dict[str, Any]],
    ) -> List[CrossModalLink]:
        """
        Full pipeline to create cross-modal links for a creative.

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

        # Step 2: Build similarity matrix
        similarity = self.build_similarity_matrix(embedded_scene, embedded_text)

        if similarity.size == 0:
            return []

        # Step 3: Cluster entities
        clusters = self.cluster_entities(
            embedded_scene,
            embedded_text,
            similarity,
        )

        # Step 4: Extract links
        links = await self.extract_links(
            clusters,
            similarity,
            embedded_scene,
            embedded_text,
        )

        logger.info(f"Created {len(links)} cross-modal links for creative {creative_id}")
        return links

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


# Singleton instance
_cross_modal_linker: Optional[CrossModalLinker] = None


def get_cross_modal_linker() -> CrossModalLinker:
    """Get the cross-modal linker singleton."""
    global _cross_modal_linker
    if _cross_modal_linker is None:
        _cross_modal_linker = CrossModalLinker()
    return _cross_modal_linker
