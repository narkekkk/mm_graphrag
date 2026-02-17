"""
Tests for Cross-Modal Entity Linking (CMEL) implementation.

Based on MMGraphRAG paper enhancements:
- Weighted adjacency matrix with LLM relation weights
- Laplacian spectral clustering with DBSCAN
- Two-stage linking: candidate generation + LLM alignment
- Entity enhancement for non-aligned visual entities
- Global entity construction
"""

import asyncio
import pytest
import numpy as np
from unittest.mock import MagicMock, AsyncMock, patch
from typing import List, Dict, Any

from src.services.cross_modal_linker import (
    CrossModalLinker,
    SceneNode,
    TextNode,
    Cluster,
    CrossModalLink,
)
from src.models.semantic_graph import (
    GlobalEntity,
    CMELResult,
    GraphEdge,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_embedder():
    """Create a mock embedding service."""
    embedder = MagicMock()
    
    # Return consistent embeddings based on text content
    async def mock_generate_batch(texts: List[str]) -> List[List[float]]:
        embeddings = []
        for text in texts:
            # Generate deterministic embeddings based on text hash
            np.random.seed(hash(text) % (2**32))
            embedding = np.random.randn(768).tolist()
            embeddings.append(embedding)
        return embeddings
    
    embedder.generate_embeddings_batch = AsyncMock(side_effect=mock_generate_batch)
    return embedder


@pytest.fixture
def mock_neo4j_client():
    """Create a mock Neo4j client."""
    client = MagicMock()
    client.run_write_query = MagicMock()
    client.run_query = MagicMock(return_value=[])
    return client


@pytest.fixture
def mock_llm_model():
    """Create a mock LLM model for Gemini."""
    model = MagicMock()
    
    # Mock generate_content to return valid JSON
    def mock_generate(prompt, **kwargs):
        response = MagicMock()
        
        # Detect prompt type and return appropriate response
        if "relation" in prompt.lower() and "weight" in prompt.lower():
            # Return all numeric values for relation weights
            response.text = '{"HOLDS": 0.95, "USES": 0.9, "LOCATED_IN": 0.7, "NEXT_TO": 0.6, "DEMONSTRATES": 0.85, "PROMOTES": 0.8}'
        elif "alignment" in prompt.lower() or "match" in prompt.lower():
            response.text = "hook_0"
        elif "enhance" in prompt.lower():
            response.text = '{"entity_name": "Enhanced Entity", "entity_type": "object", "description": "Enhanced description with context", "original_name": "Original"}'
        elif "global" in prompt.lower() or "scene" in prompt.lower():
            response.text = '{"scene_description": "A product demonstration scene", "main_subject": "Product showcase", "scene_type": "indoor", "dominant_elements": ["product", "presenter"], "mood": "professional", "visual_style": "minimal", "color_palette": ["white", "blue"]}'
        elif "valid" in prompt.lower():
            response.text = '{"is_valid": true, "link_type": "demonstrates", "confidence": 0.85, "description": "Visual demonstrates text concept", "marketing_impact": "high"}'
        else:
            response.text = '{}'
        
        return response
    
    model.generate_content = MagicMock(side_effect=mock_generate)
    return model


@pytest.fixture
def sample_scene_nodes() -> List[Dict[str, Any]]:
    """Create sample scene nodes for testing."""
    return [
        {
            "id": "person_1",
            "type": "person",
            "label": "Female presenter in blue shirt",
            "attributes": {
                "visual_features": "professional attire, speaking gesture",
                "prominence": "high",
            },
        },
        {
            "id": "object_1",
            "type": "object",
            "label": "Product package",
            "attributes": {
                "visual_features": "white box, brand logo visible",
                "prominence": "high",
            },
        },
        {
            "id": "background_1",
            "type": "background",
            "label": "Modern studio setting",
            "attributes": {
                "visual_features": "white walls, soft lighting",
                "prominence": "low",
            },
        },
    ]


@pytest.fixture
def sample_text_nodes() -> List[Dict[str, Any]]:
    """Create sample text nodes for testing."""
    return [
        {
            "id": "hook_0",
            "type": "hook",
            "content": "Transform your life with our revolutionary product",
        },
        {
            "id": "cta_0",
            "type": "cta",
            "content": "Buy now and save 20%",
        },
        {
            "id": "emotion_0",
            "type": "emotion",
            "content": "excitement: Creates anticipation for results",
        },
    ]


@pytest.fixture
def sample_graph_edges() -> List[GraphEdge]:
    """Create sample graph edges for testing."""
    return [
        GraphEdge(source="person_1", target="object_1", relation="HOLDS", weight=0.9),
        GraphEdge(source="person_1", target="background_1", relation="LOCATED_IN", weight=0.8),
        GraphEdge(source="object_1", target="background_1", relation="LOCATED_IN", weight=0.7),
    ]


@pytest.fixture
def cross_modal_linker(mock_embedder, mock_neo4j_client, mock_llm_model):
    """Create a CrossModalLinker instance with mocked dependencies."""
    with patch("src.services.cross_modal_linker.get_embedding_service", return_value=mock_embedder), \
         patch("src.services.cross_modal_linker.get_neo4j_client", return_value=mock_neo4j_client), \
         patch("src.services.cross_modal_linker.genai") as mock_genai:
        
        mock_genai.GenerativeModel.return_value = mock_llm_model
        mock_genai.GenerationConfig = MagicMock()
        
        linker = CrossModalLinker(
            neo4j_client=mock_neo4j_client,
            embedding_service=mock_embedder,
            confidence_threshold=0.5,
            use_llm_validation=True,
            use_enhanced_cmel=True,
        )
        linker._model = mock_llm_model
        
        return linker


# ============================================================================
# Unit Tests: Weighted Adjacency Matrix
# ============================================================================

class TestWeightedAdjacencyMatrix:
    """Tests for weighted adjacency matrix construction."""

    @pytest.mark.asyncio
    async def test_build_weighted_adjacency_basic(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
    ):
        """Test basic adjacency matrix construction."""
        # Embed nodes
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        text_nodes = await cross_modal_linker.embed_text_nodes(sample_text_nodes)
        
        # Build adjacency matrix
        adjacency = await cross_modal_linker.build_weighted_adjacency(
            scene_nodes, text_nodes, existing_relations=None
        )
        
        # Verify shape
        n_total = len(scene_nodes) + len(text_nodes)
        assert adjacency.shape == (n_total, n_total)
        
        # Verify symmetry
        assert np.allclose(adjacency, adjacency.T)
        
        # Verify diagonal is 1
        assert np.allclose(np.diag(adjacency), 1.0)
        
        # Verify values are in [0, 1]
        assert np.all(adjacency >= 0)
        assert np.all(adjacency <= 1)

    @pytest.mark.asyncio
    async def test_build_weighted_adjacency_with_relations(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
        sample_graph_edges,
    ):
        """Test adjacency matrix with relation weights applied."""
        # Embed nodes
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        text_nodes = await cross_modal_linker.embed_text_nodes(sample_text_nodes)
        
        # Build adjacency without relations
        adjacency_no_rel = await cross_modal_linker.build_weighted_adjacency(
            scene_nodes, text_nodes, existing_relations=None
        )
        
        # Build adjacency with relations
        adjacency_with_rel = await cross_modal_linker.build_weighted_adjacency(
            scene_nodes, text_nodes, existing_relations=sample_graph_edges
        )
        
        # Matrices should have same shape
        assert adjacency_with_rel.shape == adjacency_no_rel.shape
        
        # With relations, some values may be modified
        # (depends on which node IDs match)

    @pytest.mark.asyncio
    async def test_relation_weights_caching(self, cross_modal_linker):
        """Test that relation weights are cached."""
        # Clear cache at start
        CrossModalLinker._relation_weights_cache = None
        
        try:
            # Set a known cache value to test caching mechanism
            test_weights = {"HOLDS": 0.95, "USES": 0.9, "LOCATED_IN": 0.7}
            CrossModalLinker._relation_weights_cache = test_weights
            
            # Get weights - should return cached value without calling LLM
            weights1 = await cross_modal_linker._get_relation_weights()
            weights2 = await cross_modal_linker._get_relation_weights()
            
            # Should be same object (cached)
            assert weights1 is weights2
            assert weights1 is test_weights
            
            # Verify weights match what we set
            assert weights1["HOLDS"] == 0.95
            assert weights1["USES"] == 0.9
            assert weights1["LOCATED_IN"] == 0.7
            
            # Verify all weights are valid
            for key, val in weights1.items():
                assert isinstance(val, (int, float)), f"Weight for {key} should be numeric"
                assert 0 <= val <= 1, f"Weight {val} for {key} out of range [0, 1]"
        finally:
            # Clear cache after test
            CrossModalLinker._relation_weights_cache = None


# ============================================================================
# Unit Tests: Laplacian Spectral Clustering
# ============================================================================

class TestLaplacianSpectralClustering:
    """Tests for Laplacian eigen-decomposition with DBSCAN."""

    def test_spectral_cluster_laplacian_basic(self, cross_modal_linker):
        """Test basic spectral clustering."""
        # Create a simple adjacency matrix with clear clusters
        n = 6
        adjacency = np.eye(n)
        
        # Create two clusters: nodes 0-2 and nodes 3-5
        adjacency[0:3, 0:3] = 0.9
        adjacency[3:6, 3:6] = 0.9
        np.fill_diagonal(adjacency, 1.0)
        
        # Ensure symmetry
        adjacency = (adjacency + adjacency.T) / 2
        
        # Run clustering
        labels = cross_modal_linker.spectral_cluster_laplacian(
            adjacency,
            n_eigenvectors=2,
            dbscan_eps=0.5,
            dbscan_min_samples=2,
        )
        
        # Should return labels for all nodes
        assert len(labels) == n
        
        # Should form clusters (not all same label unless very similar)
        # Note: exact cluster assignment may vary

    def test_spectral_cluster_laplacian_single_node(self, cross_modal_linker):
        """Test clustering with single node."""
        adjacency = np.array([[1.0]])
        labels = cross_modal_linker.spectral_cluster_laplacian(adjacency)
        
        assert len(labels) == 1
        assert labels[0] == 0

    def test_spectral_cluster_laplacian_two_nodes(self, cross_modal_linker):
        """Test clustering with two nodes."""
        adjacency = np.array([
            [1.0, 0.8],
            [0.8, 1.0],
        ])
        labels = cross_modal_linker.spectral_cluster_laplacian(adjacency)
        
        assert len(labels) == 2

    def test_fallback_clustering(self, cross_modal_linker):
        """Test fallback clustering method."""
        n = 5
        # Create random similarity matrix
        np.random.seed(42)
        similarity = np.random.rand(n, n)
        similarity = (similarity + similarity.T) / 2
        np.fill_diagonal(similarity, 1.0)
        
        labels = cross_modal_linker._fallback_clustering(similarity, n_clusters=2)
        
        assert len(labels) == n
        # All labels should be valid cluster IDs
        assert all(0 <= l < 2 for l in labels)


# ============================================================================
# Unit Tests: Cluster Formation
# ============================================================================

class TestClusterFormation:
    """Tests for cluster formation from labels."""

    @pytest.mark.asyncio
    async def test_form_clusters(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
    ):
        """Test cluster formation from labels."""
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        text_nodes = await cross_modal_linker.embed_text_nodes(sample_text_nodes)
        
        n_total = len(scene_nodes) + len(text_nodes)
        
        # Create mock labels (2 clusters)
        labels = np.array([0, 0, 1, 0, 1, 1])[:n_total]
        
        # Create adjacency
        adjacency = np.random.rand(n_total, n_total)
        adjacency = (adjacency + adjacency.T) / 2
        np.fill_diagonal(adjacency, 1.0)
        
        # Form clusters
        clusters = cross_modal_linker.form_clusters(
            labels, scene_nodes, text_nodes, adjacency
        )
        
        # Should have clusters
        assert len(clusters) > 0
        
        # Each cluster should have cohesion score
        for cluster in clusters:
            assert 0 <= cluster.cohesion <= 1

    @pytest.mark.asyncio
    async def test_calculate_cohesion(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
    ):
        """Test cluster cohesion calculation."""
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        text_nodes = await cross_modal_linker.embed_text_nodes(sample_text_nodes)
        
        # Create a cluster with some nodes
        cluster = Cluster(
            cluster_id=0,
            scene_nodes=scene_nodes[:2],
            text_nodes=text_nodes[:1],
        )
        
        n_total = len(scene_nodes) + len(text_nodes)
        adjacency = np.ones((n_total, n_total)) * 0.8
        np.fill_diagonal(adjacency, 1.0)
        
        cohesion = cross_modal_linker._calculate_cohesion(
            cluster, adjacency, scene_nodes, text_nodes
        )
        
        # Cohesion should be between 0 and 1
        assert 0 <= cohesion <= 1


# ============================================================================
# Unit Tests: Candidate Generation
# ============================================================================

class TestCandidateGeneration:
    """Tests for candidate set generation (Stage 1)."""

    @pytest.mark.asyncio
    async def test_generate_candidate_sets(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
    ):
        """Test candidate set generation from clusters."""
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        text_nodes = await cross_modal_linker.embed_text_nodes(sample_text_nodes)
        
        # Create clusters
        cluster = Cluster(
            cluster_id=0,
            scene_nodes=scene_nodes,
            text_nodes=text_nodes,
        )
        
        candidates = cross_modal_linker.generate_candidate_sets([cluster])
        
        # Should have candidates for each scene node
        assert len(candidates) == len(scene_nodes)
        
        # Each scene node should have text nodes as candidates
        for scene_id, candidate_list in candidates.items():
            assert len(candidate_list) == len(text_nodes)

    def test_generate_candidate_sets_empty_cluster(self, cross_modal_linker):
        """Test candidate generation with empty clusters."""
        # Cluster with no text nodes
        cluster = Cluster(
            cluster_id=0,
            scene_nodes=[SceneNode(id="s1", node_type="object", label="Test")],
            text_nodes=[],
        )
        
        candidates = cross_modal_linker.generate_candidate_sets([cluster])
        
        # No candidates for scene nodes in this cluster
        assert len(candidates) == 0


# ============================================================================
# Unit Tests: Entity Enhancement
# ============================================================================

class TestEntityEnhancement:
    """Tests for entity enhancement of unaligned visual entities."""

    @pytest.mark.asyncio
    async def test_enhance_entity(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
    ):
        """Test single entity enhancement."""
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        text_nodes = await cross_modal_linker.embed_text_nodes(sample_text_nodes)
        
        enhanced_desc = await cross_modal_linker.enhance_entity(
            visual_entity=scene_nodes[0],
            related_text_entities=text_nodes,
            context_chunks="Product demonstration context",
        )
        
        # Should return a non-empty description
        assert isinstance(enhanced_desc, str)
        assert len(enhanced_desc) > 0


# ============================================================================
# Unit Tests: Global Entity Construction
# ============================================================================

class TestGlobalEntityConstruction:
    """Tests for global entity construction."""

    @pytest.mark.asyncio
    async def test_create_global_entity(
        self,
        cross_modal_linker,
        sample_scene_nodes,
    ):
        """Test global entity creation."""
        scene_nodes = await cross_modal_linker.embed_scene_nodes(sample_scene_nodes)
        
        global_entity = await cross_modal_linker.create_global_entity(
            creative_id="test_creative_123",
            scene_nodes=scene_nodes,
            scene_metadata={"scene_type": "product_demo"},
        )
        
        # Should return a GlobalEntity
        assert isinstance(global_entity, GlobalEntity)
        assert global_entity.id == "global_test_creative_123"
        assert len(global_entity.local_entity_ids) == len(scene_nodes)

    @pytest.mark.asyncio
    async def test_create_global_entity_minimal(self, cross_modal_linker):
        """Test global entity creation with minimal data."""
        scene_nodes = [
            SceneNode(id="s1", node_type="object", label="Test object"),
        ]
        
        global_entity = await cross_modal_linker.create_global_entity(
            creative_id="minimal_test",
            scene_nodes=scene_nodes,
            scene_metadata=None,
        )
        
        assert global_entity.id == "global_minimal_test"


# ============================================================================
# Integration Tests: Full CMEL Pipeline
# ============================================================================

class TestFullCMELPipeline:
    """Integration tests for the complete CMEL pipeline."""

    @pytest.mark.asyncio
    async def test_link_creative_enhanced_full(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
        sample_graph_edges,
    ):
        """Test full enhanced CMEL pipeline."""
        result = await cross_modal_linker.link_creative_enhanced(
            creative_id="test_creative_full",
            scene_nodes=sample_scene_nodes,
            text_nodes=sample_text_nodes,
            existing_relations=sample_graph_edges,
            context_chunks="Product demonstration context",
            scene_metadata={"scene_type": "demo"},
        )
        
        # Should return CMELResult
        assert isinstance(result, CMELResult)
        
        # Should have clustering stats
        assert result.n_clusters > 0
        
        # Should have global entity
        assert result.global_entity is not None
        
        # Should have fusion stats
        assert "total_visual" in result.fusion_stats
        assert "total_text" in result.fusion_stats

    @pytest.mark.asyncio
    async def test_link_creative_enhanced_no_text(
        self,
        cross_modal_linker,
        sample_scene_nodes,
    ):
        """Test enhanced CMEL with no text nodes."""
        result = await cross_modal_linker.link_creative_enhanced(
            creative_id="test_no_text",
            scene_nodes=sample_scene_nodes,
            text_nodes=[],
            existing_relations=None,
            context_chunks=None,
            scene_metadata=None,
        )
        
        # Should return CMELResult with no alignments
        assert isinstance(result, CMELResult)
        assert len(result.aligned_pairs) == 0
        
        # All visual entities should be unaligned
        assert len(result.unaligned_visual) == len(sample_scene_nodes)
        
        # Should still have global entity
        assert result.global_entity is not None

    @pytest.mark.asyncio
    async def test_link_creative_legacy(
        self,
        cross_modal_linker,
        sample_scene_nodes,
        sample_text_nodes,
    ):
        """Test legacy link_creative method still works."""
        links = await cross_modal_linker.link_creative(
            creative_id="test_legacy",
            scene_nodes=sample_scene_nodes,
            text_nodes=sample_text_nodes,
        )
        
        # Should return list of CrossModalLink
        assert isinstance(links, list)


# ============================================================================
# Tests: CMELResult Model
# ============================================================================

class TestCMELResultModel:
    """Tests for the CMELResult model."""

    def test_cmel_result_add_aligned_pair(self):
        """Test adding aligned pairs."""
        result = CMELResult()
        
        result.add_aligned_pair("visual_1", "text_1", 0.85)
        
        assert len(result.aligned_pairs) == 1
        assert ("visual_1", "text_1") in result.aligned_pairs
        assert result.get_alignment_score("visual_1", "text_1") == 0.85

    def test_cmel_result_to_summary(self):
        """Test CMELResult summary generation."""
        result = CMELResult(
            aligned_pairs=[("v1", "t1"), ("v2", "t2")],
            alignment_scores={"v1:t1": 0.9, "v2:t2": 0.8},
            unaligned_visual=["v3"],
            unaligned_text=["t3"],
            enhanced_entities={"v3": "Enhanced description"},
            n_clusters=3,
            cluster_cohesion_avg=0.75,
        )
        
        summary = result.to_summary()
        
        assert summary["total_aligned"] == 2
        assert summary["total_unaligned_visual"] == 1
        assert summary["total_enhanced"] == 1
        assert summary["n_clusters"] == 3
        # Use pytest.approx for floating point comparison
        assert summary["avg_alignment_score"] == pytest.approx(0.85, rel=1e-9)


# ============================================================================
# Tests: GlobalEntity Model
# ============================================================================

class TestGlobalEntityModel:
    """Tests for the GlobalEntity model."""

    def test_global_entity_to_unified_node(self):
        """Test converting GlobalEntity to UnifiedNode."""
        global_entity = GlobalEntity(
            id="global_123",
            scene_description="A product demonstration scene with presenter",
            scene_type="indoor",
            mood="professional",
            local_entity_ids=["s1", "s2", "s3"],
            alignment_confidence=0.9,
        )
        
        unified_node = global_entity.to_unified_node()
        
        assert unified_node.id == "global_123"
        assert unified_node.type == "GLOBAL"
        assert unified_node.confidence == 0.9


# ============================================================================
# Tests: Neo4j Storage
# ============================================================================

class TestNeo4jStorage:
    """Tests for storing CMEL results in Neo4j."""

    @pytest.mark.asyncio
    async def test_store_cmel_result(
        self,
        cross_modal_linker,
        mock_neo4j_client,
    ):
        """Test storing CMEL result in Neo4j."""
        result = CMELResult(
            aligned_pairs=[("visual_1", "text_1")],
            alignment_scores={"visual_1:text_1": 0.9},
            enhanced_entities={"visual_2": "Enhanced description"},
            global_entity=GlobalEntity(
                id="global_test",
                scene_description="Test scene",
                local_entity_ids=["visual_1", "visual_2"],
            ),
        )
        
        counts = await cross_modal_linker.store_cmel_result_in_neo4j(
            creative_id="test_creative",
            result=result,
        )
        
        # Should return counts
        assert isinstance(counts, dict)
        assert "aligned" in counts
        assert "enhanced" in counts
        assert "global" in counts
        
        # Neo4j should be called
        assert mock_neo4j_client.run_write_query.called
