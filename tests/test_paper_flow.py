"""Tests for paper-mode creatives flow enhancements."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.answer_generator import GroundedAnswer
from src.services.context_aggregator import AggregatedContext, ContextAggregator
from src.services.creative_preprocessor import CreativePreprocessor, FeatureBlock
from src.services.hybrid_search import LocalResult
from src.services.img2graph_builder import Img2GraphBuilder
from src.services.mm_hybrid_generator import MMHybridGenerator
from src.services.mmkg_retriever import MMKGRetriever


class TestFeatureBlockSchema:
    def test_feature_block_has_extended_fields(self):
        block = FeatureBlock(
            id="block_1",
            label="frame_1",
            description="Frame block",
            block_type="frame",
            source_ref="video://frame/1",
            frame_index=1,
            track_id="track_a",
            modality="visual",
            evidence_confidence=0.91,
            bbox={"x1": 0.1, "y1": 0.1, "x2": 0.9, "y2": 0.9},
        )

        assert block.source_ref == "video://frame/1"
        assert block.frame_index == 1
        assert block.track_id == "track_a"
        assert block.modality == "visual"
        assert block.evidence_confidence == pytest.approx(0.91)
        assert block.bbox["x1"] == pytest.approx(0.1)


class TestPreprocessorASR:
    @pytest.mark.asyncio
    async def test_preprocessor_adds_transcript_chunks(self, sample_extracted_assets):
        preprocessor = CreativePreprocessor()

        mock_processor = MagicMock()
        mock_processor.extract_keyframes = AsyncMock(return_value=[])
        mock_processor.extract_audio_transcript = AsyncMock(return_value={
            "text": "hello world from transcript",
            "segments": [
                {"start": 0.0, "end": 1.2, "text": "hello world", "confidence": -0.2},
                {"start": 1.2, "end": 2.1, "text": "from transcript", "confidence": -0.3},
            ],
            "model": "test-asr",
            "language": "en",
        })

        with patch("src.services.creative_preprocessor.get_video_processor", return_value=mock_processor):
            result = await preprocessor.preprocess(
                creative_id="creative_test",
                extracted_assets=sample_extracted_assets,
                visual_data=b"fake_video",
                mime_type="video/mp4",
            )

        sources = [chunk.source for chunk in result.text_chunks]
        assert "transcript_segment" in sources


class TestImg2GraphOutputs:
    @pytest.mark.asyncio
    async def test_img2graph_returns_extended_outputs(self, sample_extracted_assets):
        builder = Img2GraphBuilder()
        blocks = [
            FeatureBlock(
                id="block_a",
                label="product shot",
                description="Product in hand",
                block_type="object",
                source_ref="asset://object/0",
                evidence_confidence=0.9,
                metadata={"brand": "TestBrand"},
            )
        ]

        result = await builder.build(
            creative_id="creative_a",
            feature_blocks=blocks,
            extracted_assets=sample_extracted_assets,
        )

        assert "block_entity_scores" in result
        assert "relation_evidences" in result
        assert "global_entity_source" in result
        assert isinstance(result["block_links"], list)


class TestRetrieverEvidence:
    @pytest.mark.asyncio
    async def test_retriever_returns_evidence_refs(self):
        neo4j = MagicMock()

        def run_query_side_effect(query, params=None):
            if "MATCH (c:Creative)-[r]-(n)" in query:
                return [{
                    "creative_id": "c1",
                    "node_id": "n1",
                    "labels": ["ImageEntity"],
                    "rel_type": "HAS_IMAGE_ENTITY",
                    "props": {"label": "product"},
                }]
            if "MATCH p = (a)-[*1..3]-(b)" in query:
                return [{"node_ids": ["n1", "n2"], "rel_types": ["USES"]}]
            if "MATCH (g:ImageGlobal)-[:GLOBAL_OF]->(c:Creative)" in query:
                return [{"id": "g1", "props": {"scene_description": "test"}, "creative_id": "c1"}]
            if "MATCH (f:FeatureBlock)-[:BLOCK_OF]->(c:Creative)" in query and "OPTIONAL MATCH" not in query:
                return [{"id": "b1", "props": {"source_ref": "video://frame/1"}, "creative_id": "c1"}]
            if "OPTIONAL MATCH (f)-[r:EVIDENCE_FOR|REFERS_TO]->(t)" in query:
                return [{
                    "creative_id": "c1",
                    "block_id": "b1",
                    "source_ref": "video://frame/1",
                    "rel_type": "EVIDENCE_FOR",
                    "target_id": "n1",
                    "target_labels": ["ImageEntity"],
                    "confidence": 0.8,
                    "method": "llm_ranking",
                    "evidence_ref": "video://frame/1",
                }]
            return []

        neo4j.run_query.side_effect = run_query_side_effect

        qdrant = MagicMock()
        qdrant.mmkg_collection_name = "mmkg_entities"
        qdrant.search = AsyncMock(return_value=[{
            "payload": {"entity_id": "n1", "creative_id": "c1"}
        }])
        qdrant.search_by_text = AsyncMock(return_value=[])

        embedder = MagicMock()
        embedder.generate_query_embedding = AsyncMock(return_value=[0.1, 0.2, 0.3])

        with patch("src.services.mmkg_retriever.get_embedding_service", return_value=embedder):
            retriever = MMKGRetriever(neo4j_client=neo4j, qdrant_client=qdrant)
            result = await retriever.retrieve_hybrid_granularity("show evidence")

        assert len(result.evidence_refs) == 1
        assert result.evidence_refs[0]["relationship"] == "EVIDENCE_FOR"


class TestContextAggregationEvidence:
    @pytest.mark.asyncio
    async def test_context_aggregator_includes_multimodal_pack(self):
        aggregator = ContextAggregator()
        local = LocalResult(
            nodes=[{"creative_id": "c1", "node_type": "ImageEntity", "node_id": "n1", "properties": {}}],
            paths=[],
            creative_ids=["c1"],
            query_used="paper_mmkg::q",
            feature_blocks=[{"id": "b1", "creative_id": "c1", "properties": {"description": "frame"}}],
            global_entities=[{"id": "g1", "creative_id": "c1", "properties": {"scene_description": "scene"}}],
            evidence_refs=[{"block_id": "b1", "target_id": "n1", "confidence": 0.8}],
        )

        ctx = await aggregator.aggregate(
            question="q",
            local_results=local,
        )

        assert len(ctx.multimodal_evidence_pack) >= 3
        assert "multimodal_evidence" in ctx.sources_used


class TestMMHybridGenerator:
    @pytest.mark.asyncio
    async def test_hybrid_generator_uses_evidence_citations(self):
        generator = MMHybridGenerator()
        generator._fallback_generator.generate = AsyncMock(return_value=GroundedAnswer(
            question="q",
            answer="base answer",
            confidence=0.55,
            citations=[{"index": 1, "source": "local_graph", "type": "local"}],
            sources_used=["local_graph"],
            grounding_score=0.5,
            is_complete=True,
            limitations=[],
        ))

        with patch.object(generator, "_safe_generate_with_media", return_value="draft"), \
             patch.object(generator, "_safe_generate", side_effect=["fused", '{"answer": "final", "limitations": []}']):
            answer, _artifacts = await generator.generate_paper_hybrid(
                question="q",
                context=AggregatedContext(question="q"),
                multimodal_context={
                    "evidence_refs": [
                        {
                            "block_id": "b1",
                            "target_id": "n1",
                            "source_ref": "video://frame/1",
                            "evidence_ref": "video://frame/1",
                        }
                    ]
                },
                media_inputs=[{"mime_type": "image/jpeg", "data": b"frame"}],
                evidence_summary="feature_blocks=1",
            )

        assert answer.answer == "final"
        assert any(c.get("source") == "video://frame/1" for c in answer.citations)
        assert answer.confidence > 0.55
