"""Creative preprocessing for paper-style MMGraphRAG indexing.

Extracts:
- text chunks (OCR/ASR-like proxy from extracted assets)
- feature blocks (keyframes and semantic visual segments)
"""

import base64
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import structlog

from src.core.config import get_settings
from src.models.asset import ExtractedAssets
from src.services.video_processor import get_video_processor

logger = structlog.get_logger()
settings = get_settings()


@dataclass
class TextChunk:
    """Text chunk used by Text2KG."""

    id: str
    text: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FeatureBlock:
    """Visual feature block used by Img2Graph."""

    id: str
    label: str
    description: str
    block_type: str
    timestamp_start: Optional[float] = None
    timestamp_end: Optional[float] = None
    image_base64: Optional[str] = None
    source_ref: Optional[str] = None
    bbox: Optional[Dict[str, float]] = None
    frame_index: Optional[int] = None
    track_id: Optional[str] = None
    modality: str = "visual"
    evidence_confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessedCreative:
    """Preprocessed bundle for downstream paper modules."""

    creative_id: str
    text_chunks: List[TextChunk] = field(default_factory=list)
    feature_blocks: List[FeatureBlock] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "creative_id": self.creative_id,
            "text_chunks": [c.__dict__ for c in self.text_chunks],
            "feature_blocks": [b.__dict__ for b in self.feature_blocks],
        }


class CreativePreprocessor:
    """Build text chunks and visual feature blocks for paper-style indexing."""

    async def preprocess(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        visual_data: Optional[bytes] = None,
        mime_type: str = "image/jpeg",
    ) -> PreprocessedCreative:
        text_chunks = self._build_text_chunks(creative_id, extracted_assets)
        if (
            visual_data
            and mime_type.startswith("video/")
            and settings.asr_enabled
        ):
            try:
                processor = get_video_processor()
                transcript_payload = await processor.extract_audio_transcript(visual_data)
                transcript_chunks = self._build_transcript_chunks(
                    creative_id=creative_id,
                    transcript_payload=transcript_payload,
                    start_index=len(text_chunks),
                )
                text_chunks.extend(transcript_chunks)
            except Exception as exc:
                logger.warning("ASR transcript extraction failed for %s: %s", creative_id, exc)

        feature_blocks = await self._build_feature_blocks(
            creative_id=creative_id,
            extracted_assets=extracted_assets,
            visual_data=visual_data,
            mime_type=mime_type,
        )

        logger.info(
            "Preprocessed creative %s: %d text chunks, %d feature blocks",
            creative_id,
            len(text_chunks),
            len(feature_blocks),
        )

        return PreprocessedCreative(
            creative_id=creative_id,
            text_chunks=text_chunks,
            feature_blocks=feature_blocks,
        )

    def _build_text_chunks(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
    ) -> List[TextChunk]:
        chunks: List[TextChunk] = []
        idx = 0

        def add_chunk(text: str, source: str, metadata: Optional[Dict[str, Any]] = None) -> None:
            nonlocal idx
            text = (text or "").strip()
            if not text:
                return
            chunks.append(TextChunk(
                id=f"chunk_{creative_id}_{idx}",
                text=text,
                source=source,
                metadata=metadata or {},
            ))
            idx += 1

        add_chunk(extracted_assets.overall_summary, "overall_summary")
        add_chunk(extracted_assets.target_audience or "", "target_audience")
        add_chunk(extracted_assets.marketing_angle or "", "marketing_angle")

        for hook in extracted_assets.hooks:
            add_chunk(hook.text_content or hook.description, "hook", {
                "hook_type": hook.hook_type,
                "timestamp_start": hook.timestamp_start,
                "timestamp_end": hook.timestamp_end,
            })

        for cta in extracted_assets.ctas:
            add_chunk(cta.text_content or cta.description, "cta", {
                "cta_type": cta.cta_type,
                "urgency_level": cta.urgency_level,
                "timestamp_start": cta.timestamp_start,
                "timestamp_end": cta.timestamp_end,
            })

        for scenario in extracted_assets.scenarios:
            add_chunk(scenario.description, "scenario", {
                "narrative_type": scenario.narrative_type,
                "setting": scenario.setting,
            })

        for emotion in extracted_assets.emotions:
            add_chunk(f"{emotion.primary_emotion}: {emotion.description}", "emotion", {
                "intensity": emotion.intensity,
            })

        for obj in extracted_assets.objects:
            obj_text = obj.description
            if obj.brand:
                obj_text = f"{obj_text}. Brand: {obj.brand}"
            add_chunk(obj_text, "object", {
                "object_type": obj.object_type,
                "brand": obj.brand,
                "color": obj.color,
            })

        for speaker in extracted_assets.speakers:
            add_chunk(speaker.description, "speaker", {
                "gender": speaker.gender,
                "role": speaker.role,
                "clothing_color": speaker.clothing_color,
            })

        return chunks

    def _build_transcript_chunks(
        self,
        creative_id: str,
        transcript_payload: Optional[Dict[str, Any]],
        start_index: int,
    ) -> List[TextChunk]:
        if not transcript_payload:
            return []

        chunks: List[TextChunk] = []
        idx = start_index

        # Segment-aware transcript chunks if available.
        for segment in transcript_payload.get("segments", []):
            text = (segment.get("text") or "").strip()
            if not text:
                continue
            chunks.append(TextChunk(
                id=f"chunk_{creative_id}_{idx}",
                text=text,
                source="transcript_segment",
                metadata={
                    "timestamp_start": segment.get("start"),
                    "timestamp_end": segment.get("end"),
                    "asr_confidence": segment.get("confidence"),
                    "asr_model": transcript_payload.get("model"),
                },
            ))
            idx += 1

        full_text = (transcript_payload.get("text") or "").strip()
        if full_text and not chunks:
            chunks.append(TextChunk(
                id=f"chunk_{creative_id}_{idx}",
                text=full_text,
                source="transcript",
                metadata={
                    "asr_model": transcript_payload.get("model"),
                    "language": transcript_payload.get("language"),
                },
            ))

        return chunks

    async def _build_feature_blocks(
        self,
        creative_id: str,
        extracted_assets: ExtractedAssets,
        visual_data: Optional[bytes],
        mime_type: str,
    ) -> List[FeatureBlock]:
        blocks: List[FeatureBlock] = []
        idx = 0

        def add_block(
            label: str,
            description: str,
            block_type: str,
            timestamp_start: Optional[float] = None,
            timestamp_end: Optional[float] = None,
            image_base64: Optional[str] = None,
            source_ref: Optional[str] = None,
            bbox: Optional[Dict[str, float]] = None,
            frame_index: Optional[int] = None,
            track_id: Optional[str] = None,
            modality: str = "visual",
            evidence_confidence: float = 1.0,
            metadata: Optional[Dict[str, Any]] = None,
        ) -> None:
            nonlocal idx
            blocks.append(FeatureBlock(
                id=f"block_{creative_id}_{idx}",
                label=label,
                description=description,
                block_type=block_type,
                timestamp_start=timestamp_start,
                timestamp_end=timestamp_end,
                image_base64=image_base64,
                source_ref=source_ref,
                bbox=bbox,
                frame_index=frame_index,
                track_id=track_id,
                modality=modality,
                evidence_confidence=evidence_confidence,
                metadata=metadata or {},
            ))
            idx += 1

        # --- Paper Step 1: YOLO segmentation-derived feature blocks ---
        if visual_data and settings.img2graph_yolo_segmentation and settings.yolo_enabled:
            yolo_blocks = await self._build_yolo_feature_blocks(
                creative_id, visual_data, mime_type, add_block,
            )
            if yolo_blocks:
                logger.info(
                    "YOLO segmentation produced %d feature blocks for %s",
                    yolo_blocks, creative_id,
                )

        # --- Asset-derived blocks (supplement) ---
        for obj_idx, obj in enumerate(extracted_assets.objects):
            add_block(
                label=obj.object_type or "object",
                description=obj.description,
                block_type="object",
                timestamp_start=obj.timestamp_start,
                timestamp_end=obj.timestamp_end,
                source_ref=f"asset://object/{obj_idx}",
                evidence_confidence=float(obj.confidence or 1.0),
                metadata={
                    "brand": obj.brand,
                    "color": obj.color,
                    "prominence": obj.prominence,
                    "position": obj.position,
                    "material": obj.material,
                },
            )
        for speaker_idx, speaker in enumerate(extracted_assets.speakers):
            add_block(
                label=speaker.role or "speaker",
                description=speaker.description,
                block_type="speaker",
                timestamp_start=speaker.timestamp_start,
                timestamp_end=speaker.timestamp_end,
                source_ref=f"asset://speaker/{speaker_idx}",
                evidence_confidence=float(speaker.confidence or 1.0),
                metadata={
                    "gender": speaker.gender,
                    "clothing_color": speaker.clothing_color,
                    "expression": speaker.expression_detail,
                    "accessories": speaker.accessories,
                },
            )

        # --- Keyframes / full image (generic visual blocks) ---
        if visual_data:
            if mime_type.startswith("video/"):
                processor = get_video_processor()
                keyframes = await processor.extract_keyframes(
                    video_data=visual_data,
                    max_frames=8,
                    min_scene_change=25.0,
                )
                for frame in keyframes:
                    add_block(
                        label=f"frame_{frame.frame_index}",
                        description="Keyframe extracted during preprocessing",
                        block_type="frame",
                        timestamp_start=frame.timestamp,
                        timestamp_end=frame.timestamp,
                        image_base64=frame.base64,
                        source_ref=f"video://frame/{frame.frame_index}",
                        frame_index=frame.frame_index,
                        modality="visual",
                        evidence_confidence=1.0,
                        metadata={"frame_index": frame.frame_index},
                    )
            elif mime_type.startswith("image/"):
                add_block(
                    label="full_image",
                    description="Full creative image block",
                    block_type="image",
                    timestamp_start=0.0,
                    timestamp_end=0.0,
                    image_base64=base64.b64encode(visual_data).decode("utf-8"),
                    source_ref="image://full",
                    modality="visual",
                    evidence_confidence=1.0,
                )

        return blocks

    async def _build_yolo_feature_blocks(
        self,
        creative_id: str,
        visual_data: bytes,
        mime_type: str,
        add_block,
    ) -> int:
        """Run YOLO detection and produce feature blocks with real crops and bboxes.

        Returns the number of YOLO-derived blocks created.
        """
        from src.services.yolo_detector import get_yolo_detector

        try:
            detector = get_yolo_detector()
        except Exception as exc:
            logger.warning("YOLO detector unavailable, skipping segmentation: %s", exc)
            return 0

        count = 0

        try:
            if mime_type.startswith("image/"):
                frame_result = detector.detect_on_image(visual_data)
                for det_idx, det in enumerate(frame_result.detections):
                    add_block(
                        label=det.class_name,
                        description=f"YOLO-detected {det.class_name} (conf={det.confidence:.2f})",
                        block_type="yolo_crop",
                        timestamp_start=0.0,
                        timestamp_end=0.0,
                        image_base64=det.crop_base64 or None,
                        source_ref=f"yolo://detection/{det.class_name}/{det_idx}",
                        bbox=det.bbox.to_dict(),
                        modality="visual",
                        evidence_confidence=det.confidence,
                        metadata={
                            "class_id": det.class_id,
                            "relative_position": det.relative_position,
                            "relative_size": det.relative_size,
                        },
                    )
                    count += 1

            elif mime_type.startswith("video/"):
                video_result = detector.analyze_video(
                    visual_data,
                    max_frames=settings.yolo_max_frames,
                )
                ranked_objects = sorted(
                    video_result.tracked_objects,
                    key=lambda o: (o.frame_count * o.avg_confidence),
                    reverse=True,
                )[:15]
                for obj in ranked_objects:
                    best = obj.best_detection
                    if not best:
                        continue
                    add_block(
                        label=obj.class_name,
                        description=(
                            f"YOLO-tracked {obj.class_name} "
                            f"(seen {obj.frame_count} frames, "
                            f"conf={obj.avg_confidence:.2f})"
                        ),
                        block_type="yolo_crop",
                        timestamp_start=obj.first_seen,
                        timestamp_end=obj.last_seen,
                        image_base64=best.crop_base64 or None,
                        source_ref=f"yolo://track/{obj.class_name}/{obj.track_id}",
                        bbox=best.bbox.to_dict(),
                        track_id=obj.track_id,
                        frame_index=best.frame_index,
                        modality="visual",
                        evidence_confidence=obj.avg_confidence,
                        metadata={
                            "class_id": best.class_id,
                            "frame_count": obj.frame_count,
                            "duration": obj.duration,
                            "relative_position": best.relative_position,
                            "relative_size": best.relative_size,
                        },
                    )
                    count += 1

        except Exception as exc:
            logger.warning("YOLO feature block extraction failed for %s: %s", creative_id, exc)

        return count


_creative_preprocessor: Optional[CreativePreprocessor] = None


def get_creative_preprocessor() -> CreativePreprocessor:
    """Get singleton creative preprocessor."""
    global _creative_preprocessor
    if _creative_preprocessor is None:
        _creative_preprocessor = CreativePreprocessor()
    return _creative_preprocessor
