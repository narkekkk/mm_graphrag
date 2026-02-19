"""Video processing service for extracting metadata and keyframes.

This module provides unified frame extraction for the entire pipeline:
- extract_frame_at_timestamp(): Single frame at specific time
- extract_frames_at_timestamps(): Multiple frames at specific times  
- extract_uniform_frames(): Frames at regular intervals
- extract_keyframes(): Scene-change based extraction
"""

import base64
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import cv2
import numpy as np
from openai import OpenAI
import structlog

from src.core.config import get_settings
from src.services.storage import get_storage_service

logger = structlog.get_logger()
settings = get_settings()


@dataclass
class VideoMetadata:
    """Metadata extracted from a video file."""
    duration_seconds: float
    width: int
    height: int
    fps: float
    frame_count: int
    codec: Optional[str] = None


@dataclass
class Keyframe:
    """A keyframe extracted from video."""
    timestamp: float
    frame_index: int
    image_data: bytes
    scene_change_score: float = 0.0
    
    @property
    def base64(self) -> str:
        """Get base64-encoded image data."""
        return base64.b64encode(self.image_data).decode('utf-8')
    
    @property
    def data_uri(self) -> str:
        """Get data URI for embedding in HTML."""
        return f"data:image/jpeg;base64,{self.base64}"


@dataclass
class AssetFrame:
    """Frame data linked to a specific asset/node."""
    asset_id: str
    timestamp: float
    frame_data: bytes
    frame_base64: str = field(default="", repr=False)
    
    def __post_init__(self):
        if not self.frame_base64 and self.frame_data:
            self.frame_base64 = base64.b64encode(self.frame_data).decode('utf-8')
    
    @property
    def data_uri(self) -> str:
        """Get data URI for embedding in HTML."""
        return f"data:image/jpeg;base64,{self.frame_base64}"


class VideoProcessor:
    """Service for processing video files."""
    
    def __init__(self):
        self._storage = get_storage_service()
    
    async def get_metadata(self, video_data: bytes) -> VideoMetadata:
        """
        Extract metadata from video.
        
        Args:
            video_data: Raw video bytes
            
        Returns:
            VideoMetadata with duration, dimensions, etc.
        """
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            
            if not cap.isOpened():
                raise ValueError("Could not open video file")
            
            # Extract metadata
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0
            
            # Get codec
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
            
            cap.release()
            
            return VideoMetadata(
                duration_seconds=duration,
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
                codec=codec,
            )
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    async def get_metadata_from_storage(self, file_path: str) -> VideoMetadata:
        """Get metadata for a video file in storage."""
        video_data = await self._storage.download_file(file_path)
        return await self.get_metadata(video_data)
    
    async def extract_keyframes(
        self,
        video_data: bytes,
        max_frames: int = 10,
        min_scene_change: float = 30.0,
    ) -> List[Keyframe]:
        """
        Extract keyframes from video using scene change detection.
        
        Args:
            video_data: Raw video bytes
            max_frames: Maximum number of keyframes to extract
            min_scene_change: Minimum scene change threshold
            
        Returns:
            List of Keyframe objects
        """
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            
            if not cap.isOpened():
                raise ValueError("Could not open video file")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            keyframes = []
            prev_frame = None
            frame_idx = 0
            
            # Always include first frame
            ret, first_frame = cap.read()
            if ret:
                keyframes.append(Keyframe(
                    timestamp=0.0,
                    frame_index=0,
                    image_data=self._encode_frame(first_frame),
                    scene_change_score=100.0,
                ))
                prev_frame = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
            
            # Process frames looking for scene changes
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_idx += 1
                
                # Convert to grayscale for comparison
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_frame is not None:
                    # Calculate frame difference
                    diff = cv2.absdiff(gray, prev_frame)
                    score = np.mean(diff)
                    
                    # If significant scene change, save keyframe
                    if score > min_scene_change:
                        timestamp = frame_idx / fps if fps > 0 else 0
                        keyframes.append(Keyframe(
                            timestamp=timestamp,
                            frame_index=frame_idx,
                            image_data=self._encode_frame(frame),
                            scene_change_score=score,
                        ))
                        
                        # Check if we have enough frames
                        if len(keyframes) >= max_frames:
                            break
                
                prev_frame = gray
            
            cap.release()
            
            # If we didn't get enough keyframes, sample evenly
            if len(keyframes) < max_frames // 2:
                keyframes = await self._extract_uniform_frames(
                    tmp_path, 
                    max_frames, 
                    fps, 
                    frame_count
                )
            
            logger.info(f"Extracted {len(keyframes)} keyframes from video")
            return keyframes
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    async def _extract_uniform_frames(
        self,
        video_path: str,
        num_frames: int,
        fps: float,
        total_frames: int,
    ) -> List[Keyframe]:
        """Extract frames at uniform intervals."""
        cap = cv2.VideoCapture(video_path)
        keyframes = []
        
        # Calculate frame indices to extract
        interval = max(1, total_frames // num_frames)
        
        for i in range(num_frames):
            frame_idx = i * interval
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
            ret, frame = cap.read()
            if ret:
                timestamp = frame_idx / fps if fps > 0 else 0
                keyframes.append(Keyframe(
                    timestamp=timestamp,
                    frame_index=frame_idx,
                    image_data=self._encode_frame(frame),
                    scene_change_score=0.0,
                ))
        
        cap.release()
        return keyframes
    
    def _encode_frame(self, frame: np.ndarray, quality: int = 85) -> bytes:
        """Encode a frame as JPEG bytes."""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, buffer = cv2.imencode('.jpg', frame, encode_param)
        return buffer.tobytes()
    
    async def extract_thumbnail(
        self,
        video_data: bytes,
        timestamp: float = 0.0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> bytes:
        """
        Extract a thumbnail from video at specified timestamp.
        
        Args:
            video_data: Raw video bytes
            timestamp: Time in seconds to extract frame from
            width: Target width (maintains aspect ratio if height not specified)
            height: Target height
            
        Returns:
            JPEG encoded thumbnail bytes
        """
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            # Seek to timestamp
            frame_idx = int(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                raise ValueError(f"Could not extract frame at timestamp {timestamp}")
            
            # Resize if needed
            if width or height:
                frame = self._resize_frame(frame, width, height)
            
            return self._encode_frame(frame)
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def _resize_frame(
        self,
        frame: np.ndarray,
        target_width: Optional[int],
        target_height: Optional[int],
    ) -> np.ndarray:
        """Resize frame maintaining aspect ratio."""
        h, w = frame.shape[:2]
        
        if target_width and target_height:
            return cv2.resize(frame, (target_width, target_height))
        elif target_width:
            ratio = target_width / w
            new_height = int(h * ratio)
            return cv2.resize(frame, (target_width, new_height))
        elif target_height:
            ratio = target_height / h
            new_width = int(w * ratio)
            return cv2.resize(frame, (new_width, target_height))
        
        return frame
    
    async def extract_audio_transcript(self, video_data: bytes) -> Optional[Dict[str, Any]]:
        """
        Extract audio and transcribe using OpenAI audio transcription API.

        Returns:
            Dict payload with transcript text and optional timestamped segments.
        """
        if not settings.asr_enabled:
            return None
        if not settings.openai_api_key:
            logger.info("ASR enabled but OPENAI_API_KEY is missing; skipping transcript extraction")
            return None

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as video_tmp:
            video_tmp.write(video_data)
            video_path = video_tmp.name
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_tmp:
            audio_path = audio_tmp.name

        try:
            extract_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                audio_path,
            ]
            extract_proc = subprocess.run(
                extract_cmd,
                capture_output=True,
                text=True,
                check=False,
            )
            if extract_proc.returncode != 0:
                logger.warning("Audio extraction failed: %s", extract_proc.stderr[:400])
                return None

            client = OpenAI(api_key=settings.openai_api_key)
            with open(audio_path, "rb") as audio_file:
                response = client.audio.transcriptions.create(
                    model=settings.asr_model,
                    file=audio_file,
                    response_format="verbose_json",
                )

            if hasattr(response, "model_dump"):
                payload = response.model_dump()
            elif isinstance(response, dict):
                payload = response
            else:
                payload = {"text": getattr(response, "text", "")}

            transcript = (payload.get("text") or "").strip()
            if not transcript:
                return None

            segments = []
            for segment in payload.get("segments", []) or []:
                text = (segment.get("text") or "").strip()
                if not text:
                    continue
                segments.append({
                    "start": segment.get("start"),
                    "end": segment.get("end"),
                    "text": text,
                    "confidence": segment.get("avg_logprob"),
                })

            return {
                "text": transcript,
                "segments": segments,
                "language": payload.get("language"),
                "model": settings.asr_model,
            }
        except Exception as exc:
            logger.warning("ASR transcription failed: %s", exc)
            return None
        finally:
            Path(video_path).unlink(missing_ok=True)
            Path(audio_path).unlink(missing_ok=True)
    
    # =========================================================================
    # UNIFIED FRAME EXTRACTION METHODS
    # =========================================================================
    
    def extract_frame_at_timestamp(
        self,
        video_data: bytes,
        timestamp: float,
        max_dimension: int = 1280,
        quality: int = 85,
    ) -> Optional[Keyframe]:
        """
        Extract a single frame at a specific timestamp.
        
        This is the core method used for asset-linked frame extraction.
        
        Args:
            video_data: Raw video bytes
            timestamp: Time in seconds to extract frame from
            max_dimension: Max width/height (scales if larger)
            quality: JPEG quality (1-100)
            
        Returns:
            Keyframe object or None if extraction failed
        """
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                logger.error("Could not open video for frame extraction")
                return None
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            # Clamp timestamp to valid range
            timestamp = max(0, min(timestamp, duration - 0.01))
            
            frame_idx = int(timestamp * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                logger.warning(f"Could not read frame at timestamp {timestamp}")
                return None
            
            # Resize if too large
            h, w = frame.shape[:2]
            if max(h, w) > max_dimension:
                scale = max_dimension / max(h, w)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            
            # Encode as JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            _, buffer = cv2.imencode('.jpg', frame, encode_param)
            
            return Keyframe(
                timestamp=timestamp,
                frame_index=frame_idx,
                image_data=buffer.tobytes(),
                scene_change_score=0.0,
            )
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def extract_frames_at_timestamps(
        self,
        video_data: bytes,
        timestamps: List[float],
        max_dimension: int = 1280,
        quality: int = 85,
    ) -> Dict[float, Keyframe]:
        """
        Extract frames at multiple specific timestamps.
        
        More efficient than calling extract_frame_at_timestamp multiple times
        because it keeps the video file open.
        
        Args:
            video_data: Raw video bytes
            timestamps: List of timestamps in seconds
            max_dimension: Max width/height
            quality: JPEG quality
            
        Returns:
            Dict mapping timestamp -> Keyframe
        """
        if not timestamps:
            return {}
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                logger.error("Could not open video for multi-frame extraction")
                return {}
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            results = {}
            
            # Sort timestamps for efficient seeking
            sorted_timestamps = sorted(set(timestamps))
            
            for ts in sorted_timestamps:
                # Clamp to valid range
                clamped_ts = max(0, min(ts, duration - 0.01))
                frame_idx = int(clamped_ts * fps)
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    # Resize if needed
                    h, w = frame.shape[:2]
                    if max(h, w) > max_dimension:
                        scale = max_dimension / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    
                    # Encode
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                    _, buffer = cv2.imencode('.jpg', frame, encode_param)
                    
                    results[ts] = Keyframe(
                        timestamp=clamped_ts,
                        frame_index=frame_idx,
                        image_data=buffer.tobytes(),
                        scene_change_score=0.0,
                    )
            
            cap.release()
            logger.info(f"Extracted {len(results)}/{len(timestamps)} frames at specific timestamps")
            return results
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def extract_uniform_frames(
        self,
        video_data: bytes,
        num_frames: int = 5,
        max_dimension: int = 1280,
        quality: int = 85,
        skip_first_last_percent: float = 0.05,
    ) -> List[Keyframe]:
        """
        Extract frames at uniform intervals throughout the video.
        
        This is the unified replacement for various ad-hoc extraction methods.
        
        Args:
            video_data: Raw video bytes
            num_frames: Number of frames to extract
            max_dimension: Max width/height
            quality: JPEG quality
            skip_first_last_percent: Skip this % at start/end (avoids black frames)
            
        Returns:
            List of Keyframe objects with uniform timestamps
        """
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                logger.error("Could not open video for uniform extraction")
                return []
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            if duration <= 0:
                cap.release()
                return []
            
            # Calculate extraction range (skip first/last X%)
            start_time = duration * skip_first_last_percent
            end_time = duration * (1 - skip_first_last_percent)
            usable_duration = end_time - start_time
            
            keyframes = []
            
            for i in range(num_frames):
                # Calculate timestamp for this frame
                if num_frames > 1:
                    timestamp = start_time + (usable_duration * i / (num_frames - 1))
                else:
                    timestamp = duration / 2  # Single frame = middle
                
                frame_idx = int(timestamp * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                
                ret, frame = cap.read()
                if ret:
                    # Resize if needed
                    h, w = frame.shape[:2]
                    if max(h, w) > max_dimension:
                        scale = max_dimension / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    
                    # Encode
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
                    _, buffer = cv2.imencode('.jpg', frame, encode_param)
                    
                    keyframes.append(Keyframe(
                        timestamp=round(timestamp, 2),
                        frame_index=frame_idx,
                        image_data=buffer.tobytes(),
                        scene_change_score=0.0,
                    ))
            
            cap.release()
            logger.info(f"Extracted {len(keyframes)} uniform frames from {duration:.1f}s video")
            return keyframes
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def extract_asset_frames(
        self,
        video_data: bytes,
        assets: List[Dict[str, Any]],
        max_dimension: int = 512,
        quality: int = 80,
    ) -> List[AssetFrame]:
        """
        Extract frames for each asset based on their timestamp_start.
        
        This is the key method for linking frames to assets!
        
        Args:
            video_data: Raw video bytes
            assets: List of asset dicts with 'id' and 'timestamp_start' fields
            max_dimension: Max width/height (smaller for storage)
            quality: JPEG quality
            
        Returns:
            List of AssetFrame objects linking assets to their frames
        """
        # Collect valid timestamps
        asset_timestamps = {}
        for asset in assets:
            asset_id = asset.get('id')
            ts = asset.get('timestamp_start')
            if asset_id and ts is not None:
                asset_timestamps[asset_id] = ts
        
        if not asset_timestamps:
            logger.warning("No assets with timestamp_start found")
            return []
        
        # Extract frames at those timestamps
        unique_timestamps = list(set(asset_timestamps.values()))
        timestamp_frames = self.extract_frames_at_timestamps(
            video_data, 
            unique_timestamps,
            max_dimension=max_dimension,
            quality=quality,
        )
        
        # Map back to assets
        asset_frames = []
        for asset_id, ts in asset_timestamps.items():
            keyframe = timestamp_frames.get(ts)
            if keyframe:
                asset_frames.append(AssetFrame(
                    asset_id=asset_id,
                    timestamp=ts,
                    frame_data=keyframe.image_data,
                ))
        
        logger.info(f"Extracted frames for {len(asset_frames)}/{len(assets)} assets")
        return asset_frames


# Singleton instance
_video_processor: Optional[VideoProcessor] = None


def get_video_processor() -> VideoProcessor:
    """Get the video processor singleton."""
    global _video_processor
    if _video_processor is None:
        _video_processor = VideoProcessor()
    return _video_processor


# Convenience functions for direct access
def extract_frame_at_timestamp(video_data: bytes, timestamp: float, **kwargs) -> Optional[Keyframe]:
    """Extract a single frame at specific timestamp."""
    return get_video_processor().extract_frame_at_timestamp(video_data, timestamp, **kwargs)


def extract_frames_at_timestamps(video_data: bytes, timestamps: List[float], **kwargs) -> Dict[float, Keyframe]:
    """Extract frames at multiple timestamps."""
    return get_video_processor().extract_frames_at_timestamps(video_data, timestamps, **kwargs)


def extract_uniform_frames(video_data: bytes, num_frames: int = 5, **kwargs) -> List[Keyframe]:
    """Extract uniformly spaced frames."""
    return get_video_processor().extract_uniform_frames(video_data, num_frames, **kwargs)


def extract_asset_frames(video_data: bytes, assets: List[Dict[str, Any]], **kwargs) -> List[AssetFrame]:
    """Extract frames linked to assets."""
    return get_video_processor().extract_asset_frames(video_data, assets, **kwargs)
