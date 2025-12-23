"""Video processing service for extracting metadata and keyframes."""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import structlog

from src.services.storage import get_storage_service

logger = structlog.get_logger()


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
    
    async def extract_audio_transcript(self, video_data: bytes) -> Optional[str]:
        """
        Extract audio and transcribe it (placeholder for future implementation).
        
        This would integrate with a speech-to-text service like Whisper.
        """
        # TODO: Implement audio transcription
        logger.warning("Audio transcription not yet implemented")
        return None


# Singleton instance
_video_processor: Optional[VideoProcessor] = None


def get_video_processor() -> VideoProcessor:
    """Get the video processor singleton."""
    global _video_processor
    if _video_processor is None:
        _video_processor = VideoProcessor()
    return _video_processor

