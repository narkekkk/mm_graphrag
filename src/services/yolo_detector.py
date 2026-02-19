"""YOLOv8 object detection service for pre-LLM visual analysis.

This module provides a detection layer that runs BEFORE LLM analysis:
1. Detects objects/people/text regions on video frames using YOLOv8
2. Crops detected regions with padding for context
3. Tracks objects across frames to identify unique entities
4. Feeds cropped regions to LLM for focused, per-object analysis

Pipeline: VideoProcessor → YOLODetector → VisionAnalyzer (per-crop)
"""

import base64
import hashlib
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import structlog

from src.core.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


# ============================================================================
# DATA MODELS
# ============================================================================

@dataclass
class BoundingBox:
    """Bounding box for a detected object."""
    x1: float  # top-left x (pixels)
    y1: float  # top-left y (pixels)
    x2: float  # bottom-right x (pixels)
    y2: float  # bottom-right y (pixels)
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    def iou(self, other: "BoundingBox") -> float:
        """Calculate Intersection over Union with another box."""
        xi1 = max(self.x1, other.x1)
        yi1 = max(self.y1, other.y1)
        xi2 = min(self.x2, other.x2)
        yi2 = min(self.y2, other.y2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        union_area = self.area + other.area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


@dataclass
class Detection:
    """A single object detection from YOLOv8."""
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    frame_index: int
    timestamp: float
    
    # Cropped image data (filled after cropping)
    crop_image_data: Optional[bytes] = field(default=None, repr=False)
    crop_base64: str = field(default="", repr=False)
    
    # Frame-level context
    frame_width: int = 0
    frame_height: int = 0
    
    @property
    def relative_position(self) -> str:
        """Get position description (center, top-left, etc.)."""
        if self.frame_width == 0 or self.frame_height == 0:
            return "unknown"
        
        cx, cy = self.bbox.center
        rx, ry = cx / self.frame_width, cy / self.frame_height
        
        v = "top" if ry < 0.33 else ("bottom" if ry > 0.66 else "center")
        h = "left" if rx < 0.33 else ("right" if rx > 0.66 else "center")
        
        if v == "center" and h == "center":
            return "center"
        return f"{v}-{h}"
    
    @property
    def relative_size(self) -> str:
        """Get relative size in frame."""
        if self.frame_width == 0 or self.frame_height == 0:
            return "unknown"
        
        frame_area = self.frame_width * self.frame_height
        ratio = self.bbox.area / frame_area
        
        if ratio > 0.5:
            return "dominant"
        elif ratio > 0.2:
            return "large"
        elif ratio > 0.05:
            return "medium"
        else:
            return "small"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 3),
            "bbox": self.bbox.to_dict(),
            "frame_index": self.frame_index,
            "timestamp": round(self.timestamp, 2),
            "relative_position": self.relative_position,
            "relative_size": self.relative_size,
        }


@dataclass
class TrackedObject:
    """An object tracked across multiple frames.
    
    Groups detections of the same physical object across different frames
    to avoid sending duplicate crops to the LLM.
    """
    track_id: str
    class_name: str
    detections: List[Detection] = field(default_factory=list)
    
    # Best detection (highest confidence) used for LLM analysis
    best_detection: Optional[Detection] = None
    
    # LLM analysis result (filled after analysis)
    llm_analysis: Optional[Dict[str, Any]] = None
    
    @property
    def first_seen(self) -> float:
        """Earliest timestamp this object was detected."""
        return min(d.timestamp for d in self.detections) if self.detections else 0.0
    
    @property
    def last_seen(self) -> float:
        """Latest timestamp this object was detected."""
        return max(d.timestamp for d in self.detections) if self.detections else 0.0
    
    @property
    def duration(self) -> float:
        """How long this object is visible (seconds)."""
        return self.last_seen - self.first_seen
    
    @property
    def avg_confidence(self) -> float:
        """Average detection confidence."""
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)
    
    @property
    def frame_count(self) -> int:
        """Number of frames this object appears in."""
        return len(self.detections)
    
    def select_best_detection(self) -> Detection:
        """Select the detection with the highest confidence for LLM crop."""
        if not self.detections:
            raise ValueError("No detections to select from")
        self.best_detection = max(self.detections, key=lambda d: d.confidence)
        return self.best_detection
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "first_seen": round(self.first_seen, 2),
            "last_seen": round(self.last_seen, 2),
            "duration": round(self.duration, 2),
            "frame_count": self.frame_count,
            "avg_confidence": round(self.avg_confidence, 3),
            "best_detection": self.best_detection.to_dict() if self.best_detection else None,
        }


@dataclass
class YOLOFrameResult:
    """All detections from a single frame."""
    frame_index: int
    timestamp: float
    detections: List[Detection] = field(default_factory=list)
    frame_data: Optional[bytes] = field(default=None, repr=False)
    frame_base64: str = field(default="", repr=False)
    
    @property
    def person_count(self) -> int:
        return sum(1 for d in self.detections if d.class_name == "person")
    
    @property
    def object_count(self) -> int:
        return sum(1 for d in self.detections if d.class_name != "person")


@dataclass
class YOLOVideoResult:
    """Complete YOLO analysis result for a video."""
    frame_results: List[YOLOFrameResult] = field(default_factory=list)
    tracked_objects: List[TrackedObject] = field(default_factory=list)
    
    @property
    def total_detections(self) -> int:
        return sum(len(fr.detections) for fr in self.frame_results)
    
    @property
    def unique_objects(self) -> int:
        return len(self.tracked_objects)
    
    @property
    def class_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for obj in self.tracked_objects:
            counts[obj.class_name] += 1
        return dict(counts)
    
    def get_objects_by_class(self, class_name: str) -> List[TrackedObject]:
        return [obj for obj in self.tracked_objects if obj.class_name == class_name]
    
    def to_summary(self) -> Dict[str, Any]:
        return {
            "frames_analyzed": len(self.frame_results),
            "total_detections": self.total_detections,
            "unique_objects": self.unique_objects,
            "class_counts": self.class_counts,
        }


# ============================================================================
# YOLO DETECTOR SERVICE
# ============================================================================

# Marketing-relevant COCO classes (subset of 80 COCO classes)
MARKETING_CLASSES = {
    0: "person",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    32: "sports ball",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}


class YOLODetector:
    """YOLOv8 object detection service for video frame analysis.
    
    Provides the detection step that runs BEFORE LLM analysis:
    - Detects objects on extracted keyframes
    - Crops detected regions with context padding
    - Tracks objects across frames (IoU-based)
    - Returns structured results for per-object LLM analysis
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        iou_threshold: float = 0.45,
        tracking_iou_threshold: float = 0.3,
        crop_padding: float = 0.15,
        min_crop_size: int = 64,
    ):
        self._model_name = model_name or settings.yolo_model
        self._confidence = confidence_threshold or settings.yolo_confidence
        self._iou_threshold = iou_threshold
        self._tracking_iou = tracking_iou_threshold
        self._crop_padding = crop_padding
        self._min_crop_size = min_crop_size
        self._model = None
        
    def _load_model(self):
        """Lazy-load the YOLO model."""
        if self._model is None:
            from ultralytics import YOLO
            logger.info(f"Loading YOLOv8 model: {self._model_name}")
            self._model = YOLO(self._model_name)
            logger.info("YOLOv8 model loaded successfully")
        return self._model
    
    def detect_on_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        timestamp: float = 0.0,
        classes: Optional[List[int]] = None,
    ) -> YOLOFrameResult:
        """
        Run YOLOv8 detection on a single frame.
        
        Args:
            frame: BGR numpy array (OpenCV format)
            frame_index: Index of this frame in the video
            timestamp: Timestamp in seconds
            classes: Filter to specific COCO class IDs (None = all)
            
        Returns:
            YOLOFrameResult with all detections
        """
        model = self._load_model()
        h, w = frame.shape[:2]
        
        results = model(
            frame,
            conf=self._confidence,
            iou=self._iou_threshold,
            classes=classes,
            verbose=False,
        )
        
        detections = []
        
        for result in results:
            if result.boxes is None:
                continue
            
            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = model.names.get(class_id, f"class_{class_id}")
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    frame_index=frame_index,
                    timestamp=timestamp,
                    frame_width=w,
                    frame_height=h,
                )
                detections.append(detection)
        
        return YOLOFrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            detections=detections,
        )
    
    def detect_on_frames(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        classes: Optional[List[int]] = None,
        marketing_only: bool = True,
    ) -> List[YOLOFrameResult]:
        """
        Run detection on multiple frames.
        
        Args:
            frames: List of (frame_array, frame_index, timestamp) tuples
            classes: COCO class IDs to detect (None = use marketing_only filter)
            marketing_only: If True and classes is None, only detect marketing-relevant classes
            
        Returns:
            List of YOLOFrameResult
        """
        if classes is None and marketing_only:
            classes = list(MARKETING_CLASSES.keys())
        
        results = []
        for frame, idx, ts in frames:
            frame_result = self.detect_on_frame(frame, idx, ts, classes)
            results.append(frame_result)
        
        total = sum(len(r.detections) for r in results)
        logger.info(f"YOLOv8 detected {total} objects across {len(frames)} frames")
        
        return results
    
    def detect_on_video(
        self,
        video_data: bytes,
        frame_interval: Optional[float] = None,
        max_frames: int = 30,
        classes: Optional[List[int]] = None,
        marketing_only: bool = True,
    ) -> Tuple[List[YOLOFrameResult], List[Tuple[np.ndarray, int, float]]]:
        """
        Extract frames from video and run detection.
        
        Args:
            video_data: Raw video bytes
            frame_interval: Seconds between frames (None = use settings)
            max_frames: Maximum frames to process
            classes: COCO class IDs filter
            marketing_only: Only detect marketing-relevant classes
            
        Returns:
            Tuple of (frame_results, raw_frames) where raw_frames are
            the original numpy arrays for cropping later
        """
        interval = frame_interval or settings.yolo_frame_interval
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                logger.error("Could not open video for YOLO detection")
                return [], []
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            num_frames = min(max_frames, max(1, int(duration / interval)))
            
            logger.info(
                f"YOLO: extracting {num_frames} frames from {duration:.1f}s video "
                f"(interval: {interval}s)"
            )
            
            raw_frames = []
            
            for i in range(num_frames):
                timestamp = i * interval
                frame_idx = int(timestamp * fps)
                
                if frame_idx >= total_frames:
                    break
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    raw_frames.append((frame, frame_idx, timestamp))
            
            cap.release()
            
            frame_results = self.detect_on_frames(raw_frames, classes, marketing_only)
            
            return frame_results, raw_frames
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def crop_detection(
        self,
        frame: np.ndarray,
        detection: Detection,
        padding: Optional[float] = None,
        quality: int = 90,
    ) -> bytes:
        """
        Crop a detected region from frame with padding for context.
        
        Args:
            frame: Original frame (BGR numpy array)
            detection: Detection with bounding box
            padding: Padding ratio (0.15 = 15% extra on each side)
            quality: JPEG quality for the crop
            
        Returns:
            JPEG-encoded bytes of the cropped region
        """
        pad = padding if padding is not None else self._crop_padding
        h, w = frame.shape[:2]
        
        bbox = detection.bbox
        pad_w = bbox.width * pad
        pad_h = bbox.height * pad
        
        # Apply padding with bounds checking
        x1 = max(0, int(bbox.x1 - pad_w))
        y1 = max(0, int(bbox.y1 - pad_h))
        x2 = min(w, int(bbox.x2 + pad_w))
        y2 = min(h, int(bbox.y2 + pad_h))
        
        # Ensure minimum crop size
        if (x2 - x1) < self._min_crop_size or (y2 - y1) < self._min_crop_size:
            cx, cy = int(bbox.center[0]), int(bbox.center[1])
            half = self._min_crop_size // 2
            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x2 = min(w, cx + half)
            y2 = min(h, cy + half)
        
        crop = frame[y1:y2, x1:x2]
        
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, buffer = cv2.imencode('.jpg', crop, encode_param)
        
        return buffer.tobytes()
    
    def crop_all_detections(
        self,
        frame_results: List[YOLOFrameResult],
        raw_frames: List[Tuple[np.ndarray, int, float]],
        quality: int = 90,
    ) -> None:
        """
        Crop all detections from their source frames.
        
        Modifies detections in-place, filling crop_image_data and crop_base64.
        
        Args:
            frame_results: Detection results per frame
            raw_frames: Original frames as (numpy_array, frame_index, timestamp)
            quality: JPEG quality
        """
        frame_map = {idx: frame for frame, idx, _ in raw_frames}
        
        cropped = 0
        for frame_result in frame_results:
            frame = frame_map.get(frame_result.frame_index)
            if frame is None:
                continue
            
            for detection in frame_result.detections:
                crop_bytes = self.crop_detection(frame, detection, quality=quality)
                detection.crop_image_data = crop_bytes
                detection.crop_base64 = base64.b64encode(crop_bytes).decode('utf-8')
                cropped += 1
        
        logger.info(f"Cropped {cropped} detection regions")
    
    def track_objects(
        self,
        frame_results: List[YOLOFrameResult],
    ) -> List[TrackedObject]:
        """
        Track objects across frames using IoU-based matching.
        
        Groups detections of the same physical object across frames.
        Selects the best (highest confidence) detection per tracked object
        for LLM analysis.
        
        Args:
            frame_results: Detection results per frame (chronological order)
            
        Returns:
            List of TrackedObject, each containing detections from multiple frames
        """
        tracked: List[TrackedObject] = []
        next_track_id = 0
        
        for frame_result in frame_results:
            unmatched_detections = list(frame_result.detections)
            matched_tracks = set()
            
            # Try to match each detection to existing tracks
            matches: List[Tuple[int, int, float]] = []
            
            for det_idx, detection in enumerate(unmatched_detections):
                for track_idx, track in enumerate(tracked):
                    if track_idx in matched_tracks:
                        continue
                    if track.class_name != detection.class_name:
                        continue
                    
                    # Compare with the last detection in the track
                    last_det = track.detections[-1]
                    iou = detection.bbox.iou(last_det.bbox)
                    
                    if iou >= self._tracking_iou:
                        matches.append((det_idx, track_idx, iou))
            
            # Sort by IoU descending and greedily assign
            matches.sort(key=lambda x: x[2], reverse=True)
            matched_det_indices = set()
            
            for det_idx, track_idx, _ in matches:
                if det_idx in matched_det_indices or track_idx in matched_tracks:
                    continue
                tracked[track_idx].detections.append(unmatched_detections[det_idx])
                matched_det_indices.add(det_idx)
                matched_tracks.add(track_idx)
            
            # Create new tracks for unmatched detections
            for det_idx, detection in enumerate(unmatched_detections):
                if det_idx not in matched_det_indices:
                    track = TrackedObject(
                        track_id=f"track_{next_track_id}",
                        class_name=detection.class_name,
                        detections=[detection],
                    )
                    tracked.append(track)
                    next_track_id += 1
        
        # Select best detection for each track
        for track in tracked:
            track.select_best_detection()
        
        logger.info(
            f"Tracked {len(tracked)} unique objects across "
            f"{len(frame_results)} frames"
        )
        
        return tracked
    
    def detect_on_image(
        self,
        image_data: bytes,
        classes: Optional[List[int]] = None,
        marketing_only: bool = True,
        quality: int = 90,
    ) -> YOLOFrameResult:
        """
        Run YOLOv8 detection on a single image and crop all detections.

        Used by Img2Graph Step 1 (paper-style segmentation) to produce
        feature blocks with real bounding boxes and crops.

        Args:
            image_data: Raw image bytes (JPEG/PNG)
            classes: COCO class IDs to detect (None = use marketing_only filter)
            marketing_only: Only detect marketing-relevant classes
            quality: JPEG quality for crops

        Returns:
            YOLOFrameResult with detections including crop_base64
        """
        if classes is None and marketing_only:
            classes = list(MARKETING_CLASSES.keys())

        arr = np.frombuffer(image_data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            logger.warning("Could not decode image for YOLO detection")
            return YOLOFrameResult(frame_index=0, timestamp=0.0)

        frame_result = self.detect_on_frame(frame, frame_index=0, timestamp=0.0, classes=classes)

        for detection in frame_result.detections:
            crop_bytes = self.crop_detection(frame, detection, quality=quality)
            detection.crop_image_data = crop_bytes
            detection.crop_base64 = base64.b64encode(crop_bytes).decode("utf-8")

        logger.info(f"YOLO image detection: {len(frame_result.detections)} objects found")
        return frame_result

    def analyze_video(
        self,
        video_data: bytes,
        frame_interval: Optional[float] = None,
        max_frames: int = 30,
        marketing_only: bool = True,
    ) -> YOLOVideoResult:
        """
        Full YOLO analysis pipeline for a video.
        
        Steps:
        1. Extract frames at regular intervals
        2. Run YOLOv8 detection on each frame
        3. Crop all detected regions
        4. Track objects across frames
        5. Return structured result ready for LLM analysis
        
        Args:
            video_data: Raw video bytes
            frame_interval: Seconds between frames
            max_frames: Maximum frames to analyze
            marketing_only: Only detect marketing-relevant COCO classes
            
        Returns:
            YOLOVideoResult with frame detections and tracked objects
        """
        # Step 1-2: Extract frames and detect
        frame_results, raw_frames = self.detect_on_video(
            video_data,
            frame_interval=frame_interval,
            max_frames=max_frames,
            marketing_only=marketing_only,
        )
        
        if not frame_results:
            return YOLOVideoResult()
        
        # Step 3: Crop all detections
        self.crop_all_detections(frame_results, raw_frames)
        
        # Step 4: Track objects across frames
        tracked_objects = self.track_objects(frame_results)
        
        # Encode full frames as base64 for context
        for frame_result in frame_results:
            for frame_arr, idx, _ in raw_frames:
                if idx == frame_result.frame_index:
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                    _, buffer = cv2.imencode('.jpg', frame_arr, encode_param)
                    frame_result.frame_data = buffer.tobytes()
                    frame_result.frame_base64 = base64.b64encode(
                        frame_result.frame_data
                    ).decode('utf-8')
                    break
        
        result = YOLOVideoResult(
            frame_results=frame_results,
            tracked_objects=tracked_objects,
        )
        
        logger.info(
            f"YOLO video analysis complete: {result.to_summary()}"
        )
        
        return result


# ============================================================================
# SINGLETON
# ============================================================================

_yolo_detector: Optional[YOLODetector] = None


def get_yolo_detector() -> YOLODetector:
    """Get the YOLO detector singleton."""
    global _yolo_detector
    if _yolo_detector is None:
        _yolo_detector = YOLODetector()
    return _yolo_detector
