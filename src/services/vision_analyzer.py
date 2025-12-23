"""Vision Analyzer service using Gemini 3 Pro for creative analysis."""

import asyncio
import base64
import json
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import google.generativeai as genai
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.models.asset import ExtractedAssets
from src.services.storage import get_storage_service

settings = get_settings()
logger = structlog.get_logger()

# Configure Gemini
genai.configure(api_key=settings.google_api_key)

# Thread pool for CPU-bound operations
_thread_pool = ThreadPoolExecutor(max_workers=4)


EXTRACTION_PROMPT = """You are an expert marketing analyst specializing in advertising creative analysis. 
Analyze this creative (video or image) and extract all relevant marketing elements.

For each element, provide detailed descriptions that capture:
1. What is shown/said
2. How it's presented (style, tone, execution)
3. Why it might be effective for marketing

Return your analysis as a JSON object with the following structure:

{
  "hooks": [
    {
      "description": "Detailed description of the hook",
      "hook_type": "question|statement|shock|curiosity|problem|benefit|social_proof|urgency",
      "text_content": "Actual text if spoken or shown",
      "timestamp_start": 0.0,
      "timestamp_end": 3.0,
      "confidence": 0.95
    }
  ],
  "speakers": [
    {
      "description": "Description of the speaker/actor",
      "gender": "male|female|other",
      "age_range": "18-25|25-35|35-45|45-55|55+",
      "appearance": "Notable appearance details",
      "role": "presenter|user|expert|influencer|celebrity",
      "perceived_ethnicity": "Perceived ethnic background if clearly visible",
      "skin_tone": "light|medium|tan|dark",
      "body_type": "slim|athletic|average|curvy|plus_size",
      "hair_color": "Hair color if visible",
      "hair_style": "Hair style description",
      "clothing_style": "casual|business|athletic|formal|trendy|uniform",
      "accessories": ["List of visible accessories"],
      "expression_detail": "Detailed facial expression beyond basic emotion",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9
    }
  ],
  "objects": [
    {
      "description": "Description of the object",
      "object_type": "product|prop|background_element|text_overlay|graphic",
      "category": "smartphone|laptop|cosmetics|food|beverage|clothing|furniture|vehicle|electronics|beauty|health|sports|other",
      "brand": "Brand name if identifiable",
      "product_line": "Product line or series if identifiable",
      "product_model": "Specific model if identifiable",
      "color": "Primary color of the object",
      "material": "Material if identifiable (plastic|metal|glass|wood|fabric|leather|other)",
      "size_in_frame": "small|medium|large|full_screen",
      "context": "How the object is used or shown",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.85
    }
  ],
  "scenarios": [
    {
      "description": "Description of the scenario/storyline",
      "setting": "Where the scenario takes place",
      "narrative_type": "testimonial|demonstration|story|comparison|tutorial|lifestyle",
      "problem_solution": "Problem-solution structure if present",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9
    }
  ],
  "contexts": [
    {
      "description": "Description of the visual context/setting",
      "location_type": "indoor|outdoor|studio|home|office|nature|urban",
      "mood": "Overall mood/atmosphere",
      "lighting": "natural|studio|dramatic|soft|bright",
      "color_scheme": "Dominant colors and style",
      "dominant_colors": ["List of 2-5 dominant colors as named colors or HEX codes"],
      "camera_angle": "close_up|medium|wide|aerial|low_angle|high_angle|dutch_angle",
      "camera_movement": "static|pan|zoom|tracking|dolly|handheld|crane",
      "visual_style": "minimal|busy|professional|casual|dramatic|playful|luxury|rustic",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9
    }
  ],
  "ctas": [
    {
      "description": "Description of the call-to-action",
      "text_content": "Actual CTA text",
      "cta_type": "button|verbal|text_overlay|end_card",
      "urgency_level": "low|medium|high",
      "timestamp_start": null,
      "timestamp_end": null,
      "confidence": 0.95
    }
  ],
  "emotions": [
    {
      "description": "Description of the emotional appeal",
      "primary_emotion": "joy|fear|surprise|anger|sadness|trust|anticipation|disgust",
      "secondary_emotions": ["curiosity", "excitement"],
      "intensity": "low|medium|high",
      "target_feeling": "What the viewer should feel",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.85
    }
  ],
  "overall_summary": "Brief 2-3 sentence summary of the entire creative",
  "target_audience": "Inferred target audience based on creative elements",
  "marketing_angle": "Main marketing approach (e.g., 'problem-solution', 'social proof', 'FOMO')"
}

Important guidelines:
- Be thorough but precise in descriptions
- Include timestamps for video content (use 0.0 for images)
- Set confidence scores based on how certain you are about each element
- Focus on marketing-relevant details
- Identify patterns that could be useful for competitive analysis
- If something is not present or unclear, omit it rather than guessing

Return ONLY the JSON object, no additional text."""


class VisionAnalyzer:
    """Service for analyzing creatives using Gemini 3 Pro."""
    
    def __init__(self):
        self._model = genai.GenerativeModel(settings.vision_model)
        self._storage = get_storage_service()
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    async def analyze_image(self, image_data: bytes, mime_type: str = "image/jpeg") -> ExtractedAssets:
        """
        Analyze an image and extract marketing assets.
        
        Args:
            image_data: Raw image bytes
            mime_type: MIME type of the image
            
        Returns:
            ExtractedAssets containing all identified elements
        """
        logger.info("Analyzing image with Gemini 3 Pro")
        
        # Prepare image for Gemini
        image_part = {
            "mime_type": mime_type,
            "data": base64.b64encode(image_data).decode("utf-8"),
        }
        
        try:
            response = self._model.generate_content(
                [EXTRACTION_PROMPT, image_part],
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            # Parse response
            result = self._parse_response(response.text)
            logger.info(f"Extracted {self._count_assets(result)} assets from image")
            return result
            
        except Exception as e:
            logger.error(f"Failed to analyze image: {e}")
            raise
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    async def analyze_video(
        self, 
        video_data: bytes, 
        mime_type: str = "video/mp4",
        use_fast_mode: bool = True,
    ) -> ExtractedAssets:
        """
        Analyze a video and extract marketing assets.
        
        Args:
            video_data: Raw video bytes
            mime_type: MIME type of the video
            use_fast_mode: If True, extracts keyframes and analyzes as images (much faster).
                          If False, uploads full video to Gemini (slower but more accurate for temporal analysis).
            
        Returns:
            ExtractedAssets containing all identified elements
        """
        if use_fast_mode:
            logger.info("Analyzing video with fast keyframe extraction mode")
            return await self._analyze_video_fast(video_data)
        
        logger.info("Analyzing video with Gemini full video upload mode")
        return await self._analyze_video_full(video_data, mime_type)
    
    async def _analyze_video_fast(self, video_data: bytes, max_keyframes: int = 8) -> ExtractedAssets:
        """
        Fast video analysis using keyframe extraction.
        
        Extracts key frames locally using OpenCV and analyzes them as images.
        Much faster than uploading full video to Gemini.
        """
        import time
        start_time = time.time()
        
        # Extract keyframes in a thread pool (CPU-bound operation)
        loop = asyncio.get_event_loop()
        keyframes = await loop.run_in_executor(
            _thread_pool,
            self._extract_keyframes_sync,
            video_data,
            max_keyframes,
        )
        
        extraction_time = time.time() - start_time
        logger.info(f"Extracted {len(keyframes)} keyframes in {extraction_time:.2f}s")
        
        if not keyframes:
            logger.warning("No keyframes extracted, returning empty result")
            return ExtractedAssets(overall_summary="Failed to extract keyframes from video")
        
        # Analyze keyframes in parallel
        analysis_start = time.time()
        
        # Prepare all images for batch-style analysis
        image_parts = []
        for i, (frame_data, timestamp) in enumerate(keyframes):
            image_parts.append({
                "mime_type": "image/jpeg",
                "data": base64.b64encode(frame_data).decode("utf-8"),
            })
        
        # Create a prompt that handles multiple frames
        multi_frame_prompt = self._create_multi_frame_prompt(len(keyframes), [ts for _, ts in keyframes])
        
        try:
            # Send all frames at once with the multi-frame prompt
            content = [multi_frame_prompt] + image_parts
            response = self._model.generate_content(
                content,
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            result = self._parse_response(response.text)
            
            analysis_time = time.time() - analysis_start
            total_time = time.time() - start_time
            logger.info(f"Video analysis complete in {total_time:.2f}s (extraction: {extraction_time:.2f}s, analysis: {analysis_time:.2f}s)")
            logger.info(f"Extracted {self._count_assets(result)} assets from video keyframes")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to analyze video keyframes: {e}")
            raise
    
    def _extract_keyframes_sync(self, video_data: bytes, max_frames: int = 8) -> List[Tuple[bytes, float]]:
        """
        Synchronously extract keyframes from video using scene change detection.
        
        Returns list of (jpeg_bytes, timestamp) tuples.
        """
        # Save to temp file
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
            duration = total_frames / fps if fps > 0 else 0
            
            keyframes = []
            prev_frame = None
            scene_changes = []
            
            # First pass: detect scene changes
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_frame is not None:
                    diff = cv2.absdiff(gray, prev_frame)
                    score = np.mean(diff)
                    if score > 25:  # Scene change threshold
                        timestamp = frame_idx / fps if fps > 0 else 0
                        scene_changes.append((frame_idx, score, timestamp))
                
                prev_frame = gray
                frame_idx += 1
            
            # Select frames: always include first and last, plus top scene changes
            selected_frames = set()
            
            # First frame
            selected_frames.add(0)
            
            # Last frame (or near-last)
            if total_frames > 1:
                selected_frames.add(max(0, total_frames - 2))
            
            # Sort scene changes by score and add top ones
            scene_changes.sort(key=lambda x: x[1], reverse=True)
            for frame_idx, score, ts in scene_changes[:max_frames - 2]:
                selected_frames.add(frame_idx)
            
            # If we don't have enough, sample uniformly
            if len(selected_frames) < max_frames:
                interval = max(1, total_frames // max_frames)
                for i in range(max_frames):
                    frame_idx = min(i * interval, total_frames - 1)
                    selected_frames.add(frame_idx)
            
            # Extract selected frames
            selected_list = sorted(list(selected_frames))[:max_frames]
            
            for frame_idx in selected_list:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # Resize if too large (saves API bandwidth)
                    h, w = frame.shape[:2]
                    max_dim = 1280
                    if max(h, w) > max_dim:
                        scale = max_dim / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                    
                    # Encode as JPEG
                    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                    _, buffer = cv2.imencode('.jpg', frame, encode_param)
                    
                    timestamp = frame_idx / fps if fps > 0 else 0
                    keyframes.append((buffer.tobytes(), timestamp))
            
            cap.release()
            return keyframes
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def _create_multi_frame_prompt(self, num_frames: int, timestamps: List[float]) -> str:
        """Create a prompt for analyzing multiple video frames at once."""
        timestamp_str = ", ".join([f"{ts:.1f}s" for ts in timestamps])
        
        return f"""You are an expert marketing analyst specializing in advertising creative analysis.
You are analyzing {num_frames} key frames extracted from a video advertisement at timestamps: {timestamp_str}.

Analyze these frames TOGETHER to understand the complete video narrative and extract all relevant marketing elements.
Consider how the story progresses across frames and identify patterns.

For each element, provide detailed descriptions that capture:
1. What is shown/said
2. How it's presented (style, tone, execution)
3. Why it might be effective for marketing

Return your analysis as a JSON object with the following structure:

{{
  "hooks": [
    {{
      "description": "Detailed description of the hook",
      "hook_type": "question|statement|shock|curiosity|problem|benefit|social_proof|urgency",
      "text_content": "Actual text if spoken or shown",
      "timestamp_start": 0.0,
      "timestamp_end": 3.0,
      "confidence": 0.95
    }}
  ],
  "speakers": [
    {{
      "description": "Description of the speaker/actor",
      "gender": "male|female|other",
      "age_range": "18-25|25-35|35-45|45-55|55+",
      "appearance": "Notable appearance details",
      "role": "presenter|user|expert|influencer|celebrity",
      "perceived_ethnicity": "Perceived ethnic background if clearly visible",
      "skin_tone": "light|medium|tan|dark",
      "body_type": "slim|athletic|average|curvy|plus_size",
      "hair_color": "Hair color if visible",
      "hair_style": "Hair style description",
      "clothing_style": "casual|business|athletic|formal|trendy|uniform",
      "accessories": ["List of visible accessories"],
      "expression_detail": "Detailed facial expression beyond basic emotion",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9
    }}
  ],
  "objects": [
    {{
      "description": "Description of the object",
      "object_type": "product|prop|background_element|text_overlay|graphic",
      "category": "smartphone|laptop|cosmetics|food|beverage|clothing|furniture|vehicle|electronics|beauty|health|sports|other",
      "brand": "Brand name if identifiable",
      "product_line": "Product line or series if identifiable",
      "product_model": "Specific model if identifiable",
      "color": "Primary color of the object",
      "material": "Material if identifiable (plastic|metal|glass|wood|fabric|leather|other)",
      "size_in_frame": "small|medium|large|full_screen",
      "context": "How the object is used or shown",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.85
    }}
  ],
  "scenarios": [
    {{
      "description": "Description of the scenario/storyline",
      "setting": "Where the scenario takes place",
      "narrative_type": "testimonial|demonstration|story|comparison|tutorial|lifestyle",
      "problem_solution": "Problem-solution structure if present",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9
    }}
  ],
  "contexts": [
    {{
      "description": "Description of the visual context/setting",
      "location_type": "indoor|outdoor|studio|home|office|nature|urban",
      "mood": "Overall mood/atmosphere",
      "lighting": "natural|studio|dramatic|soft|bright",
      "color_scheme": "Dominant colors and style",
      "dominant_colors": ["List of 2-5 dominant colors as named colors or HEX codes"],
      "camera_angle": "close_up|medium|wide|aerial|low_angle|high_angle|dutch_angle",
      "camera_movement": "static|pan|zoom|tracking|dolly|handheld|crane",
      "visual_style": "minimal|busy|professional|casual|dramatic|playful|luxury|rustic",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9
    }}
  ],
  "ctas": [
    {{
      "description": "Description of the call-to-action",
      "text_content": "Actual CTA text",
      "cta_type": "button|verbal|text_overlay|end_card",
      "urgency_level": "low|medium|high",
      "timestamp_start": null,
      "timestamp_end": null,
      "confidence": 0.95
    }}
  ],
  "emotions": [
    {{
      "description": "Description of the emotional appeal",
      "primary_emotion": "joy|fear|surprise|anger|sadness|trust|anticipation|disgust",
      "secondary_emotions": ["curiosity", "excitement"],
      "intensity": "low|medium|high",
      "target_feeling": "What the viewer should feel",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.85
    }}
  ],
  "overall_summary": "Brief 2-3 sentence summary of the entire video creative based on all frames",
  "target_audience": "Inferred target audience based on creative elements",
  "marketing_angle": "Main marketing approach (e.g., 'problem-solution', 'social proof', 'FOMO')"
}}

Important guidelines:
- Analyze ALL frames together to understand the complete narrative
- Use approximate timestamps based on the frame positions provided
- Be thorough but precise in descriptions
- Set confidence scores based on how certain you are about each element
- Focus on marketing-relevant details
- Identify patterns that could be useful for competitive analysis
- If something is not present or unclear, omit it rather than guessing

Return ONLY the JSON object, no additional text."""

    async def _analyze_video_full(self, video_data: bytes, mime_type: str = "video/mp4") -> ExtractedAssets:
        """
        Full video analysis by uploading to Gemini.
        
        This is slower but provides better temporal accuracy for long videos.
        """
        # Save video to temp file for Gemini upload
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            # Upload video to Gemini
            video_file = genai.upload_file(tmp_path, mime_type=mime_type)
            
            # Wait for processing
            import time
            start_time = time.time()
            while video_file.state.name == "PROCESSING":
                if time.time() - start_time > 600:  # 10 min timeout
                    raise TimeoutError("Video processing timed out")
                time.sleep(5)
                video_file = genai.get_file(video_file.name)
            
            if video_file.state.name == "FAILED":
                raise ValueError(f"Video processing failed: {video_file.state.name}")
            
            # Generate analysis
            response = self._model.generate_content(
                [EXTRACTION_PROMPT, video_file],
                generation_config=genai.GenerationConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            # Clean up uploaded file
            genai.delete_file(video_file.name)
            
            # Parse response
            result = self._parse_response(response.text)
            logger.info(f"Extracted {self._count_assets(result)} assets from video")
            return result
            
        except Exception as e:
            logger.error(f"Failed to analyze video: {e}")
            raise
        finally:
            # Clean up temp file
            Path(tmp_path).unlink(missing_ok=True)
    
    async def analyze_from_storage(
        self, 
        file_path: str, 
        media_type: str,
    ) -> ExtractedAssets:
        """
        Analyze a file from S3/MinIO storage.
        
        Args:
            file_path: Path to the file in storage
            media_type: "video" or "image"
            
        Returns:
            ExtractedAssets containing all identified elements
        """
        # Download file from storage
        file_data = await self._storage.download_file(file_path)
        
        # Determine MIME type
        ext = Path(file_path).suffix.lower()
        mime_types = {
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".webm": "video/webm",
            ".mkv": "video/x-matroska",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }
        mime_type = mime_types.get(ext, "application/octet-stream")
        
        # Analyze based on media type
        if media_type == "video":
            return await self.analyze_video(file_data, mime_type)
        else:
            return await self.analyze_image(file_data, mime_type)
    
    def _parse_response(self, response_text: str) -> ExtractedAssets:
        """Parse LLM response into ExtractedAssets model."""
        try:
            # Clean response if needed
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            data = json.loads(text)
            return ExtractedAssets(**data)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Response text: {response_text[:500]}")
            # Return empty result on parse failure
            return ExtractedAssets(
                overall_summary="Failed to parse LLM response",
            )
    
    def _count_assets(self, assets: ExtractedAssets) -> int:
        """Count total number of assets extracted."""
        return (
            len(assets.hooks) +
            len(assets.speakers) +
            len(assets.objects) +
            len(assets.scenarios) +
            len(assets.contexts) +
            len(assets.ctas) +
            len(assets.emotions)
        )


# Singleton instance
_vision_analyzer: Optional[VisionAnalyzer] = None


def get_vision_analyzer() -> VisionAnalyzer:
    """Get the vision analyzer singleton."""
    global _vision_analyzer
    if _vision_analyzer is None:
        _vision_analyzer = VisionAnalyzer()
    return _vision_analyzer

