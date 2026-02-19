"""Vision Analyzer service using Gemini for creative analysis."""

import asyncio
import base64
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential
import structlog

from src.core.config import get_settings
from src.models.asset import ExtractedAssets
from src.models.semantic_graph import (
    SemanticGraph, UnifiedNode, GraphEdge,
    SpeakerAttributes, ObjectAttributes, LocationAttributes,
    TextAttributes, HookAttributes, CTAAttributes,
    UIElementAttributes, BrandAttributes, EmotionAttributes,
)
from src.services.storage import get_storage_service
from src.services.video_processor import get_video_processor, AssetFrame
from prompts.semantic_graph_prompt import SEMANTIC_GRAPH_PROMPT
from prompts.yolo_crop_analysis_prompt import (
    CROP_ANALYSIS_PROMPT,
    BATCH_CROP_ANALYSIS_PROMPT,
    VIDEO_YOLO_SUMMARY_PROMPT,
)

settings = get_settings()
logger = structlog.get_logger()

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
      "hair_color": "Hair color if visible (blonde|brown|black|red|gray|etc)",
      "hair_style": "Hair style description",
      "clothing_style": "casual|business|athletic|formal|trendy|uniform",
      "clothing_type": "Type of clothing: shirt|t-shirt|blouse|dress|suit|hoodie|jacket|sweater|tank_top|polo|other",
      "clothing_color": "Primary color of clothing: red|blue|green|black|white|yellow|pink|orange|purple|gray|brown|beige|other",
      "clothing_description": "Full description of what the speaker is wearing",
      "accessories": ["List of visible accessories: glasses|watch|necklace|earrings|hat|bag|etc"],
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
    """Service for analyzing creatives using Gemini vision model."""
    
    def __init__(self):
        # Create client with current API key (not cached at module level)
        api_key = settings.google_api_key
        model_name = settings.vision_model
        logger.info(f"Initializing VisionAnalyzer with model: {model_name}, API key: {api_key[:20] if api_key else 'None'}...")
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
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
        logger.info("Analyzing image with Gemini vision model")
        
        # Prepare image for Gemini
        image_part = types.Part.from_bytes(data=image_data, mime_type=mime_type)
        
        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[EXTRACTION_PROMPT, image_part],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            # Parse response
            response_text = self._extract_response_text(response)
            result = self._parse_response(response_text)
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
        use_fast_mode: bool | None = None,
    ) -> ExtractedAssets:
        """
        Analyze a video and extract marketing assets.
        
        Args:
            video_data: Raw video bytes
            mime_type: MIME type of the video
            use_fast_mode: If True, extracts keyframes and analyzes as images (much faster).
                          If False, uploads full video to Gemini (slower but more accurate for temporal analysis).
                          If None, uses settings.use_full_video_mode to determine (default).
            
        Returns:
            ExtractedAssets containing all identified elements
        """
        # Determine mode from settings if not explicitly specified
        if use_fast_mode is None:
            use_fast_mode = not settings.use_full_video_mode
        
        if use_fast_mode:
            logger.info("Analyzing video with fast keyframe extraction mode")
            return await self._analyze_video_fast(video_data)
        
        logger.info("Analyzing video with Gemini full video upload mode")
        return await self._analyze_video_full(video_data, mime_type)
    
    async def _analyze_video_fast(self, video_data: bytes) -> ExtractedAssets:
        """
        Fast video analysis using time-based frame extraction.
        
        Extracts frames at regular intervals (configured in settings.frame_extraction_interval)
        and analyzes them using the vision model.
        """
        import time
        start_time = time.time()
        
        # Extract frames at regular intervals in a thread pool (CPU-bound operation)
        loop = asyncio.get_event_loop()
        keyframes = await loop.run_in_executor(
            _thread_pool,
            self._extract_keyframes_sync,
            video_data,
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
            image_parts.append(types.Part.from_bytes(data=frame_data, mime_type="image/jpeg"))
        
        # Create a prompt that handles multiple frames
        multi_frame_prompt = self._create_multi_frame_prompt(len(keyframes), [ts for _, ts in keyframes])
        
        try:
            # Send all frames at once with the multi-frame prompt
            content = [multi_frame_prompt] + image_parts
            logger.info(f"Calling Gemini API with model: {self._model_name}, {len(image_parts)} images")
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=content,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            response_text = self._extract_response_text(response)
            result = self._parse_response(response_text)
            
            analysis_time = time.time() - analysis_start
            total_time = time.time() - start_time
            logger.info(f"Video analysis complete in {total_time:.2f}s (extraction: {extraction_time:.2f}s, analysis: {analysis_time:.2f}s)")
            logger.info(f"Extracted {self._count_assets(result)} assets from video keyframes")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to analyze video keyframes: {e}")
            raise
    
    def _extract_keyframes_sync(self, video_data: bytes) -> List[Tuple[bytes, float]]:
        """
        Synchronously extract frames from video at regular time intervals.
        
        Uses settings.frame_extraction_interval (default 0.3s) to determine
        how often to extract a frame.
        
        Returns list of (jpeg_bytes, timestamp) tuples.
        """
        frame_interval = settings.frame_extraction_interval
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            
            if not cap.isOpened():
                logger.error("Could not open video file for frame extraction")
                return []
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            if duration <= 0:
                logger.error("Could not determine video duration")
                cap.release()
                return []
            
            # Calculate number of frames to extract based on interval
            num_frames = max(1, int(duration / frame_interval))
            
            logger.info(f"Extracting {num_frames} frames from {duration:.1f}s video (interval: {frame_interval}s)")
            
            keyframes = []
            
            # Extract frames at regular time intervals
            for i in range(num_frames):
                timestamp = i * frame_interval
                frame_idx = int(timestamp * fps)
                
                # Ensure we don't go past the end
                if frame_idx >= total_frames:
                    break
                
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
                    
                    keyframes.append((buffer.tobytes(), timestamp))
            
            cap.release()
            
            logger.info(f"Successfully extracted {len(keyframes)} frames")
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
            video_file = self._client.files.upload(file=tmp_path, config={"mime_type": mime_type})
            
            # Wait for processing
            import time
            start_time = time.time()
            while video_file.state.name == "PROCESSING":
                if time.time() - start_time > 600:  # 10 min timeout
                    raise TimeoutError("Video processing timed out")
                time.sleep(5)
                video_file = self._client.files.get(name=video_file.name)
            
            if video_file.state.name == "FAILED":
                raise ValueError(f"Video processing failed: {video_file.state.name}")
            
            # Generate analysis
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[EXTRACTION_PROMPT, video_file],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            # Clean up uploaded file
            self._client.files.delete(name=video_file.name)
            
            # Parse response
            response_text = self._extract_response_text(response)
            result = self._parse_response(response_text)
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
    
    def _extract_response_text(self, response) -> str:
        """Extract text from the new google.genai response format."""
        # Try the new format first
        if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            return response.candidates[0].content.parts[0].text or ""
        # Fallback to .text attribute
        if hasattr(response, 'text') and response.text:
            return response.text
        return ""
    
    def _parse_response(self, response_text: str) -> ExtractedAssets:
        """Parse LLM response into ExtractedAssets model."""
        data = None
        try:
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            data = json.loads(text)
            
            if isinstance(data, list):
                logger.warning("API returned list instead of dict, attempting to extract first object")
                if data and isinstance(data[0], dict):
                    data = data[0]
                else:
                    merged = {}
                    for item in data:
                        if isinstance(item, dict):
                            merged.update(item)
                    data = merged if merged else {"overall_summary": "API returned unexpected list format"}
            
            return ExtractedAssets(**data)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Response text: {response_text[:500]}")
            return ExtractedAssets(
                overall_summary="Failed to parse LLM response",
            )
        except (TypeError, Exception) as e:
            logger.error(f"Failed to create ExtractedAssets: {e}")
            if data is not None:
                logger.debug(f"Data type: {type(data)}, data: {str(data)[:500]}")
            return ExtractedAssets(
                overall_summary=f"Failed to parse response: {str(e)}",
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
    
    # =========================================================================
    # SEMANTIC GRAPH EXTRACTION (Unified approach)
    # =========================================================================
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=60),
    )
    async def extract_semantic_graph(
        self,
        video_data: bytes,
        mime_type: str = "video/mp4",
    ) -> SemanticGraph:
        """
        Extract a unified semantic graph from video.
        
        This is the NEW unified approach that combines:
        - Business entities (Speaker, Object, Hook, CTA)
        - Visual structure (spatial relationships)
        - Rich attributes (clothing_color, brand, etc.)
        
        All in ONE graph structure, eliminating the legacy split.
        
        Args:
            video_data: Raw video bytes
            mime_type: Video MIME type
            
        Returns:
            SemanticGraph with nodes and edges
        """
        logger.info("Extracting semantic graph from video (unified approach)")
        
        # Upload video to Gemini
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_data)
            tmp_path = tmp.name
        
        try:
            # Upload file
            video_file = self._client.files.upload(file=tmp_path)
            
            # Wait for processing
            timeout = 600  # 10 minutes
            start_time = asyncio.get_event_loop().time()
            
            while video_file.state.name == "PROCESSING":
                if asyncio.get_event_loop().time() - start_time > timeout:
                    raise TimeoutError("Video processing timed out")
                await asyncio.sleep(2)
                video_file = self._client.files.get(name=video_file.name)
            
            if video_file.state.name != "ACTIVE":
                raise ValueError(f"Video processing failed: {video_file.state.name}")
            
            # Generate semantic graph
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_uri(file_uri=video_file.uri, mime_type=mime_type),
                            types.Part.from_text(text=SEMANTIC_GRAPH_PROMPT),
                        ],
                    )
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            # Parse response
            response_text = self._extract_response_text(response)
            graph = self._parse_semantic_graph(response_text)
            
            logger.info(f"Extracted semantic graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
            
            # Cleanup
            try:
                self._client.files.delete(name=video_file.name)
            except Exception:
                pass
            
            return graph
            
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    
    def _parse_semantic_graph(self, response_text: str) -> SemanticGraph:
        """Parse LLM response into SemanticGraph model."""
        try:
            # Clean response
            text = response_text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            data = json.loads(text)
            
            # Handle list response
            if isinstance(data, list) and data:
                data = data[0]
            
            # Parse nodes
            nodes = []
            for node_data in data.get("nodes", []):
                node = self._parse_unified_node(node_data)
                if node:
                    nodes.append(node)
            
            # Parse edges
            edges = []
            for edge_data in data.get("edges", []):
                try:
                    edge = GraphEdge(
                        source=edge_data.get("source", ""),
                        target=edge_data.get("target", ""),
                        relation=edge_data.get("relation", "APPEARS_WITH"),
                        weight=edge_data.get("weight", 1.0),
                        description=edge_data.get("description"),
                        timestamp=edge_data.get("timestamp"),
                    )
                    edges.append(edge)
                except Exception as e:
                    logger.warning(f"Failed to parse edge: {e}")
            
            return SemanticGraph(
                nodes=nodes,
                edges=edges,
                scene_type=data.get("scene_type"),
                visual_style=data.get("visual_style"),
                dominant_colors=data.get("dominant_colors", []),
                mood=data.get("mood"),
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse semantic graph JSON: {e}")
            return SemanticGraph()
        except Exception as e:
            logger.error(f"Failed to create SemanticGraph: {e}")
            return SemanticGraph()
    
    def _parse_unified_node(self, node_data: dict) -> Optional[UnifiedNode]:
        """Parse a single unified node from response data."""
        try:
            node_type = node_data.get("type", "OBJECT")
            
            # Parse type-specific attributes
            speaker_attrs = None
            object_attrs = None
            location_attrs = None
            text_attrs = None
            hook_attrs = None
            cta_attrs = None
            ui_attrs = None
            brand_attrs = None
            emotion_attrs = None
            
            if node_type == "SPEAKER" and node_data.get("speaker_attrs"):
                speaker_attrs = SpeakerAttributes(**node_data["speaker_attrs"])
            elif node_type == "OBJECT" and node_data.get("object_attrs"):
                object_attrs = ObjectAttributes(**node_data["object_attrs"])
            elif node_type == "LOCATION" and node_data.get("location_attrs"):
                location_attrs = LocationAttributes(**node_data["location_attrs"])
            elif node_type == "TEXT" and node_data.get("text_attrs"):
                text_attrs = TextAttributes(**node_data["text_attrs"])
            elif node_type == "HOOK" and node_data.get("hook_attrs"):
                hook_attrs = HookAttributes(**node_data["hook_attrs"])
            elif node_type == "CTA" and node_data.get("cta_attrs"):
                cta_attrs = CTAAttributes(**node_data["cta_attrs"])
            elif node_type == "UI_ELEMENT" and node_data.get("ui_attrs"):
                ui_attrs = UIElementAttributes(**node_data["ui_attrs"])
            elif node_type == "BRAND" and node_data.get("brand_attrs"):
                brand_attrs = BrandAttributes(**node_data["brand_attrs"])
            elif node_type == "EMOTION" and node_data.get("emotion_attrs"):
                emotion_attrs = EmotionAttributes(**node_data["emotion_attrs"])
            
            return UnifiedNode(
                id=node_data.get("id", f"node_{len(node_data)}"),
                type=node_type,
                label=node_data.get("label", "Unknown"),
                description=node_data.get("description"),
                timestamp_start=node_data.get("timestamp_start"),
                timestamp_end=node_data.get("timestamp_end"),
                confidence=node_data.get("confidence", 0.9),
                speaker_attrs=speaker_attrs,
                object_attrs=object_attrs,
                location_attrs=location_attrs,
                text_attrs=text_attrs,
                hook_attrs=hook_attrs,
                cta_attrs=cta_attrs,
                ui_attrs=ui_attrs,
                brand_attrs=brand_attrs,
                emotion_attrs=emotion_attrs,
            )
        except Exception as e:
            logger.warning(f"Failed to parse node: {e}, data: {node_data}")
            return None
    
    # =========================================================================
    # FRAME EXTRACTION FOR ASSETS
    # =========================================================================
    
    def extract_frames_for_graph(
        self,
        video_data: bytes,
        graph: SemanticGraph,
        max_dimension: int = 512,
        quality: int = 80,
    ) -> Dict[str, str]:
        """
        Extract frames for each node in the semantic graph based on timestamp_start.
        
        This is called AFTER LLM analysis to link actual video frames to nodes.
        
        Args:
            video_data: Raw video bytes
            graph: SemanticGraph with nodes that have timestamp_start
            max_dimension: Max frame dimension (smaller = less storage)
            quality: JPEG quality
            
        Returns:
            Dict mapping node_id -> base64-encoded frame
        """
        video_processor = get_video_processor()
        
        # Collect nodes with timestamps
        nodes_with_timestamps = []
        for node in graph.nodes:
            if node.timestamp_start is not None:
                nodes_with_timestamps.append({
                    'id': node.id,
                    'timestamp_start': node.timestamp_start,
                })
        
        if not nodes_with_timestamps:
            logger.info("No nodes with timestamp_start found, skipping frame extraction")
            return {}
        
        # Extract frames using unified method
        asset_frames = video_processor.extract_asset_frames(
            video_data,
            nodes_with_timestamps,
            max_dimension=max_dimension,
            quality=quality,
        )
        
        # Map node_id -> base64 frame
        node_frames = {af.asset_id: af.frame_base64 for af in asset_frames}
        
        logger.info(f"Extracted frames for {len(node_frames)}/{len(graph.nodes)} nodes")
        return node_frames
    
    async def extract_semantic_graph_with_frames(
        self,
        video_data: bytes,
        mime_type: str = "video/mp4",
        max_frame_dimension: int = 512,
    ) -> Tuple[SemanticGraph, Dict[str, str]]:
        """
        Extract semantic graph AND link frames to nodes.
        
        This is the recommended method for full extraction with frame linking.
        
        Args:
            video_data: Raw video bytes
            mime_type: Video MIME type
            max_frame_dimension: Max dimension for extracted frames
            
        Returns:
            Tuple of (SemanticGraph, Dict[node_id -> frame_base64])
        """
        # First, extract the semantic graph
        graph = await self.extract_semantic_graph(video_data, mime_type)
        
        # Then, extract frames for each node based on their timestamps
        node_frames = self.extract_frames_for_graph(
            video_data,
            graph,
            max_dimension=max_frame_dimension,
        )
        
        return graph, node_frames
    
    # =========================================================================
    # YOLO-ENHANCED ANALYSIS (detect first, then analyze per-crop)
    # =========================================================================
    
    async def analyze_video_with_yolo(
        self,
        video_data: bytes,
        mime_type: str = "video/mp4",
    ) -> Tuple[ExtractedAssets, "YOLOVideoResult"]:
        """
        YOLO-enhanced video analysis pipeline.
        
        NEW approach that:
        1. Runs YOLOv8 to detect objects/people on keyframes
        2. Crops detected regions from frames
        3. Sends each crop (+ full frame for context) to Gemini for focused analysis
        4. Tracks objects across frames to avoid duplicate analysis
        5. Aggregates per-crop LLM results into ExtractedAssets
        
        This gives much better detail per object than analyzing whole frames at once.
        
        Args:
            video_data: Raw video bytes
            mime_type: Video MIME type
            
        Returns:
            Tuple of (ExtractedAssets, YOLOVideoResult with raw detections)
        """
        import time
        from src.services.yolo_detector import get_yolo_detector, YOLOVideoResult
        
        start_time = time.time()
        
        # Step 1: Run YOLO detection + tracking
        logger.info("Starting YOLO-enhanced video analysis")
        yolo = get_yolo_detector()
        
        loop = asyncio.get_event_loop()
        yolo_result = await loop.run_in_executor(
            _thread_pool,
            lambda: yolo.analyze_video(
                video_data,
                frame_interval=settings.yolo_frame_interval,
                max_frames=settings.yolo_max_frames,
                marketing_only=settings.yolo_marketing_only,
            ),
        )
        
        yolo_time = time.time() - start_time
        logger.info(
            f"YOLO detection complete in {yolo_time:.2f}s: "
            f"{yolo_result.unique_objects} unique objects, "
            f"{yolo_result.total_detections} total detections"
        )
        
        if not yolo_result.tracked_objects:
            logger.warning("No objects detected by YOLO, falling back to standard analysis")
            assets = await self.analyze_video(video_data, mime_type, use_fast_mode=True)
            return assets, yolo_result
        
        # Step 2: Analyze each tracked object's best crop with LLM
        analysis_start = time.time()
        crop_analyses = await self._analyze_tracked_objects(yolo_result)
        
        analysis_time = time.time() - analysis_start
        logger.info(f"LLM crop analysis complete in {analysis_time:.2f}s for {len(crop_analyses)} objects")
        
        # Step 3: Generate video-level summary from all analyses
        summary_start = time.time()
        video_summary = await self._generate_yolo_video_summary(yolo_result, crop_analyses)
        summary_time = time.time() - summary_start
        
        # Step 4: Aggregate into ExtractedAssets
        assets = self._aggregate_yolo_to_assets(crop_analyses, video_summary)
        
        total_time = time.time() - start_time
        logger.info(
            f"YOLO-enhanced analysis complete in {total_time:.2f}s "
            f"(YOLO: {yolo_time:.2f}s, LLM crops: {analysis_time:.2f}s, "
            f"summary: {summary_time:.2f}s)"
        )
        
        return assets, yolo_result
    
    async def _analyze_tracked_objects(
        self,
        yolo_result: "YOLOVideoResult",
    ) -> List[Dict[str, Any]]:
        """
        Send each tracked object's best crop to Gemini for detailed analysis.
        
        Uses batch processing: sends the full frame + crop together so the LLM
        has context about WHERE the crop sits in the frame.
        """
        from src.services.yolo_detector import TrackedObject
        
        analyses = []
        
        # Group tracked objects by their best detection's frame for batch efficiency
        frame_groups: Dict[int, List["TrackedObject"]] = {}
        for obj in yolo_result.tracked_objects:
            if obj.best_detection and obj.best_detection.crop_base64:
                fidx = obj.best_detection.frame_index
                frame_groups.setdefault(fidx, []).append(obj)
        
        # Process each frame group
        for frame_idx, objects in frame_groups.items():
            # Find the frame result with the full frame image
            frame_result = None
            for fr in yolo_result.frame_results:
                if fr.frame_index == frame_idx:
                    frame_result = fr
                    break
            
            if not frame_result or not frame_result.frame_base64:
                continue
            
            # Limit crops per frame to control API costs
            objects_to_analyze = sorted(
                objects, key=lambda o: o.avg_confidence, reverse=True
            )[:settings.yolo_max_crops_per_frame]
            
            try:
                if len(objects_to_analyze) == 1:
                    # Single crop: use focused single-crop prompt
                    obj = objects_to_analyze[0]
                    result = await self._analyze_single_crop(
                        obj, frame_result.frame_base64
                    )
                    if result:
                        result["track_id"] = obj.track_id
                        result["yolo_class"] = obj.class_name
                        result["first_seen"] = obj.first_seen
                        result["last_seen"] = obj.last_seen
                        result["duration"] = obj.duration
                        result["frame_count"] = obj.frame_count
                        analyses.append(result)
                else:
                    # Multiple crops from same frame: use batch prompt
                    batch_results = await self._analyze_crop_batch(
                        objects_to_analyze, frame_result
                    )
                    for obj, result in zip(objects_to_analyze, batch_results):
                        if result:
                            result["track_id"] = obj.track_id
                            result["yolo_class"] = obj.class_name
                            result["first_seen"] = obj.first_seen
                            result["last_seen"] = obj.last_seen
                            result["duration"] = obj.duration
                            result["frame_count"] = obj.frame_count
                            analyses.append(result)
            
            except Exception as e:
                logger.warning(f"Failed to analyze crops for frame {frame_idx}: {e}")
                continue
        
        return analyses
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def _analyze_single_crop(
        self,
        tracked_obj: "TrackedObject",
        frame_base64: str,
    ) -> Optional[Dict[str, Any]]:
        """Analyze a single cropped detection with LLM."""
        det = tracked_obj.best_detection
        if not det or not det.crop_base64:
            return None
        
        prompt = CROP_ANALYSIS_PROMPT.format(
            class_name=det.class_name,
            confidence=det.confidence,
            relative_position=det.relative_position,
            relative_size=det.relative_size,
            timestamp=det.timestamp,
        )
        
        # Send full frame + crop
        content = [
            "Here is the FULL FRAME for context:",
            types.Part.from_bytes(
                data=base64.b64decode(frame_base64),
                mime_type="image/jpeg",
            ),
            "Here is the CROPPED REGION to analyze:",
            types.Part.from_bytes(
                data=base64.b64decode(det.crop_base64),
                mime_type="image/jpeg",
            ),
            prompt,
        ]
        
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=content,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        
        response_text = self._extract_response_text(response)
        return self._parse_json_safe(response_text)
    
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def _analyze_crop_batch(
        self,
        objects: List["TrackedObject"],
        frame_result: "YOLOFrameResult",
    ) -> List[Optional[Dict[str, Any]]]:
        """Analyze multiple crops from the same frame in one LLM call."""
        from src.services.yolo_detector import YOLOFrameResult
        
        # Build detection summary
        det_lines = []
        for i, obj in enumerate(objects):
            det = obj.best_detection
            if det:
                det_lines.append(
                    f"  [{i}] {det.class_name} (conf: {det.confidence:.0%}, "
                    f"pos: {det.relative_position}, size: {det.relative_size})"
                )
        
        detection_summary = "\n".join(det_lines)
        
        prompt = BATCH_CROP_ANALYSIS_PROMPT.format(
            num_crops=len(objects),
            timestamp=frame_result.timestamp,
            detection_summary=detection_summary,
        )
        
        # Build content: full frame + each crop
        content = [
            "FULL FRAME:",
            types.Part.from_bytes(
                data=base64.b64decode(frame_result.frame_base64),
                mime_type="image/jpeg",
            ),
        ]
        
        for i, obj in enumerate(objects):
            det = obj.best_detection
            if det and det.crop_base64:
                content.append(f"CROP [{i}] - {det.class_name}:")
                content.append(types.Part.from_bytes(
                    data=base64.b64decode(det.crop_base64),
                    mime_type="image/jpeg",
                ))
        
        content.append(prompt)
        
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=content,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        
        response_text = self._extract_response_text(response)
        parsed = self._parse_json_safe(response_text)
        
        if not parsed:
            return [None] * len(objects)
        
        # Extract per-element results
        elements = parsed.get("elements", [])
        results = []
        for i in range(len(objects)):
            elem = next(
                (e for e in elements if e.get("detection_index") == i),
                elements[i] if i < len(elements) else None,
            )
            if elem:
                elem["frame_analysis"] = parsed.get("frame_analysis", {})
                elem["relationships"] = [
                    r for r in parsed.get("relationships", [])
                    if r.get("source_index") == i or r.get("target_index") == i
                ]
            results.append(elem)
        
        return results
    
    async def _generate_yolo_video_summary(
        self,
        yolo_result: "YOLOVideoResult",
        crop_analyses: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate video-level summary from tracked objects + LLM crop analyses."""
        # Build tracked objects summary
        tracked_lines = []
        for obj in yolo_result.tracked_objects:
            analysis = next(
                (a for a in crop_analyses if a.get("track_id") == obj.track_id),
                None,
            )
            desc = ""
            if analysis:
                desc = analysis.get("detailed_description", analysis.get("element_type", ""))
            tracked_lines.append(
                f"  - {obj.track_id}: {obj.class_name} "
                f"(frames: {obj.frame_count}, time: {obj.first_seen:.1f}s-{obj.last_seen:.1f}s) "
                f"- {desc}"
            )
        
        # Build frame summaries
        frame_lines = []
        for fr in yolo_result.frame_results[:10]:
            classes = [d.class_name for d in fr.detections]
            frame_lines.append(
                f"  - Frame at {fr.timestamp:.1f}s: {len(fr.detections)} objects "
                f"({', '.join(set(classes))})"
            )
        
        # Calculate total duration from frame results
        duration = 0.0
        if yolo_result.frame_results:
            duration = max(fr.timestamp for fr in yolo_result.frame_results)
        
        prompt = VIDEO_YOLO_SUMMARY_PROMPT.format(
            duration=duration,
            num_tracked=len(yolo_result.tracked_objects),
            tracked_summary="\n".join(tracked_lines),
            frame_summaries="\n".join(frame_lines),
        )
        
        try:
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=[prompt],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            
            response_text = self._extract_response_text(response)
            return self._parse_json_safe(response_text) or {}
            
        except Exception as e:
            logger.warning(f"Failed to generate YOLO video summary: {e}")
            return {}
    
    def _aggregate_yolo_to_assets(
        self,
        crop_analyses: List[Dict[str, Any]],
        video_summary: Dict[str, Any],
    ) -> ExtractedAssets:
        """
        Convert per-crop LLM analyses into ExtractedAssets format.
        
        Maps YOLO detection + LLM crop analysis → hooks, speakers, objects, etc.
        """
        from src.models.asset import (
            ExtractedHook, ExtractedSpeaker, ExtractedObject,
            ExtractedScenario, ExtractedContext, ExtractedCTA, ExtractedEmotion,
        )
        
        hooks = []
        speakers = []
        objects = []
        scenarios = []
        contexts = []
        ctas = []
        emotions = []
        
        for analysis in crop_analyses:
            element_type = analysis.get("element_type", "").lower()
            yolo_class = analysis.get("yolo_class", "")
            first_seen = analysis.get("first_seen", 0.0)
            last_seen = analysis.get("last_seen")
            confidence = analysis.get("confidence", 0.9)
            desc = analysis.get("detailed_description", "")
            
            # Map person detections to Speaker
            if yolo_class == "person" or element_type == "person":
                pa = analysis.get("person_attributes", {})
                if pa and pa.get("present", True):
                    speakers.append(ExtractedSpeaker(
                        description=desc,
                        gender=pa.get("gender"),
                        age_range=pa.get("age_range"),
                        appearance=analysis.get("marketing_significance", ""),
                        role=pa.get("role_in_ad"),
                        clothing_color=pa.get("clothing_color"),
                        clothing_type=pa.get("clothing_type"),
                        clothing_description=pa.get("clothing_type", ""),
                        expression_detail=pa.get("expression"),
                        timestamp_start=first_seen,
                        timestamp_end=last_seen,
                        confidence=confidence,
                    ))
            
            # Map product/object detections to Object
            if element_type in ("product", "object", "brand_element", "prop") or (
                yolo_class not in ("person", "") and element_type != "person"
            ):
                oa = analysis.get("object_attributes", {})
                bs = analysis.get("brand_signals", {})
                va = analysis.get("visual_attributes", {})
                
                objects.append(ExtractedObject(
                    description=desc,
                    object_type=element_type or yolo_class,
                    brand=bs.get("brand_name"),
                    context=analysis.get("marketing_significance", ""),
                    color=(va.get("dominant_colors", [None])[0]
                           if va.get("dominant_colors") else None),
                    material=oa.get("material"),
                    size=oa.get("size_estimate"),
                    prominence=analysis.get("yolo_class", ""),
                    position=analysis.get("relative_position", ""),
                    timestamp_start=first_seen,
                    timestamp_end=last_seen,
                    confidence=confidence,
                ))
            
            # Map text overlays to Hooks or CTAs
            tc = analysis.get("text_content", {})
            if tc and tc.get("has_text") and tc.get("text_value"):
                text_type = tc.get("text_type", "")
                
                if text_type in ("CTA", "cta"):
                    ctas.append(ExtractedCTA(
                        description=desc,
                        text_content=tc.get("text_value"),
                        cta_type="text_overlay",
                        urgency_level="medium",
                        timestamp_start=first_seen,
                        timestamp_end=last_seen,
                        confidence=confidence,
                    ))
                elif text_type in ("headline", "subtitle", "hashtag"):
                    hooks.append(ExtractedHook(
                        description=desc,
                        hook_type="statement",
                        text_content=tc.get("text_value"),
                        timestamp_start=first_seen,
                        timestamp_end=last_seen,
                        confidence=confidence,
                    ))
        
        # Extract video-level fields from summary
        overall_summary = video_summary.get("overall_summary", "YOLO-enhanced video analysis")
        target_audience = video_summary.get("target_audience")
        marketing_angle = video_summary.get("marketing_angle")
        
        # Create scenario from narrative structure
        narrative = video_summary.get("narrative_structure", {})
        if narrative:
            scenarios.append(ExtractedScenario(
                description=(
                    f"Opening: {narrative.get('opening', 'N/A')}. "
                    f"Middle: {narrative.get('middle', 'N/A')}. "
                    f"Closing: {narrative.get('closing', 'N/A')}."
                ),
                narrative_type=marketing_angle,
                timestamp_start=0.0,
                confidence=0.85,
            ))
        
        # Create context from visual strategy
        vis = video_summary.get("visual_strategy", {})
        if vis:
            contexts.append(ExtractedContext(
                description=(
                    f"Visual style: {vis.get('composition_style', 'unknown')}. "
                    f"Complexity: {vis.get('visual_complexity', 'unknown')}."
                ),
                color_scheme=", ".join(vis.get("color_palette", [])),
                timestamp_start=0.0,
                confidence=0.8,
            ))
        
        return ExtractedAssets(
            hooks=hooks,
            speakers=speakers,
            objects=objects,
            scenarios=scenarios,
            contexts=contexts,
            ctas=ctas,
            emotions=emotions,
            overall_summary=overall_summary,
            target_audience=target_audience,
            marketing_angle=marketing_angle,
        )
    
    def _parse_json_safe(self, text: str) -> Optional[Dict[str, Any]]:
        """Safely parse JSON from LLM response."""
        try:
            text = text.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            
            data = json.loads(text)
            if isinstance(data, list) and data:
                data = data[0]
            return data
        except (json.JSONDecodeError, IndexError) as e:
            logger.warning(f"Failed to parse JSON: {e}")
            return None


# Singleton instance
_vision_analyzer: Optional[VisionAnalyzer] = None


def get_vision_analyzer() -> VisionAnalyzer:
    """Get the vision analyzer singleton."""
    global _vision_analyzer
    if _vision_analyzer is None:
        _vision_analyzer = VisionAnalyzer()
    return _vision_analyzer
