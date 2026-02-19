"""Prompt templates for analyzing YOLO-detected and cropped regions.

These prompts are used when the YOLO pre-detection step has already identified
and cropped specific regions from video frames. The LLM then analyzes each
cropped region in detail, with knowledge of its detection context.
"""

# Prompt for analyzing a single cropped detection
CROP_ANALYSIS_PROMPT = """You are an expert marketing analyst. You are analyzing a CROPPED REGION from a video advertisement frame.

## Detection Context
- Detected as: {class_name} (confidence: {confidence:.0%})
- Position in frame: {relative_position}
- Relative size: {relative_size}
- Timestamp: {timestamp:.1f}s

## Your Task
Analyze this cropped region in detail for marketing insights. Focus on what makes this specific element significant for the advertisement.

Return a JSON object:
{{
  "element_type": "person|product|object|text_overlay|graphic|brand_element|prop|background",
  "detailed_description": "Rich, detailed description of what you see",
  
  "marketing_role": "main_subject|supporting_element|brand_identifier|social_proof|backdrop|prop",
  "marketing_significance": "Why this element matters for the ad's message",
  
  "visual_attributes": {{
    "dominant_colors": ["list of main colors"],
    "style": "minimal|busy|professional|casual|dramatic|playful|luxury|rustic",
    "condition": "new|used|vintage|pristine",
    "lighting_on_element": "well_lit|shadowed|highlighted|backlit"
  }},
  
  "brand_signals": {{
    "brand_name": "brand if identifiable, null otherwise",
    "logo_visible": true/false,
    "product_name": "specific product name if identifiable",
    "brand_colors_present": true/false
  }},
  
  "person_attributes": {{
    "present": true/false,
    "gender": "male|female|other|null",
    "age_range": "18-25|25-35|35-45|45-55|55+|null",
    "expression": "description of facial expression",
    "clothing_color": "primary clothing color",
    "clothing_type": "what they're wearing",
    "role_in_ad": "presenter|user|model|expert|testimonial|bystander",
    "action": "what the person is doing"
  }},
  
  "object_attributes": {{
    "category": "electronics|cosmetics|food|beverage|clothing|furniture|vehicle|sports|health|beauty|home|other",
    "material": "plastic|metal|glass|wood|fabric|leather|paper|other",
    "size_estimate": "small|medium|large",
    "is_product": true/false,
    "is_prop": true/false
  }},
  
  "text_content": {{
    "has_text": true/false,
    "text_value": "exact text if readable, null otherwise",
    "text_type": "headline|subtitle|CTA|price|disclaimer|brand_name|hashtag|null",
    "font_style": "bold|regular|italic|handwritten|null"
  }},
  
  "confidence": 0.95
}}

Important:
- Only populate sections relevant to what you see (e.g. person_attributes only if a person is visible)
- Set irrelevant fields to null
- Be precise about colors, brands, and text
- Focus on marketing-relevant details

Return ONLY the JSON object."""


# Prompt for analyzing multiple crops in batch context
BATCH_CROP_ANALYSIS_PROMPT = """You are an expert marketing analyst. You are analyzing {num_crops} CROPPED REGIONS detected from a single frame of a video advertisement at timestamp {timestamp:.1f}s.

The full frame is shown first, followed by {num_crops} cropped regions. Each crop has been detected by an object detection model.

## Detected Regions:
{detection_summary}

## Your Task
Analyze each cropped region in detail and understand how they work together in this frame.

Return a JSON object:
{{
  "frame_analysis": {{
    "scene_type": "product_showcase|lifestyle|testimonial|demonstration|tutorial|comparison|text_card",
    "composition": "Description of how elements are arranged",
    "attention_focal_point": "What draws the eye first",
    "mood": "Overall mood of the frame"
  }},
  "elements": [
    {{
      "detection_index": 0,
      "class_name": "person",
      "element_type": "person|product|object|text_overlay|graphic|brand_element|prop",
      "detailed_description": "Rich description",
      "marketing_role": "main_subject|supporting_element|brand_identifier|social_proof|backdrop|prop",
      "marketing_significance": "Why it matters",
      "visual_attributes": {{
        "dominant_colors": ["colors"],
        "style": "style description"
      }},
      "brand_signals": {{
        "brand_name": "brand or null",
        "logo_visible": false,
        "product_name": "product or null"
      }},
      "person_attributes": {{
        "gender": "gender or null",
        "age_range": "range or null",
        "expression": "expression or null",
        "clothing_color": "color or null",
        "clothing_type": "type or null",
        "role_in_ad": "role or null"
      }},
      "text_content": {{
        "has_text": false,
        "text_value": null,
        "text_type": null
      }},
      "confidence": 0.95
    }}
  ],
  "relationships": [
    {{
      "source_index": 0,
      "target_index": 1,
      "relation": "holding|using|looking_at|near|presenting|wearing",
      "description": "How these elements relate"
    }}
  ]
}}

Important:
- Analyze EACH crop individually but also their spatial/semantic relationships
- Focus on marketing-relevant details
- Set irrelevant fields to null
- Be precise about brands, text, and colors

Return ONLY the JSON object."""


# Prompt for aggregating all tracked objects into a video-level summary
VIDEO_YOLO_SUMMARY_PROMPT = """You are an expert marketing analyst. You are reviewing a summary of all unique objects and people tracked across a video advertisement.

## Video Duration: {duration:.1f}s
## Total Unique Objects Tracked: {num_tracked}

## Tracked Objects:
{tracked_summary}

## Additional Frame Context:
{frame_summaries}

Based on this detection data, provide a comprehensive marketing analysis.

Return a JSON object:
{{
  "overall_summary": "2-3 sentence summary of the video creative",
  "target_audience": "Inferred target audience",
  "marketing_angle": "problem-solution|social_proof|FOMO|lifestyle|demonstration|testimonial|comparison|other",
  
  "key_elements": [
    {{
      "track_id": "track_X",
      "importance": "primary|secondary|tertiary",
      "role": "What role this element plays in the ad",
      "screen_time_assessment": "brief|moderate|dominant"
    }}
  ],
  
  "narrative_structure": {{
    "opening": "What appears first / the hook",
    "middle": "Core message / demonstration",
    "closing": "CTA / final impression",
    "pacing": "fast|moderate|slow"
  }},
  
  "brand_presence": {{
    "brands_detected": ["list of brands"],
    "logo_frequency": "rare|occasional|frequent|constant",
    "product_focus_level": "subtle|moderate|prominent|dominant"
  }},
  
  "visual_strategy": {{
    "color_palette": ["dominant colors across video"],
    "composition_style": "centered|rule_of_thirds|dynamic|symmetrical",
    "visual_complexity": "minimal|moderate|complex"
  }}
}}

Return ONLY the JSON object."""
