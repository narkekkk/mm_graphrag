"""
Super-detailed prompt for extracting ALL assets from video advertisements.
"""

VIDEO_ANALYSIS_PROMPT = """You are an expert advertising creative analyzer. Analyze this video advertisement in extreme detail.

## YOUR TASK
Extract EVERY visual, textual, and audio element from the video. Be exhaustive - miss nothing.

## OUTPUT FORMAT
Return a detailed JSON with the following structure:

```json
{
  "video_metadata": {
    "estimated_duration_seconds": 45,
    "aspect_ratio": "9:16|16:9|1:1|4:5",
    "resolution_quality": "low|medium|high|4k",
    "frame_rate_estimate": "24|30|60"
  },

  "scenes": [
    {
      "scene_id": "scene_001",
      "timestamp_start": 0.0,
      "timestamp_end": 5.0,
      "scene_type": "hook|problem|agitation|solution|testimonial|demo|social_proof|cta|outro|transition",
      "scene_purpose": "What marketing purpose does this scene serve",
      
      "visual_elements": [
        {
          "element_id": "elem_001",
          "category": "person|object|product|logo|icon|graphic|animation|background|b_roll|screen_recording",
          "subcategory": "specific type within category",
          "label": "Descriptive name",
          "description": "Detailed description of what it is and what it's doing",
          "visual_attributes": {
            "colors": ["#hex1", "#hex2"],
            "size": "small|medium|large|fullscreen",
            "position": "top-left|top-center|top-right|center-left|center|center-right|bottom-left|bottom-center|bottom-right",
            "motion": "static|sliding|zooming|rotating|pulsing|bouncing|none",
            "style": "realistic|illustrated|3d|flat|gradient|neon|minimalist"
          },
          "prominence": "primary|secondary|background",
          "screen_time_percent": 80
        }
      ],

      "people": [
        {
          "person_id": "person_001",
          "role": "spokesperson|influencer|customer|expert|narrator|actor|ugc_creator",
          "appearance": {
            "gender": "male|female|non_binary|unclear",
            "age_range": "18-25|25-35|35-45|45-55|55+",
            "ethnicity": "description if relevant",
            "clothing_style": "casual|professional|sporty|luxury|uniform",
            "clothing_description": "Specific clothing items"
          },
          "behavior": {
            "action": "speaking|demonstrating|reacting|walking|gesturing|testimonial",
            "emotion_displayed": "excited|confident|surprised|frustrated|happy|neutral|concerned",
            "eye_contact": "direct_to_camera|looking_away|at_product",
            "energy_level": "low|medium|high|very_high"
          },
          "speaking": true,
          "face_visible": true
        }
      ],

      "text_overlays": [
        {
          "text_id": "text_001",
          "content": "Exact text shown",
          "text_type": "headline|subheadline|caption|cta_button|price|discount|timer|testimonial_quote|statistic|brand_name|hashtag|subtitle",
          "purpose": "hook|value_prop|urgency|social_proof|instruction|branding",
          "styling": {
            "font_style": "bold|regular|italic|handwritten|modern|serif",
            "colors": ["text_color", "background_color"],
            "animation": "fade_in|slide_in|typewriter|pop|none|bounce",
            "size": "small|medium|large|xl"
          },
          "position": "top|center|bottom|floating",
          "duration_seconds": 3.0
        }
      ],

      "audio_elements": [
        {
          "audio_id": "audio_001",
          "type": "voiceover|dialogue|music|sound_effect|silence",
          "description": "What is heard",
          "transcript": "Exact words if speech",
          "music_mood": "upbeat|dramatic|calm|energetic|emotional|corporate|trendy",
          "volume_level": "quiet|normal|loud",
          "voice_characteristics": {
            "gender": "male|female",
            "tone": "excited|authoritative|friendly|urgent|calm|conversational",
            "speed": "slow|normal|fast"
          }
        }
      ],

      "effects_and_transitions": {
        "transition_in": "cut|fade|slide|zoom|swipe|none",
        "transition_out": "cut|fade|slide|zoom|swipe|none",
        "visual_effects": ["blur", "glow", "particles", "split_screen", "picture_in_picture"],
        "color_grading": "warm|cool|vibrant|muted|high_contrast|cinematic"
      }
    }
  ],

  "hooks_analysis": {
    "primary_hook": {
      "type": "question|bold_claim|curiosity_gap|controversy|pain_point|transformation|social_proof|fear|humor",
      "hook_text": "Exact hook text or description",
      "hook_visual": "What visual accompanies the hook",
      "attention_mechanism": "How does it grab attention",
      "timestamp": 0.0
    },
    "secondary_hooks": [
      {
        "timestamp": 10.0,
        "type": "pattern_interrupt|new_information|emotional_shift",
        "description": "What is the hook"
      }
    ]
  },

  "cta_analysis": {
    "primary_cta": {
      "text": "Exact CTA text",
      "type": "click_link|sign_up|buy_now|learn_more|download|subscribe|comment|share|swipe_up",
      "placement": "end|middle|throughout",
      "button_style": "color, shape, animation",
      "urgency_elements": ["limited_time", "scarcity", "countdown"]
    },
    "cta_count": 3,
    "cta_timestamps": [15.0, 30.0, 45.0]
  },

  "brand_elements": {
    "brand_name": "Name if shown",
    "logo_appearances": [
      {"timestamp": 0.0, "position": "corner", "duration": 5.0}
    ],
    "brand_colors": ["#hex1", "#hex2"],
    "brand_voice_tone": "Description of brand personality",
    "product_shown": true,
    "product_name": "Name of product",
    "product_appearances": [
      {"timestamp": 10.0, "how_shown": "demo|hero_shot|in_use|packaging"}
    ]
  },

  "marketing_psychology": {
    "primary_emotion_target": "fear|greed|curiosity|trust|urgency|belonging|status",
    "persuasion_techniques": [
      "social_proof",
      "scarcity",
      "authority",
      "reciprocity",
      "commitment",
      "liking",
      "fear_of_missing_out"
    ],
    "pain_points_addressed": ["pain point 1", "pain point 2"],
    "desires_targeted": ["desire 1", "desire 2"],
    "objections_handled": ["objection 1", "objection 2"]
  },

  "target_audience_signals": {
    "age_range": "18-25|25-35|35-45|45-55|55+",
    "gender_focus": "male|female|all",
    "interests": ["interest1", "interest2"],
    "pain_points": ["pain1", "pain2"],
    "lifestyle_indicators": ["indicator1", "indicator2"],
    "income_level_signals": "budget|mid_range|premium|luxury"
  },

  "creative_style": {
    "format": "talking_head|ugc|animation|slideshow|product_demo|testimonial|story|tutorial|before_after|listicle",
    "production_quality": "low_budget_ugc|mid_quality|high_production|professional",
    "pacing": "slow|medium|fast|very_fast",
    "editing_style": "jump_cuts|smooth|dynamic|minimal",
    "overall_mood": "exciting|calming|urgent|educational|entertaining|emotional|professional"
  },

  "unique_assets": {
    "reusable_elements": [
      {
        "asset_type": "hook_text|cta_button|testimonial_clip|product_shot|logo_animation|music_track|sound_effect|b_roll|graphic_template",
        "description": "What it is",
        "timestamp": 0.0,
        "reuse_potential": "high|medium|low",
        "extraction_notes": "How to extract/recreate this"
      }
    ],
    "patterns_identified": [
      "pattern 1 description",
      "pattern 2 description"
    ]
  },

  "transcript": {
    "full_text": "Complete transcript of all spoken words",
    "key_phrases": ["memorable phrase 1", "memorable phrase 2"],
    "word_count": 150,
    "speaking_pace_wpm": 140
  },

  "performance_predictions": {
    "hook_strength": "weak|medium|strong|viral_potential",
    "clarity_of_message": "confusing|somewhat_clear|clear|crystal_clear",
    "cta_effectiveness": "weak|medium|strong",
    "emotional_impact": "low|medium|high|very_high",
    "scroll_stopping_potential": 1-10,
    "watch_time_prediction": "low|medium|high",
    "likely_drop_off_points": [
      {"timestamp": 15.0, "reason": "slow pacing"}
    ]
  }
}
```

## INSTRUCTIONS
1. Watch the ENTIRE video carefully
2. Identify EVERY scene change (even subtle ones)
3. Extract ALL text that appears (even briefly)
4. Note ALL people and their actions
5. Describe ALL audio elements
6. Identify marketing/psychological techniques
7. Be specific with timestamps
8. Don't miss small details - they matter for ad analysis

## IMPORTANT
- Timestamps must be accurate
- Extract EXACT text content when visible
- Describe visual elements in detail
- Note emotions and energy levels
- Identify the marketing funnel stage of each scene

Return ONLY valid JSON. Be exhaustive."""


# Shorter version for quick analysis
VIDEO_ANALYSIS_PROMPT_QUICK = """Analyze this video ad and extract key assets.

Return JSON:
{
  "duration_seconds": 45,
  "scenes": [
    {
      "timestamp": "0:00-0:05",
      "type": "hook|demo|cta|testimonial",
      "elements": ["element1", "element2"],
      "text_shown": "exact text",
      "audio": "what's said/heard"
    }
  ],
  "hooks": ["hook 1", "hook 2"],
  "ctas": ["cta text 1"],
  "people": [{"role": "spokesperson", "description": "brief"}],
  "key_messages": ["message 1", "message 2"],
  "target_audience": "description",
  "emotional_appeal": "fear|greed|curiosity|trust"
}

Be thorough with timestamps and text extraction.
Return ONLY valid JSON."""
