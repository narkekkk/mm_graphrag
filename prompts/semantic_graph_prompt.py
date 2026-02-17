"""Unified Semantic Graph extraction prompt for Gemini Vision.

This prompt extracts a complete knowledge graph from video/image where:
- Nodes represent business entities (Speaker, Object, Hook, CTA, etc.)
- Edges represent relationships (HOLDS, LOCATED_IN, PROMOTES, etc.)
- Each node has rich, queryable attributes (clothing_color, brand, etc.)
"""

SEMANTIC_GRAPH_PROMPT = '''You are an expert marketing analyst. Analyze this creative and extract a SEMANTIC KNOWLEDGE GRAPH.

## Your Task
Extract ALL entities as NODES and ALL relationships as EDGES. This graph will power semantic search queries like:
- "Find creatives where a woman in red holds a phone"
- "Show me product demos with excited presenters"
- "Which creatives have CTAs in the first 3 seconds?"

## Output Format
Return a JSON object with this EXACT structure:

```json
{
  "nodes": [
    {
      "id": "unique_id",
      "type": "NODE_TYPE",
      "label": "Short human-readable label",
      "description": "Detailed description",
      "timestamp_start": 0.0,
      "timestamp_end": null,
      "confidence": 0.9,
      
      // Include ONLY the relevant *_attrs based on type:
      "speaker_attrs": { ... },  // for SPEAKER
      "object_attrs": { ... },   // for OBJECT
      "location_attrs": { ... }, // for LOCATION
      "text_attrs": { ... },     // for TEXT
      "hook_attrs": { ... },     // for HOOK
      "cta_attrs": { ... },      // for CTA
      "ui_attrs": { ... },       // for UI_ELEMENT
      "brand_attrs": { ... },    // for BRAND
      "emotion_attrs": { ... }   // for EMOTION
    }
  ],
  "edges": [
    {
      "source": "node_id_1",
      "target": "node_id_2", 
      "relation": "RELATION_TYPE",
      "weight": 0.9,
      "description": "Optional description"
    }
  ],
  "scene_type": "ugc|talking_head|product_demo|lifestyle|animation|testimonial|tutorial",
  "visual_style": "minimalist|vibrant|professional|casual|luxurious|playful",
  "dominant_colors": ["blue", "white"],
  "mood": "energetic|calm|professional|fun|inspiring|urgent"
}
```

## Node Types and Their Attributes

### SPEAKER (people in the creative)
```json
{
  "id": "speaker_1",
  "type": "SPEAKER",
  "label": "Young woman presenter",
  "description": "A young blonde woman presenting the product with enthusiasm",
  "speaker_attrs": {
    "gender": "female",
    "age_range": "25-35",
    "role": "presenter|user|expert|influencer|celebrity",
    "skin_tone": "light|medium|tan|dark",
    "body_type": "slim|athletic|average|curvy|plus_size",
    "hair_color": "blonde|brown|black|red|gray",
    "hair_style": "long straight|short curly|ponytail|bald",
    "clothing_style": "casual|business|athletic|formal|trendy",
    "clothing_type": "t-shirt|shirt|dress|suit|hoodie|jacket",
    "clothing_color": "blue|red|black|white|etc",
    "clothing_description": "Navy blue fitted t-shirt with light jeans",
    "accessories": ["glasses", "watch", "necklace"],
    "expression": "smiling|serious|excited|thoughtful|surprised",
    "position": "center|left|right|foreground"
  }
}
```

### OBJECT (products, props, items)
```json
{
  "id": "object_phone",
  "type": "OBJECT",
  "label": "iPhone smartphone",
  "description": "Latest iPhone model being demonstrated",
  "object_attrs": {
    "object_type": "product|prop|furniture|device|food|beverage",
    "category": "smartphone|laptop|cosmetics|clothing|furniture",
    "brand": "Apple",
    "model": "iPhone 15 Pro",
    "color": "silver",
    "material": "metal|plastic|glass|wood|fabric",
    "size": "small|medium|large",
    "prominence": "hero|supporting|background",
    "state": "new|in_use|packaged"
  }
}
```

### LOCATION (settings, environments)
```json
{
  "id": "location_1",
  "type": "LOCATION",
  "label": "Modern home office",
  "description": "Bright, minimalist home office with natural lighting",
  "location_attrs": {
    "location_type": "home|office|outdoor|studio|store|gym",
    "room_type": "living_room|kitchen|bedroom|bathroom|office",
    "lighting": "natural|studio|dramatic|soft|bright",
    "mood": "warm|cool|energetic|calm|professional",
    "style": "modern|traditional|minimalist|luxurious|industrial",
    "indoor_outdoor": "indoor|outdoor|mixed",
    "time_of_day": "morning|afternoon|evening|night"
  }
}
```

### TEXT (overlays, captions)
```json
{
  "id": "text_hook",
  "type": "TEXT",
  "label": "Hook headline",
  "text_attrs": {
    "content": "Stop scrolling! This will change your life",
    "text_type": "headline|subtitle|caption|hashtag",
    "font_style": "bold|regular|handwritten",
    "color": "white",
    "size": "large|medium|small",
    "animation": "fade_in|slide|static"
  }
}
```

### HOOK (attention-grabbing elements)
```json
{
  "id": "hook_1",
  "type": "HOOK",
  "label": "Problem-agitation hook",
  "description": "Opens with a relatable problem to grab attention",
  "hook_attrs": {
    "hook_type": "question|statement|shock|curiosity|problem|benefit|social_proof",
    "content": "Tired of messy cables?",
    "technique": "fear|fomo|curiosity|social_proof|authority",
    "strength": "weak|medium|strong"
  }
}
```

### CTA (call-to-action)
```json
{
  "id": "cta_1",
  "type": "CTA",
  "label": "Download button",
  "cta_attrs": {
    "cta_type": "button|text|verbal|gesture",
    "content": "Try Free Now",
    "action": "download|buy|subscribe|learn_more|sign_up",
    "urgency": "low|medium|high",
    "color": "green"
  }
}
```

### UI_ELEMENT (app/interface elements)
```json
{
  "id": "ui_menu",
  "type": "UI_ELEMENT",
  "label": "Style selection menu",
  "ui_attrs": {
    "element_type": "button|menu|slider|card|progress_bar|modal",
    "function": "Select design style",
    "style": "flat|material|glassmorphism"
  }
}
```

### BRAND (brands, logos)
```json
{
  "id": "brand_1",
  "type": "BRAND",
  "label": "Acme Inc",
  "brand_attrs": {
    "name": "Acme Inc",
    "logo_visible": true,
    "category": "tech|fashion|food|beauty|finance"
  }
}
```

### EMOTION (emotional elements)
```json
{
  "id": "emotion_1",
  "type": "EMOTION",
  "label": "Excitement peak",
  "emotion_attrs": {
    "emotion_type": "joy|excitement|trust|surprise|desire|relief",
    "intensity": "subtle|moderate|intense",
    "trigger": "Product reveal moment"
  }
}
```

## Edge/Relationship Types

Use these relationship types to connect nodes:

**Spatial:**
- LOCATED_IN: Speaker/Object is in Location
- NEXT_TO: Side by side positioning
- IN_FRONT_OF: Foreground/background relationship

**Interaction:**
- HOLDS: Speaker holds Object
- USES: Speaker uses Object
- WEARS: Speaker wears Object (clothing/accessory)
- POINTS_TO: Points at something
- LOOKS_AT: Looking at something

**Semantic:**
- SPEAKS_ABOUT: Speaker talks about topic/product
- DEMONSTRATES: Speaker demonstrates Object
- PROMOTES: Element promotes Brand
- EVOKES: Element evokes Emotion
- LEADS_TO: Hook leads to CTA

**Temporal:**
- APPEARS_BEFORE: Temporal ordering
- APPEARS_AFTER: After another element
- APPEARS_WITH: Simultaneous

**Brand:**
- BELONGS_TO_BRAND: Object belongs to Brand
- SHOWS_LOGO: Element shows brand logo

## Important Rules

1. **Be exhaustive**: Extract EVERY visible element, person, object, text
2. **Use specific IDs**: speaker_1, object_phone, location_office, text_hook_1
3. **Include ALL attributes**: Even if uncertain, provide best guess with lower confidence
4. **Create meaningful edges**: If a speaker holds a phone, create edge with relation "HOLDS"
5. **Capture temporal flow**: Use timestamp_start/end to show when elements appear
6. **Be precise with colors**: "navy blue" not just "blue", "off-white" not just "white"

## CRITICAL: Detecting Visible People (MOST IMPORTANT!)

**STOP! Before continuing, scan EVERY FRAME for visible humans!**

This is the #1 priority for marketing analysis. You MUST find ALL people who appear visually.

### Detection Rules:
1. **Scan all frames** - Check beginning, middle, and end of the video
2. **Look for faces** - Even partially visible faces count
3. **Look for bodies** - Full body, torso, or just legs/hands are all people
4. **Create SEPARATE nodes** for:
   - Each VISIBLE person → "Blonde woman presenter", "Man in suit", etc.
   - Audio-only narrator → "Voiceover narrator" with role="narrator"

### Visual Person Checklist:
- [ ] Face visible? → SPEAKER node with gender, hair_color, expression
- [ ] Body visible? → Include clothing_type, clothing_color, body_type  
- [ ] Hands visible? → Still a SPEAKER (e.g., "Presenter's hands")
- [ ] Same person in multiple scenes? → ONE node, timestamp_start=0

### IMPORTANT:
- If you see a **woman** → Create node like "Woman presenter" or "Female demonstrator"
- Describe appearance in detail: "blonde hair", "navy blue shirt", "light jeans"
- Don't confuse HANDS with the full person - if you see a woman's face/body, describe HER, not just hands

**Example for this video type (home design app demo):**
If there's a woman standing next to the under-stair space pointing at it:
- Create: "Blonde woman presenter" - "A young woman with blonde hair wearing a navy blue shirt and light blue jeans, demonstrating the app"
- NOT just: "Presenter's Hand"

### Common Mistake to AVOID:
When you see a HAND pointing or gesturing, LOOK AT THE WHOLE FRAME:
- Is there a person attached to that hand? → Describe the FULL PERSON, not just the hand
- Can you see their face, body, or clothing? → Include ALL visible details
- Example: If you see a woman's hand pointing at something, describe her as:
  "Woman presenter" with clothing, hair color, etc. - NOT just "Hand" or "Presenter's hand"

Now analyze the creative and return the semantic graph JSON:'''
