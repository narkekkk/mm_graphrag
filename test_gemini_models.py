#!/usr/bin/env python3
"""Test which Gemini models are available."""

import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv(override=True)

# Configure API
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("❌ GOOGLE_API_KEY not found in .env")
    exit(1)

print(f"✅ Found API key: {api_key[:10]}...")

genai.configure(api_key=api_key)

print("\n📋 Available Gemini models:")
print("=" * 70)

try:
    for model in genai.list_models():
        if 'generateContent' in model.supported_generation_methods:
            print(f"✓ {model.name}")
            print(f"  Display: {model.display_name}")
            print(f"  Methods: {', '.join(model.supported_generation_methods)}")
            print()
except Exception as e:
    print(f"❌ Error listing models: {e}")
    print("\nTrying alternative method...")
    
    # Try some common model names
    test_models = [
        "gemini-pro",
        "gemini-pro-vision",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-1.5-pro-latest",
        "gemini-1.5-flash-latest",
    ]
    
    print("\n🧪 Testing common model names:")
    for model_name in test_models:
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content("Hi")
            print(f"✅ {model_name} - WORKS")
        except Exception as e:
            print(f"❌ {model_name} - {str(e)[:80]}")

print("\n" + "=" * 70)
