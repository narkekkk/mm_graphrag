#!/usr/bin/env python3
"""Проста демонстрація аналізу відео через Gemini Vision"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv(override=True)

print("🎬 Аналіз відео через Gemini Vision")
print("=" * 60)
print()

# Check video
if len(sys.argv) < 2:
    print("Використання: python3 simple_demo.py <відео>")
    print("Приклад: python3 simple_demo.py creatives/2934002393457499.mp4")
    sys.exit(1)

video_path = Path(sys.argv[1])
if not video_path.exists():
    print(f"❌ Файл не знайдено: {video_path}")
    sys.exit(1)

# Configure Gemini
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key or api_key == "your-api-key-here":
    print("❌ Додайте Google API ключ у .env файл")
    sys.exit(1)

genai.configure(api_key=api_key)

print(f"📹 Відео: {video_path.name}")
print()

# Extract keyframes
print("🎞️  Витягування кадрів...")
cap = cv2.VideoCapture(str(video_path))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
duration = total_frames / fps if fps > 0 else 0

print(f"   Кадрів: {total_frames}, FPS: {fps:.1f}, Тривалість: {duration:.1f}s")

# Get 4 frames
frame_indices = np.linspace(0, total_frames - 1, 4, dtype=int)
frames = []

for idx in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ret, frame = cap.read()
    if ret:
        # Resize
        height, width = frame.shape[:2]
        if max(height, width) > 1280:
            scale = 1280 / max(height, width)
            frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
        
        # Encode
        success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if success:
            frames.append(buffer.tobytes())

cap.release()
print(f"   ✅ Витягнуто {len(frames)} кадрів")
print()

# Analyze with Gemini
print("🧠 Аналіз через Gemini Vision API...")
print("   ⏳ Зачекайте 10-30 секунд...")
print()

model = genai.GenerativeModel('gemini-2.0-flash-exp')

prompt = """
Проаналізуй це рекламне відео та надай детальний опис:

1. **ХУКИ (Hooks)** - що привертає увагу:
   - Тип хуку (питання, проблема, цікавість, страх, бажання)
   - Як використовується

2. **ЕМОЦІЇ** - які емоції викликає:
   - Основні емоції
   - Інтенсивність

3. **ОБ'ЄКТИ ТА ПРОДУКТИ**:
   - Що показано
   - Бренди (якщо є)
   - Люди (стать, вік, роль)

4. **ВІЗУАЛЬНИЙ СТИЛЬ**:
   - Кольори
   - Освітлення
   - Стиль зйомки
   - Композиція

5. **ТЕКСТ ТА CTA**:
   - Текстові меседжі
   - Заклики до дії
   - Рівень терміновості

6. **МАРКЕТИНГОВА СТРАТЕГІЯ**:
   - Загальний підхід
   - Persuasion техніки
   - Цільова аудиторія

7. **NARRATIVE FLOW**:
   - Як розгортається історія
   - Початок → розвиток → завершення

Відповідай українською, детально та структуровано.
"""

images = [{'mime_type': 'image/jpeg', 'data': f} for f in frames]

try:
    response = model.generate_content([prompt] + images)
    
    print("=" * 60)
    print("📊 РЕЗУЛЬТАТИ АНАЛІЗУ")
    print("=" * 60)
    print()
    print(response.text)
    print()
    print("=" * 60)
    print()
    
except Exception as e:
    print(f"❌ Помилка: {e}")
    sys.exit(1)

# Interactive Q&A
print("🔍 ЗАПИТАННЯ ДО КРЕАТИВУ")
print("=" * 60)
print()

questions = [
    "Які хуки використовуються у цьому відео?",
    "Які емоції найсильніше передаються?",
    "Яка основна маркетингова стратегія?",
    "Для якої аудиторії цей креатив?",
]

for i, q in enumerate(questions, 1):
    print(f"{i}. {q}")

print()
print("Виберіть питання (1-4) або введіть своє: ", end="")

try:
    choice = input().strip()
    
    if choice.isdigit() and 1 <= int(choice) <= len(questions):
        question = questions[int(choice) - 1]
    elif choice:
        question = choice
    else:
        question = questions[0]
    
    print()
    print(f"❓ Питання: {question}")
    print()
    print("🧠 Аналізую...")
    print()
    
    # Ask Gemini about the analysis
    qa_prompt = f"""
На основі попереднього аналізу відео, відповідь на питання:

"{question}"

Відповідь має бути:
- Конкретною та обґрунтованою
- З посиланням на елементи з відео
- Actionable (що з цього можна зробити)

Якщо даних недостатньо - чесно скажи це.
"""
    
    response = model.generate_content([qa_prompt] + images)
    
    print("=" * 60)
    print("💬 ВІДПОВІДЬ:")
    print("=" * 60)
    print()
    print(response.text)
    print()
    print("=" * 60)
    
except KeyboardInterrupt:
    print("\n\n✅ Завершено")
except Exception as e:
    print(f"\n❌ Помилка: {e}")

print()
print("💡 Це демо показує основну функціональність")
print("   Повна версія з Docker включає:")
print("   • Збереження в граф базу (Neo4j)")
print("   • Векторний пошук (Qdrant)")
print("   • Community detection")
print("   • Cross-modal reasoning")
print("   • Path-based insights")
print()
