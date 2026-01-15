#!/bin/bash

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${BLUE}📤 MMGraphRAG Video Uploader${NC}"
echo "============================"
echo ""

# Check if API is running
if ! curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo -e "${RED}❌ API не запущений! Спочатку запустіть: ./quick_start.sh${NC}"
    exit 1
fi

# Check if file provided
if [ -z "$1" ]; then
    echo "Використання: ./upload_video.sh <шлях_до_відео>"
    echo ""
    echo "Приклад:"
    echo "  ./upload_video.sh creatives/2934002393457499.mp4"
    echo ""
    echo "Доступні відео у папці creatives/:"
    ls -1 creatives/*.mp4 2>/dev/null | head -5
    exit 1
fi

VIDEO_FILE="$1"

# Check if file exists
if [ ! -f "$VIDEO_FILE" ]; then
    echo -e "${RED}❌ Файл не знайдено: $VIDEO_FILE${NC}"
    exit 1
fi

echo -e "${YELLOW}📹 Завантаження відео: $VIDEO_FILE${NC}"
echo ""
echo "⏳ Це може зайняти 30-60 секунд (аналіз відео + побудова графу)..."
echo ""

# Upload file
RESPONSE=$(curl -X POST "http://localhost:8000/api/v1/creatives/upload" \
  -F "file=@${VIDEO_FILE}" \
  -w "\n%{http_code}" \
  -s)

HTTP_CODE=$(echo "$RESPONSE" | tail -n1)
BODY=$(echo "$RESPONSE" | head -n-1)

if [ "$HTTP_CODE" = "200" ]; then
    echo -e "${GREEN}✅ Успішно завантажено!${NC}"
    echo ""
    echo "Результат:"
    echo "$BODY" | python3 -m json.tool
    echo ""
    echo -e "${YELLOW}💡 Тепер можна задавати питання: ./test_query.sh${NC}"
else
    echo -e "${RED}❌ Помилка завантаження (HTTP $HTTP_CODE)${NC}"
    echo "$BODY" | python3 -m json.tool
fi

