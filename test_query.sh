#!/bin/bash

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}🔍 MMGraphRAG Query Tester${NC}"
echo "=========================="
echo ""

# Check if API is running
if ! curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "❌ API не запущений! Спочатку запустіть: ./quick_start.sh"
    exit 1
fi

echo -e "${GREEN}✅ API працює${NC}"
echo ""

# Sample questions
echo "Приклади питань (введіть номер або своє питання):"
echo ""
echo "1. Які хуки використовуються у креативах?"
echo "2. Які емоції найчастіше викликаються?"
echo "3. Які об'єкти показані у відео?"
echo "4. Який візуальний стиль використовується?"
echo "5. Які CTA (заклики до дії) присутні?"
echo "6. Describe the overall marketing approach"
echo ""
echo -n "Ваш вибір (1-6 або введіть своє питання): "
read choice

case $choice in
    1) QUESTION="Які хуки використовуються у креативах?" ;;
    2) QUESTION="Які емоції найчастіше викликаються?" ;;
    3) QUESTION="Які об'єкти показані у відео?" ;;
    4) QUESTION="Який візуальний стиль використовується?" ;;
    5) QUESTION="Які CTA (заклики до дії) присутні?" ;;
    6) QUESTION="Describe the overall marketing approach" ;;
    *) QUESTION="$choice" ;;
esac

echo ""
echo -e "${YELLOW}📤 Відправка питання: ${QUESTION}${NC}"
echo ""

# Send query
curl -X POST "http://localhost:8000/api/v1/graph/query" \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"${QUESTION}\"}" \
  | python3 -m json.tool

echo ""
echo ""
echo -e "${GREEN}✅ Готово!${NC}"

