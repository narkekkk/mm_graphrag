#!/bin/bash

echo "🚀 Запуск MMGraphRAG..."
echo ""

cd "$(dirname "$0")"

# Check if API key is set
if grep -q "your-api-key-here" .env 2>/dev/null; then
    echo "❌ ПОМИЛКА: Додайте Google API ключ у файл .env"
    echo "   Файл: $(pwd)/.env"
    echo "   Змініть: GOOGLE_API_KEY=your-api-key-here"
    echo "   На ваш ключ з: https://aistudio.google.com/app/apikey"
    exit 1
fi

# Run quick start
./quick_start.sh
