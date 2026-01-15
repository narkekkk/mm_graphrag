#!/bin/bash
# Швидка перевірка прогресу обробки

echo "================================================"
echo "📊 ПРОГРЕС ОБРОБКИ КРЕАТИВІВ"
echo "================================================"
echo ""

# Перевірити чи процес працює
if pgrep -f "batch_upload_creatives.py" > /dev/null; then
    echo "✅ Процес працює"
    echo ""
else
    echo "⚠️  Процес не знайдено (або завершився)"
    echo ""
fi

# Статистика з логу
if [ -f batch_processing.log ]; then
    echo "📝 Останні 10 рядків логу:"
    echo "------------------------------------------------"
    tail -n 10 batch_processing.log
    echo "------------------------------------------------"
    echo ""
    
    # Підрахувати оброблені
    processed=$(grep -c "✅ Успішно!" batch_processing.log 2>/dev/null || echo "0")
    errors=$(grep -c "❌ Помилка:" batch_processing.log 2>/dev/null || echo "0")
    
    # Remove any whitespace/newlines
    processed=$(echo "$processed" | tr -d '[:space:]')
    errors=$(echo "$errors" | tr -d '[:space:]')
    
    echo "✅ Оброблено: $processed"
    echo "❌ Помилок: $errors"
    remaining=$((255 - processed - errors))
    echo "⏳ Залишилось: $remaining"
    echo ""
    
    # Оцінити час
    if [ "$processed" -gt 0 ]; then
        remaining=$((255 - processed - errors))
        eta_seconds=$((remaining * 98))
        eta_hours=$((eta_seconds / 3600))
        eta_minutes=$(((eta_seconds % 3600) / 60))
        echo "⏱️  Приблизний час до завершення: ${eta_hours}h ${eta_minutes}m"
    fi
else
    echo "❌ Лог-файл не знайдено"
fi

echo ""
echo "================================================"
echo ""
echo "Команди для моніторингу:"
echo "  tail -f batch_processing.log    # Дивитись live"
echo "  python3 count_creatives.py      # Статистика в БД"
echo "  ./check_progress.sh             # Цей скрипт"
echo ""
