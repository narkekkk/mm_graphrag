#!/bin/bash

echo "🚀 MMGraphRAG Quick Start Script"
echo "=================================="

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if .env exists and has API key
if grep -q "your-api-key-here" .env 2>/dev/null; then
    echo -e "${RED}❌ ПОМИЛКА: Додайте Google API ключ у файл .env${NC}"
    echo ""
    echo "1. Отримайте ключ: https://aistudio.google.com/app/apikey"
    echo "2. Відкрийте файл .env"
    echo "3. Замініть 'your-api-key-here' на ваш ключ"
    echo ""
    echo "Після цього запустіть скрипт знову."
    exit 1
fi

# Step 1: Check Docker
echo ""
echo "📦 Крок 1: Перевірка Docker..."
if ! command -v docker &> /dev/null; then
    echo -e "${RED}❌ Docker не встановлено. Встановіть Docker Desktop${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Docker готовий${NC}"

# Step 2: Start infrastructure
echo ""
echo "🐳 Крок 2: Запуск інфраструктури (PostgreSQL, Neo4j, Qdrant, Redis, MinIO)..."
docker-compose up -d

echo "⏳ Очікування готовності сервісів (30 секунд)..."
sleep 30

# Step 3: Check if venv exists
echo ""
echo "🐍 Крок 3: Перевірка Python середовища..."
if [ ! -d "venv" ]; then
    echo "Створення віртуального середовища..."
    python3 -m venv venv
    echo "Встановлення залежностей (це може зайняти 2-3 хвилини)..."
    venv/bin/pip install --upgrade pip
    
    # Install all packages manually (Python 3.9 compatible versions)
    venv/bin/pip install \
        fastapi \
        'uvicorn[standard]' \
        python-multipart \
        sqlalchemy \
        asyncpg \
        alembic \
        psycopg2-binary \
        qdrant-client \
        google-generativeai \
        celery \
        redis \
        boto3 \
        botocore \
        jmespath \
        pydantic \
        pydantic-settings \
        pyyaml \
        python-dotenv \
        opencv-python \
        'numpy<2.0' \
        scikit-learn \
        networkx \
        httpx \
        aiofiles \
        tenacity \
        structlog \
        neo4j \
        prometheus-client \
        greenlet
else
    echo "Віртуальне середовище вже існує"
    # Check if all critical dependencies are installed
    if ! venv/bin/python3 -c "import uvicorn, boto3, neo4j, qdrant_client" 2>/dev/null; then
        echo "Встановлення відсутніх залежностей..."
        venv/bin/pip install \
            fastapi uvicorn[standard] python-multipart \
            sqlalchemy asyncpg alembic \
            qdrant-client neo4j redis celery boto3 \
            google-generativeai opencv-python numpy \
            pydantic pydantic-settings python-dotenv pyyaml \
            httpx aiofiles tenacity structlog \
            scikit-learn networkx greenlet prometheus-client || echo "Деякі пакети пропущено"
    fi
fi
echo -e "${GREEN}✅ Python середовище готове${NC}"

# Step 4: Run migrations
echo ""
echo "🗄️  Крок 4: Запуск міграцій бази даних..."
venv/bin/alembic upgrade head 2>/dev/null || echo "Міграції пропущено (можливо вже застосовані)"

# Step 5: Check services health
echo ""
echo "🏥 Крок 5: Перевірка здоров'я сервісів..."
echo -n "PostgreSQL: "
if docker exec creative-analyzer-postgres pg_isready -U creative_user > /dev/null 2>&1; then
    echo -e "${GREEN}✅${NC}"
else
    echo -e "${RED}❌${NC}"
fi

echo -n "Neo4j: "
if curl -s http://localhost:7474 > /dev/null 2>&1; then
    echo -e "${GREEN}✅${NC}"
else
    echo -e "${RED}❌${NC}"
fi

echo -n "Qdrant: "
if curl -s http://localhost:6333/healthz > /dev/null 2>&1; then
    echo -e "${GREEN}✅${NC}"
else
    echo -e "${RED}❌${NC}"
fi

echo -n "Redis: "
if docker exec creative-analyzer-redis redis-cli ping > /dev/null 2>&1; then
    echo -e "${GREEN}✅${NC}"
else
    echo -e "${RED}❌${NC}"
fi

# Step 6: Start API
echo ""
echo "🌐 Крок 6: Запуск API сервера..."

# Kill any existing process on port 8000
lsof -ti:8000 | xargs kill -9 2>/dev/null || true
sleep 1

echo -e "${YELLOW}API буде доступний на: http://localhost:8000${NC}"
echo -e "${YELLOW}Документація: http://localhost:8000/docs${NC}"
echo ""
echo "Для зупинки натисніть Ctrl+C"
echo ""
venv/bin/python3 run.py

