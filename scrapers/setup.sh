#!/bin/bash
# Setup script for the scrapers module

set -e

echo "=================================================="
echo "          Ad Scrapers Setup Script"
echo "=================================================="
echo ""

# Check Node.js
if ! command -v node &> /dev/null; then
    echo "ERROR: Node.js is not installed. Please install Node.js 20+ first."
    echo "       https://nodejs.org/"
    exit 1
fi

NODE_VERSION=$(node -v | cut -d'.' -f1 | tr -d 'v')
if [ "$NODE_VERSION" -lt 20 ]; then
    echo "WARNING: Node.js version $NODE_VERSION detected. Node.js 20+ is recommended."
fi

echo "[1/3] Installing npm dependencies..."
npm install

echo ""
echo "[2/3] Setting up environment..."
if [ ! -f .env ]; then
    if [ -f .env.example ]; then
        cp .env.example .env
        echo "Created .env from .env.example"
        echo "Please edit .env and add your credentials:"
        echo "  - TIKTOK_SESSION_ID"
        echo "  - TIKTOK_MS_TOKEN"
        echo "  - DATABASE_URL (optional)"
    fi
else
    echo ".env already exists"
fi

echo ""
echo "[3/3] Installing Playwright browsers..."
npx playwright install chromium

echo ""
echo "=================================================="
echo "                Setup Complete!"
echo "=================================================="
echo ""
echo "Quick start commands:"
echo ""
echo "  # Scrape TikTok ads"
echo "  npm run scrape -- --query 'your search' --country US --max-pages 5"
echo ""
echo "  # Scrape Facebook ads"
echo "  npm run scrape -- --platform facebook --facebook-page-id PAGE_ID"
echo ""
echo "  # Scrape Google ads"
echo "  npm run scrape -- --platform google --query 'advertiser name'"
echo ""
echo "Or use the Python wrapper from the parent directory:"
echo "  python3 scrape_and_process.py --page-id PAGE_ID --max-ads 50"
echo ""
