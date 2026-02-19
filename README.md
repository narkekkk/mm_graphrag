# Creative Analyzer

AI-powered creative analysis platform using Multimodal Graph Retrieval-Augmented Generation (MMGraphRAG).

## Overview

Creative Analyzer extracts marketing patterns from advertising creatives (videos and images), builds multimodal knowledge graphs, and enables natural language queries with explainable, grounded answers.

### Key Features

- **Vision Analysis**: Extract hooks, CTAs, speakers, objects, emotions, and scenarios from creatives using Gemini Vision Pro
- **Multimodal Knowledge Graphs**: Build interconnected graphs linking visual and text elements
- **Cross-Modal Reasoning**: Identify connections between visual and textual content
- **Natural Language Queries**: Ask questions about creative patterns and get grounded answers
- **Pipeline Comparison**: Compare GraphRAG vs MMGraphRAG approaches
- **Pattern Analysis**: Discover trends across competitor creatives

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    REST API (FastAPI)                        │
├─────────────────────────────────────────────────────────────┤
│  Endpoints: upload, search, analytics, graph, competitors    │
├─────────────────────────────────────────────────────────────┤
│           Service Layer (MMGraphRAG Pipeline)                │
│  ┌──────────┐ ┌──────────┐ ┌───────────┐ ┌──────────────┐  │
│  │  Vision  │ │  Graph   │ │  Hybrid   │ │   Answer     │  │
│  │ Analyzer │ │ Builder  │ │  Search   │ │  Generator   │  │
│  └──────────┘ └──────────┘ └───────────┘ └──────────────┘  │
├─────────────────────────────────────────────────────────────┤
│  Data Layer: PostgreSQL, Neo4j, Qdrant, Redis, MinIO        │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- Google Cloud API key (Gemini)

### 1. Clone and Setup

```bash
cd creative-analyzer

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and set your Google API key
# GOOGLE_API_KEY=your-api-key-here
```

### 3. Start Infrastructure

```bash
# Start all services (PostgreSQL, Neo4j, Qdrant, Redis, MinIO)
docker-compose up -d

# Wait for services to be healthy
docker-compose ps
```

### 4. Run Database Migrations

```bash
alembic upgrade head
```

### 5. Start the API

```bash
# Development mode
python3 run.py

# Or with uvicorn directly
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6. Start the Worker (Optional, for async processing)

```bash
python3 run_worker.py
```

## Testing Creatives

### Quick Pipeline Test

```bash
# Process a creative file
python3 test_pipeline.py process path/to/creative.mp4

# Compare pipelines with a query
python3 test_pipeline.py compare "What hooks are most effective?"

# Query specific pipeline
python3 test_pipeline.py query mm_graph_rag "How do visuals support CTAs?"
```

### API Testing

```bash
# Upload a creative
curl -X POST "http://localhost:8000/api/v1/creatives/upload" \
  -F "file=@path/to/creative.mp4"

# Query the knowledge graph
curl -X POST "http://localhost:8000/api/v1/graph/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What emotional hooks are commonly used?"}'

# Search for similar creatives
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "product demonstration with transformation"}'
```

## API Documentation

Once running, access the interactive API documentation at:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## Health Checks

```bash
# Basic health check
curl http://localhost:8000/health

# Kubernetes readiness probe
curl http://localhost:8000/health/ready

# Detailed health with all services
curl http://localhost:8000/health/detailed
```

## Configuration

Key environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `ENVIRONMENT` | `development` | Environment (development/staging/production) |
| `DEBUG` | `false` | Enable debug mode |
| `GOOGLE_API_KEY` | - | Google Cloud API key for Gemini |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:8080` | Allowed CORS origins |
| `RATE_LIMIT_ENABLED` | `true` | Enable rate limiting |
| `RATE_LIMIT_REQUESTS` | `100` | Requests per window |
| `RATE_LIMIT_WINDOW` | `60` | Window in seconds |
| `METRICS_ENABLED` | `true` | Enable Prometheus metrics |

See `.env.example` for full configuration options.

### Paper-Mode Rollout Controls

The runtime now supports phased cutover to paper-style MMGraphRAG for creative analytics:

- `INGESTION_PIPELINE_MODE=legacy|dual|paper`
- `MM_INDEXING_MODE=paper_v1`
- `MM_GENERATION_MODE=paper_hybrid_v1`

Default rollout is `dual`, with `paper` as the target steady-state mode.

### New MMKG Analytics Endpoints

- `GET /api/v1/analytics/mmkg/alignment`
- `GET /api/v1/analytics/mmkg/patterns`
- `GET /api/v1/analytics/mmkg/modal-contribution`

Also supported:

- `GET /api/v1/analytics/overview?mode=legacy|paper`
- `POST /api/v1/graph/query?mode=auto|legacy|paper`

### Backfill / Reindex Script

For migrating already-processed creatives to paper MMKG:

```bash
python3 scripts/reindex_paper_mmkg.py --limit 100
python3 scripts/reindex_paper_mmkg.py --creative-id <creative_uuid>
```

## Running Tests

```bash
# Install test dependencies
pip install pytest pytest-asyncio pytest-cov httpx

# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test file
pytest tests/test_api.py -v
```

## Project Structure

```
creative-analyzer/
├── src/
│   ├── api/
│   │   ├── main.py              # FastAPI application
│   │   ├── middleware/          # Rate limiting, metrics
│   │   └── routes/              # API endpoints
│   ├── core/
│   │   ├── config.py            # Configuration settings
│   │   └── dependencies.py      # Dependency injection
│   ├── db/
│   │   ├── postgres.py          # PostgreSQL client
│   │   ├── neo4j.py             # Neo4j graph client
│   │   └── qdrant.py            # Vector database client
│   ├── models/
│   │   ├── asset.py             # Asset models
│   │   └── taxonomy.py          # Taxonomy models
│   ├── services/
│   │   ├── vision_analyzer.py   # Gemini Vision integration
│   │   ├── mm_graph_rag.py      # MMGraphRAG pipeline
│   │   ├── graph_builder.py     # Knowledge graph construction
│   │   ├── hybrid_search.py     # Global + local search
│   │   └── ...                  # Other services
│   └── workers/
│       └── tasks.py             # Celery async tasks
├── taxonomy/                    # YAML taxonomy definitions
├── tests/                       # Unit and integration tests
├── alembic/                     # Database migrations
├── docker-compose.yml           # Infrastructure setup
├── requirements.txt             # Python dependencies
└── test_pipeline.py             # Quick testing script
```

## MMGraphRAG Pipeline

The full query pipeline consists of 8 stages:

1. **Question Analysis** - Analyze intent, entities, and scope
2. **Query Rewriting** - Decompose complex queries, normalize terms
3. **Hybrid Search** - Combine global (community) and local (graph) search
4. **Path Retrieval** - Find reasoning paths through the graph
5. **Path Ranking** - Score paths by relevance and quality
6. **Path Interpretation** - Convert paths to natural language insights
7. **Context Aggregation** - Merge all context sources
8. **Answer Generation** - Generate grounded answer with citations

## Monitoring

### Prometheus Metrics

When enabled, metrics are available at `/metrics`:

- `http_requests_total` - Total HTTP requests
- `http_request_duration_seconds` - Request latency
- `creative_processing_total` - Creatives processed
- `graph_query_total` - Graph queries executed
- `cache_operations_total` - Cache hits/misses

### Grafana Dashboard

Import the included dashboard for visualization (coming soon).

## Troubleshooting

### Services not starting

```bash
# Check service status
docker-compose ps

# View logs
docker-compose logs postgres
docker-compose logs neo4j
```

### Neo4j connection issues

```bash
# Verify Neo4j is accepting connections
curl http://localhost:7474

# Check Neo4j password
# Default: neo4j/creative_password
```

### Rate limiting issues

```bash
# Disable rate limiting for development
export RATE_LIMIT_ENABLED=false
```

## License

Proprietary - All rights reserved.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Write tests for new functionality
4. Submit a pull request

## Support

For issues and feature requests, please open a GitHub issue.
