# API routes module
"""
API Routes for Creative Analyzer.

All route modules are exported here for easy registration in main.py.
"""

from src.api.routes.upload import router as upload_router
from src.api.routes.search import router as search_router
from src.api.routes.analytics import router as analytics_router
from src.api.routes.competitors import router as competitors_router
from src.api.routes.graph import router as graph_router
from src.api.routes.pipeline_compare import router as pipeline_compare_router
from src.api.routes.explain import router as explain_router

__all__ = [
    "upload_router",
    "search_router",
    "analytics_router",
    "competitors_router",
    "graph_router",
    "pipeline_compare_router",
    "explain_router",
]
