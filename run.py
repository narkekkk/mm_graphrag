#!/usr/bin/env python3
"""Script to run the Creative Analyzer API server."""

import uvicorn

from src.core.config import get_settings

settings = get_settings()

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level="info" if settings.debug else "warning",
    )

