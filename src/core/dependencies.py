"""FastAPI dependencies for dependency injection."""

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.postgres import async_session_maker
from src.db.qdrant import QdrantClient, get_qdrant_client
from src.core.config import get_settings, Settings


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Get async database session."""
    async with async_session_maker() as session:
        try:
            yield session
        finally:
            await session.close()


async def get_qdrant() -> QdrantClient:
    """Get Qdrant client."""
    return get_qdrant_client()


def get_config() -> Settings:
    """Get application settings."""
    return get_settings()

