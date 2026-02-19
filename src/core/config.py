"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "creative-analyzer"
    debug: bool = False
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    environment: str = "development"  # development, staging, production

    # CORS Configuration
    cors_origins: str = "http://localhost:3000,http://localhost:8080"  # Comma-separated
    cors_allow_credentials: bool = True
    cors_allow_methods: str = "GET,POST,PUT,DELETE,OPTIONS"
    cors_allow_headers: str = "*"

    @property
    def cors_origins_list(self) -> List[str]:
        """Get CORS origins as a list."""
        if self.cors_origins == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 100  # requests per window
    rate_limit_window: int = 60  # window in seconds
    rate_limit_burst: int = 20  # burst allowance

    # Metrics
    metrics_enabled: bool = True
    metrics_port: int = 9090
    
    # PostgreSQL
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "creative_user"
    postgres_password: str = "creative_password"
    postgres_db: str = "creative_analyzer"
    
    @property
    def postgres_url(self) -> str:
        """Synchronous PostgreSQL connection URL."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    @property
    def postgres_async_url(self) -> str:
        """Async PostgreSQL connection URL."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection_name: str = "creative_assets"
    qdrant_mmkg_collection_name: str = "mmkg_entities"
    qdrant_community_collection_name: str = "community_summaries"
    
    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    
    @property
    def redis_url(self) -> str:
        """Redis connection URL."""
        return f"redis://{self.redis_host}:{self.redis_port}/0"
    
    @property
    def celery_broker_url(self) -> str:
        """Celery broker URL."""
        return f"redis://{self.redis_host}:{self.redis_port}/1"
    
    @property
    def celery_result_backend(self) -> str:
        """Celery result backend URL."""
        return f"redis://{self.redis_host}:{self.redis_port}/2"
    
    # S3 / MinIO
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin123"
    s3_bucket_name: str = "creatives"
    s3_region: str = "us-east-1"
    
    # Google AI (Gemini)
    google_api_key: str = ""
    
    # OpenAI (for embeddings)
    openai_api_key: str = ""
    
    # Models
    vision_model: str = "gemini-3-flash-preview"  # Gemini 3 Flash Preview (latest, fast)
    normalizer_model: str = "gemini-3-flash-preview"  # Gemini 3 Flash Preview (latest, fast)
    embedding_model: str = "text-embedding-3-large"  # OpenAI embedding model (3072 dims)

    # Pipeline rollout controls
    ingestion_pipeline_mode: str = "dual"  # legacy|dual|paper
    mm_indexing_mode: str = "paper_v1"
    mm_generation_mode: str = "paper_hybrid_v1"
    paper_query_auto_policy: str = "prefer_paper_when_mmkg_indexed"  # prefer_paper_when_mmkg_indexed|legacy_first|paper_first
    paper_block_link_threshold: float = 0.55
    paper_relation_min_conf: float = 0.35
    img2graph_yolo_segmentation: bool = True
    text2kg_llm_extraction: bool = True
    img2graph_llm_relations: bool = True
    img2graph_llm_block_descriptions: bool = True
    img2graph_llm_block_scoring: bool = True
    cmel_text_first_clustering: bool = True

    # Embedding
    embedding_dimension: int = 3072  # text-embedding-3-large supports up to 3072

    # ASR / transcript
    asr_enabled: bool = True
    asr_model: str = "gpt-4o-mini-transcribe"
    
    # Video analysis mode
    use_full_video_mode: bool = True  # If True, upload full video to Gemini (slower but more accurate)
                                       # If False, extract keyframes and analyze as images (faster)
    
    # Frame extraction (only used when use_full_video_mode=False)
    frame_extraction_interval: float = 2.0  # Extract a frame every 2 seconds (reduces API load)
    
    # YOLOv8 Detection
    yolo_enabled: bool = True  # Enable YOLO pre-detection before LLM analysis
    yolo_model: str = "yolov8m.pt"  # Model: yolov8n.pt (fast), yolov8s.pt, yolov8m.pt (balanced), yolov8l.pt (accurate)
    yolo_confidence: float = 0.35  # Detection confidence threshold
    yolo_frame_interval: float = 1.0  # Extract a frame every N seconds for YOLO
    yolo_max_frames: int = 30  # Maximum frames to process with YOLO
    yolo_crop_padding: float = 0.15  # Padding around crops (15% on each side)
    yolo_marketing_only: bool = True  # Only detect marketing-relevant COCO classes
    yolo_max_crops_per_frame: int = 10  # Limit crops per frame to control API costs

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "creative_password"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
