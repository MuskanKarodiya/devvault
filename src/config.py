"""
DevVault Configuration Module

Loads configuration from environment variables with sensible defaults.
All hardcoded values are avoided per project requirements.
"""

import os
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass(frozen=True)
class EndeeConfig:
    """Endee vector database configuration."""

    url: str
    auth_token: str | None
    community_index_name: str
    personal_index_name: str

    @staticmethod
    def from_env() -> "EndeeConfig":
        """
        # LEARN: Using os.getenv with default values ensures the app works
        # even if .env file is missing. Only auth_token is truly optional.
        """
        return EndeeConfig(
            url=os.getenv("ENDEE_URL", "http://localhost:8080"),
            auth_token=os.getenv("ENDEE_AUTH_TOKEN") or None,
            community_index_name=os.getenv("COMMUNITY_INDEX_NAME", "community_knowledge"),
            personal_index_name=os.getenv("PERSONAL_INDEX_NAME", "personal_vault"),
        )


@dataclass(frozen=True)
class EmbeddingConfig:
    """Embedding model configuration."""

    dense_model_name: str
    dense_dimension: int

    @staticmethod
    def from_env() -> "EmbeddingConfig":
        """
        # LEARN: all-MiniLM-L6-v2 is chosen because:
        # - Fast inference (small model)
        # - Good quality for English text
        # - 384 dimensions (compact but expressive)
        """
        return EmbeddingConfig(
            dense_model_name=os.getenv("DENSE_MODEL_NAME", "all-MiniLM-L6-v2"),
            dense_dimension=int(os.getenv("DENSE_DIMENSION", "384")),
        )


@dataclass(frozen=True)
class SearchConfig:
    """Search algorithm configuration."""

    default_limit: int
    max_limit: int
    personal_boost_factor: float
    hybrid_dense_weight: float
    hybrid_sparse_weight: float
    filter_boost_percentage: int

    @staticmethod
    def from_env() -> "SearchConfig":
        """
        # LEARN: Score merge weights (70/30) based on empirical testing:
        # - Dense embeddings carry semantic meaning
        # - BM25 provides exact keyword matching boost
        # - Personal boost (1.2x) prioritizes user's own solutions
        """
        return SearchConfig(
            default_limit=int(os.getenv("DEFAULT_SEARCH_LIMIT", "10")),
            max_limit=int(os.getenv("MAX_SEARCH_LIMIT", "100")),
            personal_boost_factor=float(os.getenv("PERSONAL_BOOST_FACTOR", "1.2")),
            hybrid_dense_weight=float(os.getenv("HYBRID_DENSE_WEIGHT", "0.7")),
            hybrid_sparse_weight=float(os.getenv("HYBRID_SPARSE_WEIGHT", "0.3")),
            filter_boost_percentage=int(os.getenv("FILTER_BOOST_PERCENTAGE", "30")),
        )


@dataclass(frozen=True)
class APIConfig:
    """FastAPI server configuration."""

    host: str
    port: int
    reload: bool
    cors_origins: list[str]

    @staticmethod
    def from_env() -> "APIConfig":
        """
        # LEARN: CORS is required because Streamlit runs on port 8501
        # and FastAPI runs on port 8000. Browser blocks cross-origin requests otherwise.
        """
        cors_origins_str = os.getenv("CORS_ORIGINS", '["http://localhost:8501", "http://localhost:8502"]')
        import json

        try:
            cors_origins = json.loads(cors_origins_str)
        except json.JSONDecodeError:
            cors_origins = ["http://localhost:8501", "http://localhost:8502"]

        return APIConfig(
            host=os.getenv("API_HOST", "0.0.0.0"),
            port=int(os.getenv("API_PORT", "8000")),
            reload=os.getenv("API_RELOAD", "true").lower() == "true",
            cors_origins=cors_origins,
        )


@dataclass(frozen=True)
class DataConfig:
    """Data loading configuration."""

    hf_dataset_name: str
    hf_dataset_config: str
    hf_dataset_split: str
    hf_num_samples: int
    quality_score_min: int
    quality_score_max: int

    @staticmethod
    def from_env() -> "DataConfig":
        """
        # LEARN: Quality score is normalized to 0-999 because:
        # - Endee's $range filter constraint requires this range
        # - Allows equal weighting across different data sources
        """
        return DataConfig(
            hf_dataset_name=os.getenv("HF_DATASET_NAME", "stackexchange"),
            hf_dataset_config=os.getenv("HF_DATASET_CONFIG", "stackoverflow"),
            hf_dataset_split=os.getenv("HF_DATASET_SPLIT", "train"),
            hf_num_samples=int(os.getenv("HF_NUM_SAMPLES", "500")),
            quality_score_min=int(os.getenv("QUALITY_SCORE_MIN", "0")),
            quality_score_max=int(os.getenv("QUALITY_SCORE_MAX", "999")),
        )


@dataclass(frozen=True)
class Config:
    """Main configuration container."""

    endee: EndeeConfig
    embedding: EmbeddingConfig
    search: SearchConfig
    api: APIConfig
    data: DataConfig

    @staticmethod
    def from_env() -> "Config":
        """Load all configuration from environment variables."""
        return Config(
            endee=EndeeConfig.from_env(),
            embedding=EmbeddingConfig.from_env(),
            search=SearchConfig.from_env(),
            api=APIConfig.from_env(),
            data=DataConfig.from_env(),
        )


# Global configuration instance
config = Config.from_env()
