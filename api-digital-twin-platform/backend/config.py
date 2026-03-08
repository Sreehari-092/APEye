"""
Configuration Module
====================

Centralized environment-based configuration using Pydantic Settings.
All environment variables are loaded from `.env` file or system environment.

Architecture:
    Settings → loaded at startup → injected into services via dependency injection
"""

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings


class DatabaseSettings(BaseSettings):
    """Database configuration — supports SQLite (dev) or PostgreSQL (production)."""

    USE_SQLITE: bool = Field(default=True, description="Use SQLite for development (True) or PostgreSQL (False)")
    SQLITE_PATH: str = Field(default="./api_digital_twin.db", description="SQLite database file path")

    POSTGRES_HOST: str = Field(default="localhost", description="Database host")
    POSTGRES_PORT: int = Field(default=5432, description="Database port")
    POSTGRES_USER: str = Field(default="apeye_user", description="Database user")
    POSTGRES_PASSWORD: str = Field(default="apeye_secret", description="Database password")
    POSTGRES_DB: str = Field(default="api_digital_twin", description="Database name")

    @property
    def async_database_url(self) -> str:
        """Construct the async database URL based on mode."""
        if self.USE_SQLITE:
            return f"sqlite+aiosqlite:///{self.SQLITE_PATH}"
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def sync_database_url(self) -> str:
        """Construct sync database URL (for Alembic migrations)."""
        if self.USE_SQLITE:
            return f"sqlite:///{self.SQLITE_PATH}"
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


class RedisSettings(BaseSettings):
    """Redis cache and message broker configuration."""

    REDIS_HOST: str = Field(default="localhost", description="Redis host")
    REDIS_PORT: int = Field(default=6379, description="Redis port")
    REDIS_DB: int = Field(default=0, description="Redis database index")
    REDIS_PASSWORD: Optional[str] = Field(default=None, description="Redis password")

    @property
    def redis_url(self) -> str:
        """Construct Redis connection URL."""
        auth = f":{self.REDIS_PASSWORD}@" if self.REDIS_PASSWORD else ""
        return f"redis://{auth}{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


class AISettings(BaseSettings):
    """AI/LLM service configuration."""

    OPENAI_API_KEY: Optional[str] = Field(default=None, description="OpenAI API key")
    GOOGLE_API_KEY: Optional[str] = Field(default=None, description="Google Gemini API key")
    LLM_MODEL: str = Field(default="gpt-4", description="Default LLM model")
    EMBEDDING_MODEL: str = Field(default="text-embedding-3-small", description="Embedding model")
    VECTOR_STORE_PATH: str = Field(default="./vector_db", description="ChromaDB storage path")

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


class IntegrationSettings(BaseSettings):
    """External integration configuration."""

    GITHUB_TOKEN: Optional[str] = Field(default=None, description="GitHub personal access token")
    GITHUB_REPO: Optional[str] = Field(default=None, description="Target GitHub repository (owner/repo)")
    SLACK_BOT_TOKEN: Optional[str] = Field(default=None, description="Slack bot OAuth token")
    SLACK_CHANNEL: str = Field(default="#api-alerts", description="Default Slack alert channel")

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


class Settings(BaseSettings):
    """
    Master configuration aggregating all subsystem settings.

    Usage:
        settings = get_settings()
        db_url = settings.database.async_database_url
    """

    # Application
    APP_NAME: str = Field(default="API Digital Twin Platform", description="Application name")
    APP_VERSION: str = Field(default="0.1.0", description="Application version")
    DEBUG: bool = Field(default=False, description="Debug mode")
    LOG_LEVEL: str = Field(default="INFO", description="Logging level")
    API_PREFIX: str = Field(default="/api/v1", description="API route prefix")
    CORS_ORIGINS: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:5173"],
        description="Allowed CORS origins",
    )

    # Subsystem settings (composed)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    ai: AISettings = Field(default_factory=AISettings)
    integrations: IntegrationSettings = Field(default_factory=IntegrationSettings)

    # Risk Engine Thresholds
    RISK_HIGH_THRESHOLD: float = Field(default=0.8, description="High risk score threshold")
    RISK_MEDIUM_THRESHOLD: float = Field(default=0.5, description="Medium risk score threshold")
    ANOMALY_SENSITIVITY: float = Field(default=0.7, description="Anomaly detection sensitivity (0-1)")
    ZOMBIE_API_DAYS: int = Field(default=30, description="Days of inactivity to flag zombie API")

    # Telemetry
    TELEMETRY_BATCH_SIZE: int = Field(default=100, description="Telemetry ingestion batch size")
    TELEMETRY_FLUSH_INTERVAL: int = Field(default=30, description="Telemetry flush interval in seconds")

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    """
    Retrieve cached application settings.

    Returns:
        Settings: Singleton settings instance loaded from environment.

    Note:
        Uses lru_cache to ensure settings are loaded only once.
    """
    return Settings()
