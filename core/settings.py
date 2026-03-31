"""Application settings (Pydantic v2 BaseSettings)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    openai_api_key: str = Field(validation_alias="OPENAI_API_KEY")
    qdrant_url: str = Field(default="http://127.0.0.1:6333", validation_alias="QDRANT_URL")
    qdrant_collection: str = Field(default="aegis_documents", validation_alias="QDRANT_COLLECTION")
    embedding_model: str = Field(default="text-embedding-3-small", validation_alias="EMBEDDING_MODEL")
    sparse_model: str = Field(default="Qdrant/bm25", validation_alias="SPARSE_MODEL")
    llm_model: str = Field(default="gpt-4o-mini", validation_alias="LLM_MODEL")

    phoenix_collector_endpoint: str | None = Field(
        default=None, validation_alias="PHOENIX_COLLECTOR_ENDPOINT"
    )
    phoenix_host: str = Field(default="127.0.0.1", validation_alias="PHOENIX_HOST")
    phoenix_port: int = Field(default=6006, validation_alias="PHOENIX_PORT")

    weave_project: str = Field(default="aegis-rag", validation_alias="WEAVE_PROJECT")
    wandb_api_key: str | None = Field(default=None, validation_alias="WANDB_API_KEY")

    dagster_graphql_url: str = Field(
        default="http://127.0.0.1:3000/graphql", validation_alias="DAGSTER_GRAPHQL_URL"
    )
    dagster_repository_location: str = Field(
        default="aegis_loader", validation_alias="DAGSTER_REPOSITORY_LOCATION"
    )
    dagster_repository_name: str = Field(
        default="__repository__", validation_alias="DAGSTER_REPOSITORY_NAME"
    )
    dagster_asset_job_name: str = Field(default="__ASSET_JOB", validation_alias="DAGSTER_ASSET_JOB_NAME")

    healer_poll_seconds: float = Field(default=60.0, validation_alias="HEALER_POLL_SECONDS")
    healer_threshold: float = Field(default=0.75, validation_alias="HEALER_THRESHOLD")
    healer_max_reindex_per_window: int = Field(default=3, validation_alias="HEALER_MAX_REINDEX_PER_WINDOW")
    healer_circuit_window_seconds: float = Field(
        default=3600.0, validation_alias="HEALER_CIRCUIT_WINDOW_SECONDS"
    )
    healer_faithfulness_improve_epsilon: float = Field(
        default=0.01, validation_alias="HEALER_FAITHFULNESS_IMPROVE_EPSILON"
    )
    healer_window_scores: int = Field(default=50, validation_alias="HEALER_WINDOW_SCORES")

    @property
    def phoenix_endpoint(self) -> str:
        if self.phoenix_collector_endpoint:
            return self.phoenix_collector_endpoint.rstrip("/")
        return f"http://{self.phoenix_host}:{self.phoenix_port}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
