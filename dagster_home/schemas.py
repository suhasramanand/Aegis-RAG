"""Pydantic models for pipeline records crossing asset boundaries."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RawDocument(BaseModel):
    """One fetched document prior to chunking."""

    model_config = ConfigDict(frozen=True)

    source_id: str = Field(description="Stable id (path, URL, or synthetic).")
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    """One text chunk ready for embedding / Qdrant upsert."""

    model_config = ConfigDict(frozen=True)

    point_id: str = Field(description="Deterministic Qdrant point id (UUID string).")
    source_id: str
    chunk_index: int
    text: str
    content_sha256: str
    metadata: dict[str, Any] = Field(default_factory=dict)
