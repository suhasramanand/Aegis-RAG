"""Dagster `Definitions` for the Aegis-RAG code location."""

import os
from pathlib import Path

from dagster import Definitions, fs_io_manager

from dagster_home.assets.chunk_metadata import chunk_metadata
from dagster_home.assets.fetch_docs import fetch_docs
from dagster_home.assets.upsert_qdrant import upsert_qdrant

_dh = Path(os.environ.get("DAGSTER_HOME", ".dagster_runtime")).expanduser()
_storage = _dh / "aegis_storage"
_storage.mkdir(parents=True, exist_ok=True)

defs = Definitions(
    assets=[fetch_docs, chunk_metadata, upsert_qdrant],
    resources={
        "io_manager": fs_io_manager.configured({"base_dir": str(_storage)}),
    },
)
