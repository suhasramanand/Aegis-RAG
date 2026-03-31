"""Central registry for Dagster `AssetKey` instances — no string literals elsewhere."""

from dagster import AssetKey

FETCH_DOCS_KEY = AssetKey(["fetch_docs"])
CHUNK_METADATA_KEY = AssetKey(["chunk_metadata"])
UPSERT_QDRANT_KEY = AssetKey(["upsert_qdrant"])
