"""
Chunk fetched documents with deterministic point ids and SHA-256 content checksums.
"""

import hashlib
import logging
import uuid
from typing import Any

from dagster import AssetExecutionContext, AssetIn, asset
from llama_index.core.text_splitter import TokenTextSplitter

from dagster_home.asset_keys import CHUNK_METADATA_KEY, FETCH_DOCS_KEY
from dagster_home.schemas import ChunkRecord, RawDocument

logger = logging.getLogger(__name__)

_CODE_VERSION = "aegis-chunk-metadata-1"
_POINT_NAMESPACE = uuid.UUID("6ba7b814-9dad-11d1-80b4-00c04fd430c8")


def _normalize_chunk_text(text: str) -> str:
    return " ".join(text.split())


def _sha256_normalized(text: str) -> str:
    body = _normalize_chunk_text(text).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _stable_point_id(source_id: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{source_id}\0{chunk_index}"))


@asset(
    key=CHUNK_METADATA_KEY,
    code_version=_CODE_VERSION,
    ins={"fetch_docs": AssetIn(key=FETCH_DOCS_KEY)},
    description="Token-aware chunks with content_sha256 and deterministic Qdrant point ids.",
)
def chunk_metadata(context: AssetExecutionContext, fetch_docs: list[RawDocument]) -> list[ChunkRecord]:
    splitter = TokenTextSplitter(chunk_size=512, chunk_overlap=64)
    chunks: list[ChunkRecord] = []
    aggregate_parts: list[str] = []

    for doc in sorted(fetch_docs, key=lambda d: d.source_id):
        pieces = splitter.split_text(doc.text)
        for idx, piece in enumerate(pieces):
            norm = _normalize_chunk_text(piece)
            h = _sha256_normalized(piece)
            pid = _stable_point_id(doc.source_id, idx)
            meta: dict[str, Any] = {**doc.metadata, "source_id": doc.source_id}
            chunks.append(
                ChunkRecord(
                    point_id=pid,
                    source_id=doc.source_id,
                    chunk_index=idx,
                    text=norm,
                    content_sha256=h,
                    metadata=meta,
                )
            )
            aggregate_parts.append(h)

    # Cheap lineage digest across all chunk hashes
    bundle_hash = hashlib.sha256("".join(aggregate_parts).encode("utf-8")).hexdigest() if aggregate_parts else ""

    context.add_output_metadata(
        {
            "num_chunks": len(chunks),
            "num_source_documents": len({c.source_id for c in chunks}),
            "aggregate_chunk_hash_prefix": bundle_hash[:16],
        }
    )
    context.log.info("chunk_metadata produced %s chunks", len(chunks))
    return chunks
