"""
Upsert chunks into Qdrant with hybrid dense + sparse vectors.

Embeddings and sparse encodings are computed only for new or changed `content_sha256`
values relative to existing payloads (upsert-if-changed).

Vector names match LlamaIndex `QdrantVectorStore` defaults: `text-dense`, `text-sparse-new`.
Sparse uses FastEmbed BM25 with Qdrant IDF modifier per FastEmbed docs.
"""

import logging
import os
from typing import Any, cast

from dagster import AssetExecutionContext, AssetIn, asset
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from dagster_home.asset_keys import CHUNK_METADATA_KEY, UPSERT_QDRANT_KEY
from dagster_home.schemas import ChunkRecord

logger = logging.getLogger(__name__)

_CODE_VERSION = "aegis-upsert-qdrant-2"

DENSE_VECTOR_NAME = "text-dense"
SPARSE_VECTOR_NAME = "text-sparse-new"


def _get_sparse_embedder(model_name: str) -> Any:
    from fastembed.sparse.sparse_text_embedding import SparseTextEmbedding

    return SparseTextEmbedding(model_name=model_name)


def _text_to_sparse(
    embedder: Any,
    text: str,
) -> rest.SparseVector:
    batch = list(embedder.embed([text]))
    sp = batch[0]
    indices = [int(i) for i in sp.indices.tolist()]
    values = [float(v) for v in sp.values.tolist()]
    return rest.SparseVector(indices=indices, values=values)


def _ensure_collection(
    client: QdrantClient,
    collection: str,
    dense_dim: int,
    context: AssetExecutionContext,
) -> None:
    cols = client.get_collections().collections
    if any(c.name == collection for c in cols):
        return
    context.log.info("Creating Qdrant collection %s (dense_dim=%s)", collection, dense_dim)
    client.create_collection(
        collection_name=collection,
        vectors_config={
            DENSE_VECTOR_NAME: rest.VectorParams(size=dense_dim, distance=rest.Distance.COSINE),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: rest.SparseVectorParams(modifier=rest.Modifier.IDF),
        },
    )


def _existing_checksums(
    client: QdrantClient,
    collection: str,
    point_ids: list[str],
    batch_size: int,
    context: AssetExecutionContext,
) -> dict[str, str]:
    """Map point_id -> content_sha256 for points that exist."""
    found: dict[str, str] = {}
    for i in range(0, len(point_ids), batch_size):
        batch = point_ids[i : i + batch_size]
        try:
            records = client.retrieve(
                collection_name=collection,
                ids=batch,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            context.log.warning("Qdrant retrieve batch failed (may be empty collection): %s", e)
            continue
        for r in records:
            if r.payload and "content_sha256" in r.payload:
                found[str(r.id)] = cast(str, r.payload["content_sha256"])
    return found


@asset(
    key=UPSERT_QDRANT_KEY,
    code_version=_CODE_VERSION,
    ins={"chunk_metadata": AssetIn(key=CHUNK_METADATA_KEY)},
    description="Hybrid Qdrant upsert with checksum short-circuit for unchanged chunks.",
)
def upsert_qdrant(context: AssetExecutionContext, chunk_metadata: list[ChunkRecord]) -> None:
    url = os.environ.get("QDRANT_URL", "http://127.0.0.1:6333").rstrip("/")
    collection = os.environ.get("QDRANT_COLLECTION", "aegis_documents")
    embed_model = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    sparse_model = os.environ.get("SPARSE_MODEL", "Qdrant/bm25")

    client = QdrantClient(url=url, timeout=120.0)
    oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    if not chunk_metadata:
        context.log.info("No chunks to upsert.")
        context.add_output_metadata(
            {"chunks_total": 0, "chunks_embedded": 0, "chunks_skipped_unchanged": 0}
        )
        return

    # Resolve embedding dimension from a scratch probe (handles text-embedding-3-* sizes)
    probe = oai.embeddings.create(model=embed_model, input=["dimension-probe"])
    dense_dim = len(probe.data[0].embedding)
    _ensure_collection(client, collection, dense_dim, context)

    point_ids = [c.point_id for c in chunk_metadata]
    existing = _existing_checksums(client, collection, point_ids, batch_size=64, context=context)

    to_embed: list[ChunkRecord] = []
    skipped = 0
    for c in chunk_metadata:
        prior = existing.get(c.point_id)
        if prior == c.content_sha256:
            skipped += 1
            continue
        to_embed.append(c)

    context.log.info(
        "upsert_qdrant: total=%s embed=%s skipped_unchanged=%s",
        len(chunk_metadata),
        len(to_embed),
        skipped,
    )

    if not to_embed:
        context.add_output_metadata(
            {
                "chunks_total": len(chunk_metadata),
                "chunks_embedded": 0,
                "chunks_skipped_unchanged": skipped,
                "embedding_model": embed_model,
                "sparse_model": sparse_model,
                "qdrant_collection": collection,
            }
        )
        return

    embedder = _get_sparse_embedder(sparse_model)
    batch_size = 32
    embedded_count = 0

    for i in range(0, len(to_embed), batch_size):
        batch = to_embed[i : i + batch_size]
        texts = [b.text for b in batch]
        emb_resp = oai.embeddings.create(model=embed_model, input=texts)
        vectors = [d.embedding for d in emb_resp.data]

        points: list[rest.PointStruct] = []
        for chunk, dense in zip(batch, vectors, strict=True):
            sparse = _text_to_sparse(embedder, chunk.text)
            payload: dict[str, Any] = {
                "text": chunk.text,
                "content_sha256": chunk.content_sha256,
                "source_id": chunk.source_id,
                "chunk_index": chunk.chunk_index,
                **{
                    f"meta_{k}": v
                    for k, v in chunk.metadata.items()
                    if isinstance(v, (str, int, float, bool))
                },
            }
            points.append(
                rest.PointStruct(
                    id=chunk.point_id,
                    vector={
                        DENSE_VECTOR_NAME: dense,
                        SPARSE_VECTOR_NAME: sparse,
                    },
                    payload=payload,
                )
            )

        client.upsert(collection_name=collection, points=points)
        embedded_count += len(points)

    context.add_output_metadata(
        {
            "chunks_total": len(chunk_metadata),
            "chunks_embedded": embedded_count,
            "chunks_skipped_unchanged": skipped,
            "embedding_model": embed_model,
            "sparse_model": sparse_model,
            "qdrant_collection": collection,
            "dense_dim": dense_dim,
        }
    )
    context.log.info("upsert_qdrant complete: embedded %s points", embedded_count)
