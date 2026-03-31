"""
Materialize raw documents from local files (RAW_DOCS_DIR) and optional HTTP URLs (DOCS_SEED_URLS).

Idempotent: same file contents yield the same source_id (relative path or URL).
"""

import hashlib
import logging
import os
from pathlib import Path

import httpx
from dagster import AssetExecutionContext, asset

from dagster_home.asset_keys import FETCH_DOCS_KEY
from dagster_home.schemas import RawDocument

logger = logging.getLogger(__name__)

_CODE_VERSION = "aegis-fetch-docs-1"
_DEFAULT_EXTS = {".md", ".txt", ".markdown"}


def _read_local_docs(root: Path, context: AssetExecutionContext) -> list[RawDocument]:
    docs: list[RawDocument] = []
    if not root.exists():
        context.log.warning("RAW_DOCS_DIR does not exist: %s — creating empty ingest.", root)
        root.mkdir(parents=True, exist_ok=True)
        return docs

    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _DEFAULT_EXTS):
        rel = path.relative_to(root.resolve())
        source_id = str(rel).replace(os.sep, "/")
        text = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            RawDocument(
                source_id=source_id,
                text=text,
                metadata={"kind": "file", "absolute_path": str(path.resolve())},
            )
        )
        context.log.debug("Loaded local doc %s (%s chars)", source_id, len(text))
    return docs


def _fetch_url_docs(urls: list[str], context: AssetExecutionContext) -> list[RawDocument]:
    out: list[RawDocument] = []
    if not urls:
        return out
    timeout = httpx.Timeout(30.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for url in urls:
            try:
                resp = client.get(url)
                resp.raise_for_status()
                text = resp.text
                digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                source_id = f"url:{digest}"
                out.append(
                    RawDocument(
                        source_id=source_id,
                        text=text,
                        metadata={"kind": "url", "url": url, "content_type": resp.headers.get("content-type")},
                    )
                )
                context.log.info("Fetched URL doc %s (%s chars)", url, len(text))
            except httpx.HTTPError as e:
                context.log.error("Failed to fetch %s: %s", url, e)
                raise
    return out


@asset(
    key=FETCH_DOCS_KEY,
    code_version=_CODE_VERSION,
    description="Load markdown/text from RAW_DOCS_DIR and optional DOCS_SEED_URLS.",
)
def fetch_docs(context: AssetExecutionContext) -> list[RawDocument]:
    raw_dir = Path(os.environ.get("RAW_DOCS_DIR", "./data/raw_docs")).expanduser().resolve()
    seed = os.environ.get("DOCS_SEED_URLS", "").strip()
    urls = [u.strip() for u in seed.split(",") if u.strip()] if seed else []

    local_docs = _read_local_docs(raw_dir, context)
    url_docs = _fetch_url_docs(urls, context)
    combined = local_docs + url_docs

    context.add_output_metadata(
        {
            "num_documents": len(combined),
            "local_count": len(local_docs),
            "url_count": len(url_docs),
            "raw_docs_dir": str(raw_dir),
        }
    )
    context.log.info("fetch_docs materialized %s documents", len(combined))
    return combined
