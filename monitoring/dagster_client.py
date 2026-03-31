"""Dagster GraphQL client helper for programmatic asset runs."""

from __future__ import annotations

import logging
from urllib.parse import urlparse

from dagster_graphql import DagsterGraphQLClient, DagsterGraphQLClientError

from dagster_home.asset_keys import CHUNK_METADATA_KEY, FETCH_DOCS_KEY, UPSERT_QDRANT_KEY

logger = logging.getLogger(__name__)

def _client_from_graphql_url(url: str) -> DagsterGraphQLClient:
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    return DagsterGraphQLClient(
        hostname=host,
        port_number=port,
        use_https=u.scheme == "https",
    )


def launch_rag_rematerialization(
    *,
    graphql_url: str,
    repository_location_name: str,
    repository_name: str,
    job_name: str,
) -> str:
    """
    Trigger materialization for the three RAG assets via the official GraphQL client.

    Returns Dagster run id.
    """
    client = _client_from_graphql_url(graphql_url)
    try:
        run_id = client.submit_job_execution(
            job_name=job_name,
            repository_location_name=repository_location_name,
            repository_name=repository_name,
            asset_selection=[FETCH_DOCS_KEY, CHUNK_METADATA_KEY, UPSERT_QDRANT_KEY],
            run_config={},
        )
    except DagsterGraphQLClientError as e:
        logger.exception("Dagster GraphQL submit_job_execution failed: SRE correlation")
        raise
    logger.info("Launched Dagster asset re-materialization run_id=%s", run_id)
    return run_id
