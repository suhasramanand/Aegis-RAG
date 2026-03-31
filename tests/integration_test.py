"""Integration-style tests with mocks (no live Docker required)."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from core.settings import Settings
from monitoring.healer import HealerCircuitState, healer_tick


def _test_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "openai_api_key": "sk-test",
        "qdrant_url": "http://127.0.0.1:6333",
        "qdrant_collection": "test",
        "weave_project": "test",
        "dagster_graphql_url": "http://127.0.0.1:3000/graphql",
        "dagster_repository_location": "aegis_loader",
        "dagster_repository_name": "__repository__",
        "dagster_asset_job_name": "__ASSET_JOB",
        "healer_threshold": 0.75,
        "healer_max_reindex_per_window": 3,
        "healer_circuit_window_seconds": 3600.0,
        "healer_faithfulness_improve_epsilon": 0.01,
        "healer_window_scores": 50,
        "healer_poll_seconds": 1.0,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_healer_triggers_dagster_when_scores_below_threshold() -> None:
    settings = _test_settings()
    state = HealerCircuitState()

    with (
        patch(
            "monitoring.healer.fetch_healer_metrics",
            return_value=(0.5, 0.9),
        ),
        patch(
            "monitoring.healer.launch_rag_rematerialization",
            return_value="run-abc",
        ) as launch_mock,
    ):
        await healer_tick(settings, state)

    launch_mock.assert_called_once()
    assert state.reindex_count_in_burst == 1


@pytest.mark.asyncio
async def test_healer_circuit_opens_after_three_reindexes_without_improvement(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _test_settings()
    state = HealerCircuitState()
    caplog.set_level(logging.CRITICAL)

    for _ in range(3):
        with (
            patch("monitoring.healer.fetch_healer_metrics", return_value=(0.5, 0.5)),
            patch("monitoring.healer.launch_rag_rematerialization", return_value="run-x") as m,
        ):
            await healer_tick(settings, state)
            m.assert_called_once()

    assert state.reindex_count_in_burst == 3

    caplog.clear()
    with (
        patch("monitoring.healer.fetch_healer_metrics", return_value=(0.5, 0.5)),
        patch("monitoring.healer.launch_rag_rematerialization") as launch_mock,
    ):
        await healer_tick(settings, state)

    launch_mock.assert_not_called()
    assert state.circuit_open is True
    assert any("SRE" in r.message and "circuit OPEN" in r.message for r in caplog.records)


def test_dagster_launch_uses_asset_keys() -> None:
    from dagster_home.asset_keys import CHUNK_METADATA_KEY, FETCH_DOCS_KEY, UPSERT_QDRANT_KEY
    from monitoring import dagster_client

    mock_client = MagicMock()
    mock_client.submit_job_execution.return_value = "run-123"

    with patch.object(dagster_client, "_client_from_graphql_url", return_value=mock_client):
        dagster_client.launch_rag_rematerialization(
            graphql_url="http://localhost:3000/graphql",
            repository_location_name="loc",
            repository_name="__repository__",
            job_name="__ASSET_JOB",
        )

    mock_client.submit_job_execution.assert_called_once()
    call_kw = mock_client.submit_job_execution.call_args.kwargs
    assert call_kw["asset_selection"] == [FETCH_DOCS_KEY, CHUNK_METADATA_KEY, UPSERT_QDRANT_KEY]
    assert call_kw["job_name"] == "__ASSET_JOB"
