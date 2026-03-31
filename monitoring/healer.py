"""
Async Healer: poll Phoenix evaluation scores; optionally rematerialize Dagster assets.

Circuit breaker: after HEALER_MAX_REINDEX_PER_WINDOW launches within a burst without
faithfulness improvement vs the pre-burst baseline, stop launching and emit CRITICAL (SRE).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field

from core.settings import Settings
from monitoring.dagster_client import launch_rag_rematerialization
from monitoring.phoenix_metrics import fetch_healer_metrics

logger = logging.getLogger(__name__)


@dataclass
class HealerCircuitState:
    """Tracks re-materialization bursts for the circuit breaker."""

    trigger_times: deque[float] = field(default_factory=deque)
    baseline_faithfulness: float | None = None
    reindex_count_in_burst: int = 0
    circuit_open: bool = False


def _prune_triggers(dq: deque[float], now: float, window_s: float) -> None:
    while dq and now - dq[0] > window_s:
        dq.popleft()


async def healer_tick(settings: Settings, state: HealerCircuitState) -> None:
    """Single poll: read Phoenix metrics, maybe launch Dagster, update circuit state."""
    f_ma, r_ma = fetch_healer_metrics(settings.phoenix_endpoint, settings.healer_window_scores)
    thr = settings.healer_threshold
    now = time.time()
    _prune_triggers(state.trigger_times, now, settings.healer_circuit_window_seconds)

    need = (f_ma is not None and f_ma < thr) or (r_ma is not None and r_ma < thr)

    if not need:
        state.baseline_faithfulness = None
        state.reindex_count_in_burst = 0
        state.circuit_open = False
        state.trigger_times.clear()
        return

    if state.circuit_open:
        logger.info("Healer circuit is OPEN — skipping Dagster rematerialization (SRE notified).")
        return

    if state.reindex_count_in_burst >= settings.healer_max_reindex_per_window:
        base = state.baseline_faithfulness
        eps = settings.healer_faithfulness_improve_epsilon
        improved = f_ma is not None and base is not None and f_ma >= base + eps
        if not improved:
            state.circuit_open = True
            logging.critical(
                "SRE Aegis Healer circuit OPEN: %s re-indexes without faithfulness "
                "improvement (MA=%s baseline=%s eps=%s). Possible bad corpus. Stopping auto-heal.",
                settings.healer_max_reindex_per_window,
                f_ma,
                base,
                eps,
            )
            return
        state.reindex_count_in_burst = 0
        state.baseline_faithfulness = f_ma
        state.trigger_times.clear()

    if state.baseline_faithfulness is None:
        state.baseline_faithfulness = f_ma

    loop = asyncio.get_running_loop()
    try:
        run_id = await loop.run_in_executor(
            None,
            lambda: launch_rag_rematerialization(
                graphql_url=settings.dagster_graphql_url,
                repository_location_name=settings.dagster_repository_location,
                repository_name=settings.dagster_repository_name,
                job_name=settings.dagster_asset_job_name,
            ),
        )
        logger.info("Healer triggered Dagster rematerialization run_id=%s", run_id)
    except Exception:
        logger.exception("Healer Dagster launch failed — SRE investigate GraphQL / job name")
        return

    state.reindex_count_in_burst += 1
    state.trigger_times.append(now)


async def run_healer_forever(settings: Settings) -> None:
    """Long-running async loop for the Healer worker."""
    state = HealerCircuitState()
    while True:
        try:
            await healer_tick(settings, state)
        except Exception:
            logger.exception("Healer tick failed")
        await asyncio.sleep(settings.healer_poll_seconds)
