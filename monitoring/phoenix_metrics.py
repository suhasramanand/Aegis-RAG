"""
Read recent faithfulness and document-relevance scores from Phoenix evaluations.

Phoenix stores evaluations logged via `SpanEvaluations` with eval names
`faithfulness` and `document_relevance` (see `phoenix_evaluator.py`).
"""

from __future__ import annotations

import logging
from typing import Callable

from phoenix import Client

logger = logging.getLogger(__name__)

EVAL_FAITHFULNESS = "faithfulness"
EVAL_DOCUMENT_RELEVANCE = "document_relevance"


def _tail_scores_from_evaluations(
    client: Client,
    eval_name: str,
    limit: int,
) -> list[float]:
    """Extract the last `limit` numeric scores for an eval name across logged batches."""
    raw_scores: list[float] = []
    try:
        evals = client.get_evaluations()
    except Exception as e:
        logger.warning("Phoenix get_evaluations failed: %s", e)
        return []

    for ev in evals:
        if ev.eval_name != eval_name:
            continue
        df = ev.get_dataframe(prefix_columns_with_name=False)
        if df.empty or "score" not in df.columns:
            continue
        for v in df["score"].dropna().tolist():
            try:
                raw_scores.append(float(v))
            except (TypeError, ValueError):
                continue
    return raw_scores[-limit:] if limit > 0 else raw_scores


def moving_average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def fetch_healer_metrics(
    endpoint: str,
    window: int,
    client_factory: Callable[[str], Client] | None = None,
) -> tuple[float | None, float | None]:
    """
    Return moving averages for the last `window` faithfulness scores and
    document-relevance scores (treated as relevancy for the Healer).
    """
    factory = client_factory or (lambda url: Client(endpoint=url, warn_if_server_not_running=False))
    client = factory(endpoint)
    f_scores = _tail_scores_from_evaluations(client, EVAL_FAITHFULNESS, window)
    r_scores = _tail_scores_from_evaluations(client, EVAL_DOCUMENT_RELEVANCE, window)
    return moving_average(f_scores), moving_average(r_scores)
