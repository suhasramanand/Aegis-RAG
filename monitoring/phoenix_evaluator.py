"""
LLM-as-judge evaluations (faithfulness + document relevance) logged to Phoenix.

Intended for offline or scheduled runs; scores are persisted via `Client.log_evaluations`
so `phoenix_metrics.fetch_healer_metrics` can read them.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import pandas as pd
from phoenix import Client
from phoenix.evals import LLM
from phoenix.evals.metrics.document_relevance import DocumentRelevanceEvaluator
from phoenix.evals.metrics.faithfulness import FaithfulnessEvaluator
from phoenix.trace import SpanEvaluations

logger = logging.getLogger(__name__)


def _scores_to_span_eval(
    eval_name: str, span_id: str, score: Any, label: str, explanation: str
) -> SpanEvaluations:
    df = pd.DataFrame(
        {
            "score": [float(score)],
            "label": [str(label)],
            "explanation": [str(explanation)],
        },
        index=pd.Index([span_id], name="context.span_id"),
    )
    return SpanEvaluations(eval_name=eval_name, dataframe=df)


def evaluate_and_log(
    *,
    phoenix_endpoint: str,
    openai_api_key: str,
    judge_model: str,
    query: str,
    response: str,
    context_text: str,
    retrieved_document: str | None = None,
) -> None:
    """
    Run faithfulness on (query, response, context) and document relevance on (query, retrieved).

    Uses a fresh span id per call so repeated runs append new evaluation rows in Phoenix.
    """
    llm = LLM(provider="openai", model=judge_model, api_key=openai_api_key)
    faith = FaithfulnessEvaluator(llm=llm, temperature=0.0)
    rel = DocumentRelevanceEvaluator(llm=llm, temperature=0.0)

    f_out = faith.evaluate({"input": query, "output": response, "context": context_text})
    span_a = str(uuid.uuid4())
    fs = f_out[0]
    fe = _scores_to_span_eval(
        FaithfulnessEvaluator.NAME,
        span_a,
        fs.score,
        fs.label,
        fs.explanation,
    )

    client = Client(endpoint=phoenix_endpoint, warn_if_server_not_running=False)
    client.log_evaluations(fe)

    doc = retrieved_document or context_text[:8000]
    r_out = rel.evaluate({"input": query, "document_text": doc})
    span_b = str(uuid.uuid4())
    rs = r_out[0]
    re_ev = _scores_to_span_eval(
        DocumentRelevanceEvaluator.NAME,
        span_b,
        rs.score,
        rs.label,
        rs.explanation,
    )
    client.log_evaluations(re_ev)
    logger.info("Logged Phoenix evals for spans %s / %s", span_a, span_b)
