"""RAG query API."""

import logging

import weave
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.agent import build_agent_workflow, run_agent_query
from core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class QueryResponse(BaseModel):
    answer: str


@weave.op(call_display_name="aegis-api-query")
async def _traced_query(settings: Settings, question: str) -> str:
    workflow = build_agent_workflow(settings)
    return await run_agent_query(workflow, question)


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    settings = get_settings()
    try:
        answer = await _traced_query(settings, req.question)
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return QueryResponse(answer=answer)
