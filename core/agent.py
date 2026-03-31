"""
LlamaIndex hybrid Qdrant RAG exposed as an `AgentWorkflow` with a single tool-backed agent.

LLM-heavy paths are wrapped with Weave `op` for observability.
"""

from __future__ import annotations

import logging
from typing import Any

import qdrant_client
import weave
from llama_index.core import Settings as LISettings, VectorStoreIndex
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.base.response.schema import Response
from llama_index.core.postprocessor.llm_rerank import LLMRerank
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.core.tools import FunctionTool
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.vector_stores.qdrant import QdrantVectorStore
from openai import BadRequestError, RateLimitError

from core.prompts import RAG_AGENT_SYSTEM, RAG_TOOL_DESCRIPTION
from core.settings import Settings

logger = logging.getLogger(__name__)


@weave.op(call_display_name="aegis-rag-query-engine")
async def _weave_aquery(engine: BaseQueryEngine, question: str) -> str:
    """Execute retrieval + rerank + synthesis inside a single Weave operation."""
    try:
        resp: Response | Any = await engine.aquery(question)
        return str(resp)
    except RateLimitError:
        logger.exception("OpenAI rate limit during RAG query — SRE keyword for backoff review")
        raise
    except BadRequestError as e:
        err = str(e).lower()
        if "context_length_exceeded" in err or "maximum context" in err:
            logger.exception("Context window exceeded — reduce retrieval or model context")
            raise
        raise


def build_agent_workflow(settings: Settings) -> AgentWorkflow:
    """Construct hybrid Qdrant index, LLM reranker, and a one-agent `AgentWorkflow`."""
    client = qdrant_client.QdrantClient(url=settings.qdrant_url, timeout=120.0)
    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        client=client,
        enable_hybrid=True,
        fastembed_sparse_model=settings.sparse_model,
        batch_size=32,
    )

    embed_model = OpenAIEmbedding(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
    )
    llm = OpenAI(model=settings.llm_model, api_key=settings.openai_api_key, temperature=0.1)

    LISettings.embed_model = embed_model
    LISettings.llm = llm

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )

    reranker = LLMRerank(llm=llm, top_n=5, choice_batch_size=5)
    query_engine = index.as_query_engine(
        similarity_top_k=12,
        vector_store_query_mode="hybrid",
        node_postprocessors=[reranker],
    )

    async def query_knowledge_base(question: str) -> str:
        """Tool: answer using hybrid retrieval + LLM rerank + synthesis (Weave-traced)."""
        return await _weave_aquery(query_engine, question)

    tool = FunctionTool.from_defaults(
        async_fn=query_knowledge_base,
        name="query_knowledge_base",
        description=RAG_TOOL_DESCRIPTION,
    )

    agent = FunctionAgent(
        name="RAGAgent",
        description="Retrieves from the knowledge index and answers user questions.",
        tools=[tool],
        llm=llm,
        system_prompt=RAG_AGENT_SYSTEM,
    )

    return AgentWorkflow(agents=[agent], root_agent="RAGAgent")


async def run_agent_query(workflow: AgentWorkflow, user_message: str) -> str:
    """Run the workflow until completion and return the final assistant text."""
    from llama_index.core.workflow import StopEvent

    handler = workflow.run(user_msg=user_message)
    result = await handler
    if isinstance(result, StopEvent):
        inner = result.result
        if inner is None:
            return ""
        if hasattr(inner, "response") and getattr(inner.response, "content", None):
            return str(inner.response.content)
        return str(inner)
    return str(result)
