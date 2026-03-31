"""FastAPI entrypoint: Weave init, optional Healer background task, routers."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import weave
from fastapi import FastAPI

from api.routes.health import router as health_router
from api.routes.query import router as query_router
from core.settings import get_settings
from monitoring.healer import run_healer_forever

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    weave.init(settings.weave_project)
    healer_task: asyncio.Task[None] | None = None
    if os.getenv("RUN_HEALER_IN_API", "false").lower() in ("1", "true", "yes"):
        healer_task = asyncio.create_task(run_healer_forever(settings))
        logger.info("Healer background task started inside API process")
    yield
    if healer_task:
        healer_task.cancel()
        try:
            await healer_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Aegis-RAG", lifespan=lifespan)
app.include_router(health_router)
app.include_router(query_router)
