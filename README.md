# Aegis-RAG

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-dependency%20manager-261230?style=flat-square&logo=uv&logoColor=white)](https://github.com/astral-sh/uv)
[![Dagster](https://img.shields.io/badge/Dagster-orchestration-3804AB?style=flat-square&logo=dagster&logoColor=white)](https://dagster.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-DC244C?style=flat-square&logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-46BC99?style=flat-square)](https://www.llamaindex.ai/)
[![Phoenix](https://img.shields.io/badge/Arize%20Phoenix-observability-FF6B00?style=flat-square)](https://github.com/Arize-ai/phoenix)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![W&B Weave](https://img.shields.io/badge/W%26B%20Weave-experiments-FFBE00?style=flat-square&logo=weightsandbiases&logoColor=black)](https://wandb.ai/site/weave/)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![pytest](https://img.shields.io/badge/pytest-tests-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](https://pytest.org/)

Hey, this is a **local-first** RAG playground: ingest docs with **Dagster**, store **hybrid** (dense + sparse) vectors in **Qdrant**, answer via **LlamaIndex** + **FastAPI**, and watch things with **Phoenix** and **W&B Weave**. There’s also a **Healer** that can poke Dagster to re-index when eval scores look rough (with a circuit breaker so you don’t burn API credits forever).

## Architecture

```mermaid
flowchart LR
  subgraph ingest [Dagster]
    A[fetch_docs]
    B[chunk_metadata]
    C[upsert_qdrant]
    A --> B --> C
  end
  subgraph store [Qdrant]
    Q[(hybrid vectors)]
  end
  C --> Q
  subgraph api [FastAPI and Weave]
    R[AgentWorkflow]
  end
  R --> Q
  subgraph obs [Phoenix]
    P[evals and traces]
  end
  R --> P
  EV[phoenix_evaluator] --> P
  H[Healer] -->|poll scores| P
  H -->|GraphQL rematerialize| ingest
  H -.->|circuit breaker| X[CRITICAL stop]
```

## Quick start

1. **Copy env**  
   `cp .env.example .env` and drop in a real `OPENAI_API_KEY` (and `WANDB_API_KEY` if you care about Weave).

2. **Deps**  
   `uv sync --all-extras`

3. **Infra** (needs Docker running)  
   `docker compose up -d`  
   That’s Qdrant, Phoenix, and Dagster. FastAPI stays on the host for simplicity.

4. **Index your docs**  
   Put markdown/text under `data/raw_docs` (or set `RAW_DOCS_DIR` / `DOCS_SEED_URLS`). Open Dagster at [http://127.0.0.1:3000](http://127.0.0.1:3000) and materialize **fetch_docs → chunk_metadata → upsert_qdrant**.

5. **Ask questions**  
   From the repo root, with Qdrant reachable at `localhost:6333`:

   `PYTHONPATH=. uv run uvicorn api.main:app --host 127.0.0.1 --port 8000`

   Then `POST /query` with `{"question": "..."}`.

6. **Optional: Healer**  
   `PYTHONPATH=. uv run python -m monitoring.healer_cli`  
   Or set `RUN_HEALER_IN_API=true` if you want it inside the API process.

## When something breaks

- Dagster job name weird? Tweak `DAGSTER_ASSET_JOB_NAME` in `.env`.
- Stopping everything: `docker compose down` (add `-v` if you want to wipe volumes).

That’s it. Have fun, and don’t forget your API key.
