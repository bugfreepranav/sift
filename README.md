# Sift

Sift is a tech job-matching platform prioritising startups and India/remote engineering roles.

## Architecture (Stages 1–8)
- `app/fetchers/` (`base.py`, `greenhouse.py`, `lever.py`, `ashby.py`) — Public ATS JSON API fetchers with retries, timeouts, polite delays, HTML cleaning, and normalization.
- `app/models.py` & `app/config.py` — Pydantic v2 domain models and `.env` settings.
- `app/filters.py` — Tech role filter (keeps software, SDE, data, ML, DevOps, security, QA; excludes sales, HR, finance, non-software engineering).
- `app/db.py` — PostgreSQL (`pgvector` HNSW + `tsvector` GIN) storage and hybrid RRF search, plus atomic `data/jobs.json` fallback when Docker/PostgreSQL is unavailable.
- `app/embeddings.py` — Local `BAAI/bge-small-en-v1.5` embedding generator and incremental cache (`python -m app.embeddings`).
- `app/search.py` — Hybrid search combining lexical (`tsvector`/BM25) + dense vector similarity merged via Reciprocal Rank Fusion (`RRF`).
- `app/memory.py` — Lasting user preferences (PostgreSQL / JSON fallback) and session memory (Redis / in-memory fallback).
- `app/agent.py` — Chat agent with strict Pydantic v2 tools (`MockAgentPlanner` when `OPENAI_API_KEY` is unset).
- `app/personalization.py` — Rocchio relevance feedback from clicks, saves, dismissals, and dwell time.
- `app/api.py` — FastAPI server (`/health`, `/jobs`, `/jobs/search`, `/jobs/{job_id}`, `/chat`, `/preferences/{user_id}`, `/sessions/{session_id}`, `/feedback`).
- `app/ingest.py` — Ingestion CLI (`python -m app.ingest`).
- `config/companies.yaml` — 34 live-verified companies across Greenhouse, Lever, and Ashby.
- `evals/` & `.github/workflows/ci.yml` — 55-case eval suite (explicitly labeled as mock when run without an LLM key) and CI workflow.
- `frontend/` — Next.js App Router chat + hybrid job search UI with click/dwell feedback.
- `Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `DEPLOYMENT.md` — Full multi-service container setup and deployment guide.

## Quickstart

See [DEPLOYMENT.md](DEPLOYMENT.md) for both Docker Compose and local fallback instructions.

```bash
cp .env.example .env
pip install -r requirements.txt
python -m app.ingest
python -m app.embeddings
uvicorn app.api:app --reload
```

Run tests & evals:
```bash
pytest -v
python -m evals.run_evals
```
