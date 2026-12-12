# Sift Deployment Guide

> **Note**: Docker, PostgreSQL, and Redis were not installed in the build environment, so container builds and live multi-container startup have **not** been executed yet (`UNTESTED`).

## 1. Local Full-Stack with Docker Compose

1. Create `.env` from `.env.example` and configure your secrets:
   ```bash
   cp .env.example .env
   ```
   Optional live LLM settings in `.env`:
   - `LLM_PROVIDER=openai`
   - `OPENAI_API_KEY=sk-...`
   - `OPENAI_MODEL=gpt-4o-mini`
   Leave `LLM_PROVIDER=mock` and `OPENAI_API_KEY=` empty to run with the mock planner.

2. Build and start PostgreSQL (`pgvector`), Redis, FastAPI, and Next.js:
   ```bash
   docker compose up -d --build
   ```

3. Run job collection and local embedding indexing into PostgreSQL:
   ```bash
   docker compose --profile ingest run --rm ingest
   ```
   This fetches all verified company boards from `config/companies.yaml`, filters tech roles, upserts into `jobs`, marks removed jobs inactive, and computes 384-d `BAAI/bge-small-en-v1.5` vectors.

4. Verify services:
   - API health: `curl http://localhost:8000/health`
   - Web UI: `http://localhost:3000`

## 2. Local Development Without Docker (Fallback Mode)

1. Backend:
   ```bash
   python -m venv .venv
   # Activate venv, then:
   pip install -r requirements.txt
   python -m app.ingest
   python -m app.embeddings
   uvicorn app.api:app --reload
   ```
   With `USE_JSON_FALLBACK=true` in `.env`, jobs, embeddings, preferences, and feedback persist under `data/`, and session memory runs in-memory.

2. Frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## 3. Production Deployment Checklist

- **Database**: Provision managed PostgreSQL 16+ with the `pgvector` extension enabled; point `DATABASE_URL` to it and set `USE_JSON_FALLBACK=false`.
- **Redis**: Provision managed Redis (TLS `rediss://...` recommended) and set `REDIS_URL`.
- **Secrets**: Inject `OPENAI_API_KEY`, `DATABASE_URL`, and `REDIS_URL` through your platform secret manager (never commit `.env`).
- **CORS & Public URL**:
  - Set `NEXT_PUBLIC_API_URL` at frontend build time to your public API URL (e.g. `https://api.sift.example.com`).
  - Set `CORS_ORIGINS` on the API to your public frontend origin (e.g. `https://sift.example.com`).
- **Scheduled Ingestion**: Configure a recurring cron job (every 6–12 hours) running:
  ```bash
  python -m app.ingest && python -m app.embeddings
  ```
- **Reverse Proxy / TLS**: Terminate HTTPS via Caddy, Nginx, Cloudflare, or your container platform's ingress before exposing ports `8000` and `3000`.
