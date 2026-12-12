# Sift — Morning Progress Report

> Updated after **Stage 1 (Job Collection Pipeline)**. Subsequent stages will append/update below as completed.

## Environment Status
- **Python**: `3.13.9` (`.venv` created inside repo)
- **Node.js / npm**: `v24.22.1` / `11.19.1`
- **Docker / PostgreSQL / Redis**: Not installed locally — full PostgreSQL (`pgvector`) code and `docker-compose.yml` are implemented and marked **UNTESTED** against a live container; local runtime uses the `data/jobs.json` fallback as requested.

---

## Stage 1 — Job Collection Pipeline (DONE — local JSON fallback verified; Postgres live connection UNTESTED)

### What Was Built
- `app/fetchers/` (`base.py`, `greenhouse.py`, `lever.py`, `ashby.py`) — Public ATS API fetchers with bounded retries, timeouts, polite delays, HTML entity unescaping + tag stripping, remote detection, and datetime normalization.
- `app/models.py` & `app/config.py` — Pydantic v2 schemas and `.env` settings loader (`.env.example` committed; `.env` kept untracked).
- `app/filters.py` — Tech role filter keeping software, SDE, data, ML/AI, DevOps/SRE, security, QA, and technical staff roles while excluding sales, HR/recruiting, finance, legal, marketing, and non-software engineering.
- `app/db.py` — PostgreSQL + `pgvector` schema and URL-based upsert / safe inactive marking (`PostgresJobStore`, **UNTESTED** without Docker/Postgres) plus atomic local JSON store (`JsonJobStore` writing `data/jobs.json`).
- `app/ingest.py` — Orchestrator (`python -m app.ingest`) that isolates company failures and marks missing jobs inactive only when a company's board fetch succeeded.
- `config/companies.yaml` — 34 live-verified companies across Greenhouse (12), Lever (6), and Ashby (16), including startups and companies hiring in India or remotely (28 startups, 6 large).
- `tests/` — Real sample fixtures in `tests/fixtures/` and 33 unit/pipeline tests covering parsing, filtering, duplicate URLs, retries, failure isolation, and inactive marking.
- `docker-compose.yml`, `requirements.txt` (pinned `==`), `AGENTS.md`, `README.md`.

### Commands Run & Observed Results
1. `.\.venv\Scripts\python.exe -m pytest -q` -> **33 passed in 1.85s**
2. `.\.venv\Scripts\python.exe -m app.ingest` (live run against all 34 boards):
   - Companies attempted: **34** | Succeeded: **34** | Failed: **0**
   - Raw jobs fetched: **4,864**
   - Tech roles kept (active in `data/jobs.json`): **2,049** (excluded: **2,815**)
   - By source: Greenhouse **1,433**, Ashby **398**, Lever **218**
   - By company type: Startup **949**, Large **1,100**
   - Remote roles: **515** | India-location roles: **147**
   - Second run verified idempotent upsert (`updated: 2049`, `inserted: 0`) and deactivated 41 filtered-out roles (`deactivated: 41`).

### Failures / Untested Items
- **0** fetcher failures during live ingestion.
- **PostgreSQL live execution (`PostgresJobStore`)**: **UNTESTED** (Docker and local PostgreSQL are not installed).

### Your Next Steps (when ready to run with Docker)
1. Install/start Docker Desktop, then run `docker compose up -d db`.
2. Set `USE_JSON_FALLBACK=false` in `.env` and run `python -m app.ingest` to populate PostgreSQL.
