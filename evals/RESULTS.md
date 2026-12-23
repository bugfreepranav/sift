# Sift Agent Evaluation Results

> **Status: NO MEASURED LIVE RUN COMMITTED YET.**
>
> As of this commit, no LLM API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`, or `GROQ_API_KEY`) is configured in the environment or `.env` (`LLM_PROVIDER=mock`). No fabricated or mock numbers are reported as live LLM accuracy below.

---

## Run Metadata (Template — Fill After Live Run)

| Field | Value |
|---|---|
| **Date (UTC)** | `<YYYY-MM-DDTHH:MM:SSZ>` |
| **Git Commit** | `<commit SHA>` |
| **LLM Provider & Model** | `<e.g., openai / gpt-4o-mini>` |
| **Embedder** | `<e.g., BAAI/bge-small-en-v1.5 (local fastembed) or deterministic>` |
| **Eval Suite & Case Count** | `55` cases (`evals/cases.py`: `search` 20, `agent_tools` 15, `memory` 10, `filtering_edge` 10) |
| **Baseline Definition** | Deterministic 16-job corpus (`build_eval_corpus()` in `evals/cases.py`); mock planner (`LLM_PROVIDER=mock`) only verifies tool routing, strict Pydantic v2 schemas, hybrid search, and memory wiring — **not** real LLM accuracy. |
| **Latency Measurement Method** | `<e.g., wall-clock time.perf_counter() per turn inside run_chat_turn(), excluding one-time embedder model load; report mean, p50, and p95 in ms>` |
| **Live LLM Accuracy Measured** | `false` (change to `true` after live run) |

---

## Metrics Table (Template — Fill With Measured Output Only)

| Slice | Cases | Passed | Failed | Pass Rate | Mean Latency (ms) | p50 Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 55 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `search` | 20 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `agent_tools` | 15 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `memory` | 10 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |
| `filtering_edge` | 10 | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` | `<TBD>` |

### Failure Breakdown
- `<List failing case_id values and failure reasons from the live run here, or "None" if 55/55 passed.>`

---

## What Is Missing / Required From Pranav for a Real Run

1. **LLM API Key & Provider Config in `.env`**:
   - Set `LLM_PROVIDER=openai` (the live client implemented in `app/agent.py` via `_run_openai_agent`).
   - Set `OPENAI_API_KEY` (valid, funded API key — never commit `.env`).
   - Optionally set `OPENAI_MODEL` (defaults to `gpt-4o-mini`).
2. **Running Live Evaluation (`evals/run_evals.py`)**:
   - `evals/run_evals.py` supports `--live` (failing fast if `OPENAI_API_KEY` is missing), `--live-embedder`, per-case `time.perf_counter()` timing (`mean` / `median` p50 / `p95` ms), and `--write-results` (writing this file only when a real live run executes).
   - Once configured, run:
     ```bash
     python -m evals.run_evals --live --live-embedder --write-results
     ```
