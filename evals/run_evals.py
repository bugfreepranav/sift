"""Runner for the 55-case Sift eval suite with latency metrics and strict mock/live labeling."""

import argparse
import json
import math
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.agent import ChatRequest, ChatResponse, run_chat_turn
from app.config import Settings, get_settings
from app.db import JsonJobStore
from app.embeddings import Embedder, LocalEmbedder, index_json_embeddings
from app.memory import InMemorySessionStore, JsonPreferenceStore
from evals.cases import EvalCase, build_eval_cases, build_eval_corpus


class _DeterministicEvalEmbedder:
    """Fast deterministic keyword-vector embedder for CI/unit eval execution."""

    dim = 12

    _BUCKETS: tuple[tuple[str, ...], ...] = (
        ("python", "fastapi", "backend", "api", "microservices"),
        ("ml", "machine learning", "ai", "llm", "pytorch", "inference", "rlhf"),
        ("kubernetes", "sre", "devops", "terraform", "helm", "observability", "cloud"),
        ("frontend", "react", "next.js", "typescript"),
        ("security", "appsec", "threat", "hardening"),
        ("qa", "sdet", "pytest", "automation", "testing"),
        ("data", "spark", "kafka", "airflow", "etl", "lakehouse", "sql", "scientist"),
        ("rust", "go", "golang", "wireguard", "networking", "kernel", "postgres", "c"),
        ("mobile", "android", "kotlin"),
        ("bengaluru", "bangalore", "pune", "india"),
        ("remote",),
        ("fintech", "payments", "fraud"),
    )

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        vals = [1.0 if any(tok in low for tok in bucket) else 0.0 for bucket in self._BUCKETS]
        sq_sum = sum(v * v for v in vals)
        if sq_sum == 0.0:
            return [1.0 / (self.dim**0.5)] * self.dim
        norm = sq_sum**0.5
        return [v / norm for v in vals]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


class CategoryEvalStats(BaseModel):
    """Per-category pass-rate and latency summary."""

    cases: int
    passed: int
    failed: int
    pass_rate: float
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float


class EvalCaseResult(BaseModel):
    """Result and measured turn execution latency for a single eval case."""

    case_id: str
    category: str
    passed: bool
    is_mock: bool
    latency_ms: float
    reason: str | None = None


class EvalReport(BaseModel):
    """Aggregate evaluation report with explicit mock vs live labeling."""

    mode: str
    disclaimer: str
    live_llm_accuracy_measured: bool
    latency_measured_live: bool
    latency_label: str
    llm_provider: str
    llm_model: str
    embedder_name: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float
    category_metrics: dict[str, CategoryEvalStats]
    results: list[EvalCaseResult]


def compute_latency_stats(latencies_ms: list[float]) -> tuple[float, float, float]:
    """Compute (mean, median, p95) latencies in milliseconds."""
    if not latencies_ms:
        return 0.0, 0.0, 0.0
    ordered = sorted(float(x) for x in latencies_ms)
    mean_val = statistics.mean(ordered)
    median_val = statistics.median(ordered)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    p95_val = ordered[p95_idx]
    return round(mean_val, 3), round(median_val, 3), round(p95_val, 3)


def _check_case(case: EvalCase, resp: ChatResponse) -> str | None:
    tool_names = [t.name for t in resp.tool_calls]
    for expected_tool in case.expected_tools:
        if expected_tool not in tool_names:
            return f"Expected tool '{expected_tool}', got {tool_names}"

    if case.expect_empty_jobs and resp.jobs:
        return f"Expected empty jobs, got {[j.company for j in resp.jobs]}"
    if not case.expect_empty_jobs and case.expected_top_companies:
        companies = [j.company for j in resp.jobs]
        if not any(c in companies for c in case.expected_top_companies):
            return f"Expected one of {case.expected_top_companies}, got {companies}"

    if case.expected_job_ids:
        got_ids = [j.id for j in resp.jobs]
        if not any(jid in got_ids for jid in case.expected_job_ids):
            return f"Expected job ID in {case.expected_job_ids}, got {got_ids}"

    if case.forbidden_companies:
        got_companies = {j.company.lower() for j in resp.jobs}
        for bad in case.forbidden_companies:
            if bad.lower() in got_companies:
                return f"Forbidden company '{bad}' appeared in results"

    if case.expected_remote is not None and resp.jobs:
        if not all(j.remote is case.expected_remote for j in resp.jobs):
            return f"Expected remote={case.expected_remote}, got {[j.remote for j in resp.jobs]}"

    if case.expected_company_type is not None and resp.jobs:
        if not all(j.company_type == case.expected_company_type for j in resp.jobs):
            return (
                f"Expected company_type={case.expected_company_type}, "
                f"got {[j.company_type for j in resp.jobs]}"
            )

    if case.expected_pref_remote is not None:
        if resp.preferences.remote_only is not case.expected_pref_remote:
            return f"Expected pref remote_only={case.expected_pref_remote}"

    if case.expected_pref_company_type is not None:
        if resp.preferences.company_type != case.expected_pref_company_type:
            return f"Expected pref company_type={case.expected_pref_company_type}"

    if case.expected_pref_location is not None:
        if case.expected_pref_location not in resp.preferences.preferred_locations:
            return (
                f"Expected pref location '{case.expected_pref_location}', "
                f"got {resp.preferences.preferred_locations}"
            )

    return None


def _build_category_metrics(results: list[EvalCaseResult]) -> dict[str, CategoryEvalStats]:
    grouped: dict[str, list[EvalCaseResult]] = {}
    for row in results:
        grouped.setdefault(row.category, []).append(row)
    summary: dict[str, CategoryEvalStats] = {}
    for category, rows in grouped.items():
        passed = sum(1 for r in rows if r.passed)
        total = len(rows)
        mean_ms, median_ms, p95_ms = compute_latency_stats([r.latency_ms for r in rows])
        summary[category] = CategoryEvalStats(
            cases=total,
            passed=passed,
            failed=total - passed,
            pass_rate=round(passed / max(total, 1), 4),
            mean_latency_ms=mean_ms,
            median_latency_ms=median_ms,
            p95_latency_ms=p95_ms,
        )
    return summary


def run_eval_suite(
    use_live_embedder: bool = False,
    *,
    live: bool = False,
    settings: Settings | None = None,
) -> EvalReport:
    """Execute all eval cases in isolation and return pass/fail and latency metrics."""
    base_cfg = settings or get_settings()
    if live:
        if base_cfg.llm_provider.lower() != "openai" or not base_cfg.openai_api_key.strip():
            raise RuntimeError(
                "Live eval mode (--live) requires LLM_PROVIDER=openai and a non-empty "
                "OPENAI_API_KEY; refusing to fall back to mock."
            )

    cases = build_eval_cases()
    corpus = build_eval_corpus()
    embedder: Embedder = (
        LocalEmbedder(
            model_name=base_cfg.embedding_model,
            cache_dir=Path(base_cfg.embedding_cache_dir),
            dim=base_cfg.embedding_dim,
        )
        if use_live_embedder
        else _DeterministicEvalEmbedder()
    )
    embedder_name = base_cfg.embedding_model if use_live_embedder else "deterministic-stub"

    results: list[EvalCaseResult] = []
    any_mock = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        job_store = JsonJobStore(tmp_path / "jobs.json")
        job_store.ensure_schema()
        job_store.upsert_jobs(corpus)
        stored_corpus = job_store.list_jobs(active_only=True)

        pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
        pref_store.ensure_schema()
        session_store = InMemorySessionStore()

        cfg = Settings(
            use_json_fallback=True,
            jobs_json_path=tmp_path / "jobs.json",
            preferences_json_path=tmp_path / "prefs.json",
            embeddings_npz_path=tmp_path / "embeddings.npz",
            embedding_model=base_cfg.embedding_model,
            embedding_dim=base_cfg.embedding_dim,
            embedding_cache_dir=base_cfg.embedding_cache_dir,
            llm_provider=base_cfg.llm_provider if live else "mock",
            openai_api_key=base_cfg.openai_api_key if live else "",
            openai_model=base_cfg.openai_model,
        )

        # Warm embedder and corpus vector cache before timing per-case turn latency.
        index_json_embeddings(stored_corpus, embedder, cfg.embeddings_npz_path)
        embedder.embed_query("warmup")

        for case in cases:
            last_resp: ChatResponse | None = None
            t0 = time.perf_counter()
            for idx, message in enumerate(case.turns):
                sess = (
                    f"{case.session_id}-new"
                    if case.use_new_session_on_last_turn and idx == len(case.turns) - 1
                    else case.session_id
                )
                last_resp = run_chat_turn(
                    ChatRequest(
                        user_id=f"{case.case_id}:{case.user_id}",
                        session_id=f"{case.case_id}:{sess}",
                        message=message,
                    ),
                    job_store=job_store,
                    embedder=embedder,
                    pref_store=pref_store,
                    session_store=session_store,
                    settings=cfg,
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            assert last_resp is not None
            any_mock = any_mock or last_resp.is_mock
            if live and last_resp.is_mock:
                raise RuntimeError(
                    f"Case {case.case_id} executed in mock mode during --live run."
                )
            failure_reason = _check_case(case, last_resp)
            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=failure_reason is None,
                    is_mock=last_resp.is_mock,
                    latency_ms=elapsed_ms,
                    reason=failure_reason,
                )
            )

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    mean_ms, median_ms, p95_ms = compute_latency_stats([r.latency_ms for r in results])
    category_metrics = _build_category_metrics(results)
    is_live_run = live and not any_mock

    mode = (
        "LIVE_LLM_EVAL"
        if is_live_run
        else "MOCK_AGENT_EVAL (mock planner, NOT live LLM accuracy)"
    )
    disclaimer = (
        "Live LLM evaluation results measured via time.perf_counter()."
        if is_live_run
        else "Mock agent eval verifies deterministic tool routing, strict Pydantic v2 schemas, "
        "hybrid search, and memory wiring only — accuracy and latency are mock/not live-measured."
    )
    latency_label = (
        "LIVE_LLM_LATENCY_MS"
        if is_live_run
        else "MOCK_HARNESS_OVERHEAD_MS (mock/not live LLM latency)"
    )

    return EvalReport(
        mode=mode,
        disclaimer=disclaimer,
        live_llm_accuracy_measured=is_live_run,
        latency_measured_live=is_live_run,
        latency_label=latency_label,
        llm_provider=cfg.llm_provider if is_live_run else "mock",
        llm_model=cfg.openai_model if is_live_run else "mock-planner",
        embedder_name=embedder_name,
        total_cases=total,
        passed_cases=passed,
        failed_cases=total - passed,
        pass_rate=round(passed / max(total, 1), 4),
        mean_latency_ms=mean_ms,
        median_latency_ms=median_ms,
        p95_latency_ms=p95_ms,
        category_metrics=category_metrics,
        results=results,
    )


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def format_results_markdown(report: EvalReport, git_commit: str | None = None) -> str:
    """Format a measured live EvalReport into evals/RESULTS.md markdown."""
    if not report.live_llm_accuracy_measured or not report.latency_measured_live:
        raise ValueError("Cannot format live RESULTS.md from a mock or unmeasured eval run.")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha = git_commit or _current_git_sha()
    slice_lines = []
    for cat in ("search", "agent_tools", "memory", "filtering_edge"):
        stats = report.category_metrics.get(cat)
        if stats is None:
            continue
        slice_lines.append(
            f"| `{cat}` | {stats.cases} | {stats.passed} | {stats.failed} | "
            f"{stats.pass_rate * 100:.1f}% | {stats.mean_latency_ms:.2f} | "
            f"{stats.median_latency_ms:.2f} | {stats.p95_latency_ms:.2f} |"
        )

    failures = [r for r in report.results if not r.passed]
    failure_block = (
        "\n".join(f"- `{r.case_id}`: {r.reason}" for r in failures)
        if failures
        else "- None (all cases passed)."
    )
    return "\n".join(
        [
            "# Sift Agent Evaluation Results",
            "",
            f"> **Status: MEASURED LIVE RUN (`{now_utc}`).**",
            "",
            "---",
            "",
            "## Run Metadata",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| **Date (UTC)** | `{now_utc}` |",
            f"| **Git Commit** | `{sha}` |",
            f"| **LLM Provider & Model** | `{report.llm_provider} / {report.llm_model}` |",
            f"| **Embedder** | `{report.embedder_name}` |",
            f"| **Eval Suite & Case Count** | `{report.total_cases}` cases (`evals/cases.py`) |",
            "| **Baseline Definition** | Deterministic 16-job corpus (`build_eval_corpus()` in `evals/cases.py`). |",
            "| **Latency Measurement Method** | Wall-clock `time.perf_counter()` per case (`run_chat_turn()` turns), excluding one-time embedder warmup and corpus pre-indexing; mean, median (p50), and nearest-rank p95 in ms. |",
            "| **Live LLM Accuracy Measured** | `true` |",
            "",
            "---",
            "",
            "## Metrics Table",
            "",
            "| Slice | Cases | Passed | Failed | Pass Rate | Mean Latency (ms) | Median p50 Latency (ms) | p95 Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| **Overall** | {report.total_cases} | {report.passed_cases} | {report.failed_cases} | "
                f"{report.pass_rate * 100:.1f}% | {report.mean_latency_ms:.2f} | "
                f"{report.median_latency_ms:.2f} | {report.p95_latency_ms:.2f} |"
            ),
            *slice_lines,
            "",
            "### Failure Breakdown",
            failure_block,
            "",
        ]
    )


def write_results_markdown(
    report: EvalReport,
    output_path: Path = Path("evals/RESULTS.md"),
    git_commit: str | None = None,
) -> None:
    """Persist RESULTS.md ONLY when report came from an authentic live LLM run."""
    content = format_results_markdown(report, git_commit=git_commit)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")


def main() -> None:
    """CLI entrypoint to run the 55-case eval suite with explicit mock vs live reporting."""
    parser = argparse.ArgumentParser(description="Run Sift 55-case agent & search evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run against configured live OpenAI key instead of mock planner.",
    )
    parser.add_argument(
        "--live-embedder",
        action="store_true",
        help="Use local BAAI/bge-small-en-v1.5 embedder instead of deterministic eval stub.",
    )
    parser.add_argument(
        "--write-results",
        type=Path,
        nargs="?",
        const=Path("evals/RESULTS.md"),
        default=None,
        help="Write measured live results markdown (allowed ONLY with --live).",
    )
    args = parser.parse_args()

    if args.write_results is not None and not args.live:
        raise SystemExit(
            "Error: --write-results requires --live with a configured LLM key; refusing to write mock numbers."
        )

    try:
        report = run_eval_suite(
            use_live_embedder=args.live_embedder,
            live=args.live,
        )
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    if args.write_results is not None:
        write_results_markdown(report, output_path=args.write_results)

    summary: dict[str, Any] = report.model_dump(exclude={"results"})
    summary["failures"] = [r.model_dump() for r in report.results if not r.passed]
    print(json.dumps(summary, indent=2))
    if report.failed_cases > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
