"""Runner for the 55-case Sift eval suite (explicitly labeling mock agent runs)."""

import json
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.agent import ChatRequest, ChatResponse, run_chat_turn
from app.config import Settings
from app.db import JsonJobStore
from app.embeddings import Embedder, LocalEmbedder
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


class EvalCaseResult(BaseModel):
    """Result for a single eval case."""

    case_id: str
    category: str
    passed: bool
    is_mock: bool
    reason: str | None = None


class EvalReport(BaseModel):
    """Aggregate evaluation report with explicit mock labeling."""

    mode: str
    disclaimer: str
    live_llm_accuracy_measured: bool
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    results: list[EvalCaseResult]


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


def run_eval_suite(use_live_embedder: bool = False) -> EvalReport:
    """Execute all eval cases in an isolated temp directory and return an EvalReport."""
    cases = build_eval_cases()
    corpus = build_eval_corpus()
    embedder: Embedder = (
        LocalEmbedder(cache_dir=Path(".cache/fastembed"))
        if use_live_embedder
        else _DeterministicEvalEmbedder()
    )

    results: list[EvalCaseResult] = []
    any_mock = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        job_store = JsonJobStore(tmp_path / "jobs.json")
        job_store.ensure_schema()
        job_store.upsert_jobs(corpus)

        pref_store = JsonPreferenceStore(tmp_path / "prefs.json")
        pref_store.ensure_schema()
        session_store = InMemorySessionStore()

        cfg = Settings(
            use_json_fallback=True,
            jobs_json_path=tmp_path / "jobs.json",
            preferences_json_path=tmp_path / "prefs.json",
            embeddings_npz_path=tmp_path / "embeddings.npz",
            llm_provider="mock",
            openai_api_key="",
        )

        for case in cases:
            last_resp: ChatResponse | None = None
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
            assert last_resp is not None
            any_mock = any_mock or last_resp.is_mock
            failure_reason = _check_case(case, last_resp)
            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=failure_reason is None,
                    is_mock=last_resp.is_mock,
                    reason=failure_reason,
                )
            )

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    mode = (
        "MOCK_AGENT_EVAL (mock planner, NOT live LLM accuracy)"
        if any_mock
        else "LIVE_LLM_EVAL"
    )
    return EvalReport(
        mode=mode,
        disclaimer=(
            "Mock agent eval verifies deterministic tool routing, strict Pydantic v2 schemas, "
            "hybrid search, and memory wiring only — NOT real LLM accuracy."
            if any_mock
            else "Live LLM evaluation results."
        ),
        live_llm_accuracy_measured=not any_mock,
        total_cases=total,
        passed_cases=passed,
        failed_cases=total - passed,
        pass_rate=round(passed / max(total, 1), 4),
        results=results,
    )


def main() -> None:
    """CLI entrypoint to run the 55-case eval suite and print a labeled report."""
    report = run_eval_suite(use_live_embedder=False)
    summary: dict[str, Any] = report.model_dump(exclude={"results"})
    failures = [r.model_dump() for r in report.results if not r.passed]
    summary["failures"] = failures
    print(json.dumps(summary, indent=2))
    if report.failed_cases > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
