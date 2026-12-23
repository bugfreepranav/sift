"""Pytest tests for the 55-case eval suite, mock labeling, and --live latency harness."""

from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import Settings
from evals.cases import build_eval_cases
from evals.run_evals import (
    compute_latency_stats,
    format_results_markdown,
    run_eval_suite,
    write_results_markdown,
)


def test_eval_suite_has_at_least_50_cases_and_passes_mock_eval() -> None:
    cases = build_eval_cases()
    assert len(cases) >= 50

    report = run_eval_suite(use_live_embedder=False)
    assert report.total_cases == len(cases)
    assert report.live_llm_accuracy_measured is False
    assert report.latency_measured_live is False
    assert "mock" in report.mode.lower()
    assert "mock" in report.latency_label.lower()
    assert report.median_latency_ms >= 0.0
    assert report.p95_latency_ms >= report.median_latency_ms
    assert set(report.category_metrics) == {"search", "agent_tools", "memory", "filtering_edge"}
    assert report.failed_cases == 0, [r for r in report.results if not r.passed]


def test_compute_latency_stats_exact_values() -> None:
    assert compute_latency_stats([]) == (0.0, 0.0, 0.0)
    mean_ms, median_ms, p95_ms = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert mean_ms == 40.0
    assert median_ms == 30.0
    assert p95_ms == 100.0


def test_live_mode_refuses_without_key_and_refuses_writing_mock_results(tmp_path: Path) -> None:
    no_key_cfg = Settings(
        llm_provider="mock",
        openai_api_key="",
        _env_file=None,  # type: ignore[call-arg]
    )
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        run_eval_suite(live=True, settings=no_key_cfg)

    mock_report = run_eval_suite(use_live_embedder=False)
    out_path = tmp_path / "RESULTS.md"
    with pytest.raises(ValueError, match="mock"):
        write_results_markdown(mock_report, output_path=out_path)
    assert not out_path.exists()


def test_live_harness_times_cases_and_formats_markdown_with_fake_agent(tmp_path: Path) -> None:
    fake_live_cfg = Settings(
        llm_provider="openai",
        openai_api_key="test-placeholder-not-real",
        openai_model="gpt-4o-mini",
        _env_file=None,  # type: ignore[call-arg]
    )

    def fake_openai_agent(
        _message: str,
        _history: list[object],
        _prefs: object,
        _executor: object,
        _settings: object,
    ) -> str:
        return "ok"

    with patch("app.agent._run_openai_agent", side_effect=fake_openai_agent):
        report = run_eval_suite(live=True, settings=fake_live_cfg)

    assert report.live_llm_accuracy_measured is True
    assert report.latency_measured_live is True
    assert report.latency_label == "LIVE_LLM_LATENCY_MS"
    assert len(report.results) == 55
    assert all(r.latency_ms >= 0.0 for r in report.results)

    md = format_results_markdown(report, git_commit="deadbeef")
    assert "| **Live LLM Accuracy Measured** | `true` |" in md
    assert "Median p50 Latency (ms)" in md
    assert "p95 Latency (ms)" in md

    out_path = tmp_path / "RESULTS.md"
    write_results_markdown(report, output_path=out_path, git_commit="deadbeef")
    assert out_path.exists()
