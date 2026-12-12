"""Pytest wrapper ensuring the 55-case eval suite runs and explicitly labels mock runs."""

from evals.cases import build_eval_cases
from evals.run_evals import run_eval_suite


def test_eval_suite_has_at_least_50_cases_and_passes_mock_eval() -> None:
    cases = build_eval_cases()
    assert len(cases) >= 50

    report = run_eval_suite(use_live_embedder=False)
    assert report.total_cases == len(cases)
    assert report.live_llm_accuracy_measured is False
    assert "mock" in report.mode.lower()
    assert report.failed_cases == 0, [r for r in report.results if not r.passed]
