"""Regression tests for small safe fixes discovered during codebase review."""

from pathlib import Path

from app.agent import TOOL_DEFINITIONS
from app.embeddings import load_embedding_cache, save_embedding_cache
from app.fetchers.base import parse_datetime
from app.models import JobRecord, SearchFilters
from app.search import lexical_search_jobs, matches_filters, tokenize


def test_parse_datetime_rejects_booleans() -> None:
    assert parse_datetime(True) is None
    assert parse_datetime(False) is None


def test_strict_tool_definitions_require_all_properties() -> None:
    for tool in TOOL_DEFINITIONS:
        params = tool["function"]["parameters"]
        props = set(params.get("properties", {}).keys())
        required = set(params.get("required", []))
        assert required == props, f"{tool['function']['name']} mismatch: {props ^ required}"


def test_load_embedding_cache_closes_file_before_overwrite(tmp_path: Path) -> None:
    import numpy as np

    cache_path = tmp_path / "embeddings.npz"
    save_embedding_cache(
        cache_path,
        {"https://example.com/1": ("hash1", np.array([1.0, 0.0], dtype=np.float32))},
        dim=2,
    )
    loaded, dim = load_embedding_cache(cache_path)
    assert dim == 2
    assert "https://example.com/1" in loaded

    # Immediate replacement must succeed without an open file lock on Windows.
    save_embedding_cache(
        cache_path,
        {
            "https://example.com/1": ("hash1", np.array([1.0, 0.0], dtype=np.float32)),
            "https://example.com/2": ("hash2", np.array([0.0, 1.0], dtype=np.float32)),
        },
        dim=2,
    )
    reloaded, _ = load_embedding_cache(cache_path)
    assert set(reloaded) == {"https://example.com/1", "https://example.com/2"}


def test_tokenize_strips_trailing_punctuation_but_keeps_tech_tokens() -> None:
    tokens = tokenize("Experience with Python, Next.js, C++, C#, and Postgres.")
    assert "python" in tokens
    assert "postgres" in tokens
    assert "postgres." not in tokens
    assert "next.js" in tokens
    assert "c++" in tokens
    assert "c#" in tokens

    job = JobRecord(
        id=1,
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="San Francisco, CA",
        remote=False,
        description="Experience with Postgres.",
        url="https://example.com/1",
        source="greenhouse",
    )
    ranks = lexical_search_jobs([job], "postgres", limit=5)
    assert ranks == {1: 1}


def test_location_aliases_support_usa_and_united_states() -> None:
    sf_job = JobRecord(
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="San Francisco, CA",
        remote=False,
        description="Python services.",
        url="https://example.com/sf",
        source="greenhouse",
    )
    india_job = JobRecord(
        title="Backend Engineer",
        company="TestCo",
        company_type="startup",
        location="Bengaluru, India",
        remote=False,
        description="Python services.",
        url="https://example.com/in",
        source="greenhouse",
    )
    for loc in ("us", "usa", "united states"):
        assert matches_filters(sf_job, SearchFilters(location=loc)) is True
        assert matches_filters(india_job, SearchFilters(location=loc)) is False
