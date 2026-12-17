"""Deterministic Precision@10 ranking report across the 12 ranking test cases."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.db import JobStore, JsonJobStore
from app.embeddings import Embedder, get_local_embedder
from app.filters import is_tech_role
from app.search import hybrid_search
from evals.ranking_cases import RANKING_CASES, RankingCase


def _has_any_keyword(title: str, keywords: tuple[str, ...]) -> bool:
    for kw in keywords:
        if re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", title, re.IGNORECASE):
            return True
    return False


def is_title_relevant(title: str, case: RankingCase) -> bool:
    """Return True if title matches a good keyword and contains no disallowed keyword."""
    if _has_any_keyword(title, case.bad_title_keywords):
        return False
    return _has_any_keyword(title, case.good_title_keywords)


class _FilteredStore:
    """In-memory view applying current is_tech_role() filter to stored jobs."""

    backend_name = "filtered_json"

    def __init__(self, base: JobStore) -> None:
        self._base = base

    def ensure_schema(self) -> None:
        return None

    def list_jobs(self, active_only: bool = True, limit: int | None = None) -> list[Any]:
        jobs = [
            job
            for job in self._base.list_jobs(active_only=active_only)
            if is_tech_role(job.title)
        ]
        return jobs[:limit] if limit is not None else jobs


def evaluate_ranking(
    store: JobStore,
    embedder: Embedder,
    settings: Settings,
    k_top: int = 10,
    rrf_k: int = 20,
    lexical_weight: float = 1.3,
    apply_current_filter: bool = False,
    **search_kwargs: Any,
) -> dict[str, Any]:
    """Compute rule-based Precision@10 per query and overall average."""
    active_store: Any = _FilteredStore(store) if apply_current_filter else store
    per_query: list[dict[str, Any]] = []

    for case in RANKING_CASES:
        results = hybrid_search(
            query=case.query,
            store=active_store,
            embedder=embedder,
            limit=k_top,
            rrf_k=rrf_k,
            lexical_weight=lexical_weight,
            settings=settings,
            **search_kwargs,
        )
        hits = 0
        titles: list[dict[str, Any]] = []
        for item in results[:k_top]:
            rel = is_title_relevant(item.job.title, case)
            if rel:
                hits += 1
            titles.append(
                {
                    "id": item.job.id,
                    "title": item.job.title,
                    "company": item.job.company,
                    "relevant": rel,
                    "fts_rank": item.fts_rank,
                    "vec_rank": item.vec_rank,
                }
            )
        p_at_k = hits / float(k_top)
        per_query.append(
            {
                "query": case.query,
                "hits": hits,
                "k": k_top,
                "precision_at_10": round(p_at_k, 4),
                "top_titles": titles,
            }
        )

    avg_p10 = sum(row["precision_at_10"] for row in per_query) / len(per_query)
    return {
        "k": k_top,
        "rrf_k": rrf_k,
        "lexical_weight": lexical_weight,
        "apply_current_filter": apply_current_filter,
        "num_queries": len(per_query),
        "average_precision_at_10": round(avg_p10, 4),
        "queries": per_query,
    }


def print_report(report: dict[str, Any]) -> None:
    """Print readable per-query Precision@10 table and average."""
    print(
        f"=== Sift Ranking Report (P@{report['k']}, rrf_k={report['rrf_k']}, "
        f"bm25_weight={report.get('lexical_weight', 1.0)}) ==="
    )
    for row in report["queries"]:
        print(f"  {row['query']:30s} -> P@10 = {row['precision_at_10']:.2f} ({row['hits']}/{row['k']})")
    print(f"AVERAGE Precision@10: {report['average_precision_at_10']:.4f}")


def main() -> None:
    """CLI entrypoint to run ranking report and optionally save JSON."""
    parser = argparse.ArgumentParser(description="Evaluate Precision@10 across 12 queries.")
    parser.add_argument("--save", type=Path, default=None, help="Path to write JSON report.")
    parser.add_argument("--rrf-k", type=int, default=20, help="RRF k constant.")
    parser.add_argument("--bm25-weight", type=float, default=1.3, help="Lexical RRF weight.")
    parser.add_argument(
        "--apply-current-filter",
        action="store_true",
        help="Re-apply current app.filters.is_tech_role() on active jobs.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    store = JsonJobStore(cfg.jobs_json_path)
    embedder = get_local_embedder()
    report = evaluate_ranking(
        store=store,
        embedder=embedder,
        settings=cfg,
        rrf_k=args.rrf_k,
        lexical_weight=args.bm25_weight,
        apply_current_filter=args.apply_current_filter,
    )
    print_report(report)
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to {args.save}")


if __name__ == "__main__":
    main()
