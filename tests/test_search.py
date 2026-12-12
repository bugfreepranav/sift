"""Tests for Stage 2 local embeddings, BM25/vector search, RRF fusion, and Postgres DDL."""

from pathlib import Path

import numpy as np

from app.config import Settings
from app.db import JsonJobStore, POSTGRES_SCHEMA_SQL
from app.embeddings import LocalEmbedder, index_json_embeddings
from app.models import JobRecord, SearchFilters
from app.search import hybrid_search, lexical_search_jobs, reciprocal_rank_fusion


class StubEmbedder:
    """Deterministic keyword-projection embedder for fast unit tests."""

    dim = 4

    def _encode(self, text: str) -> list[float]:
        low = text.lower()
        vec = np.array(
            [
                1.0 if any(k in low for k in ("python", "backend", "api", "fastapi")) else 0.0,
                1.0 if any(k in low for k in ("ml", "machine learning", "ai", "llm", "pytorch")) else 0.0,
                1.0 if any(k in low for k in ("kubernetes", "devops", "sre", "terraform")) else 0.0,
                1.0 if any(k in low for k in ("frontend", "react", "typescript", "next.js")) else 0.0,
            ],
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else [0.25, 0.25, 0.25, 0.25]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def _seed_jobs(store: JsonJobStore) -> list[JobRecord]:
    jobs = [
        JobRecord(
            title="Senior Backend Python Engineer",
            company="Sarvam AI",
            company_type="startup",
            location="Bengaluru, India",
            remote=False,
            description="Build FastAPI microservices, Postgres pipelines, and distributed APIs.",
            url="https://example.com/1",
            source="ashby",
        ),
        JobRecord(
            title="Machine Learning Engineer - LLM Inference",
            company="Modal",
            company_type="startup",
            location="Remote",
            remote=True,
            description="Optimize PyTorch GPU inference and LLM serving infrastructure.",
            url="https://example.com/2",
            source="ashby",
        ),
        JobRecord(
            title="Site Reliability Engineer",
            company="GitLab",
            company_type="large",
            location="Remote - India",
            remote=True,
            description="Manage Kubernetes clusters, Terraform modules, and observability.",
            url="https://example.com/3",
            source="greenhouse",
        ),
        JobRecord(
            title="Frontend Engineer (React / Next.js)",
            company="Vercel",
            company_type="startup",
            location="Remote",
            remote=True,
            description="Build TypeScript and Next.js developer tools.",
            url="https://example.com/4",
            source="greenhouse",
        ),
    ]
    store.upsert_jobs(jobs)
    return store.list_jobs(active_only=True)


def test_reciprocal_rank_fusion_combines_and_orders_scores() -> None:
    fused = reciprocal_rank_fusion({1: 1, 2: 3}, {2: 1, 3: 2}, k=60)
    scores = {job_id: score for job_id, score, _, _ in fused}
    assert scores[2] > scores[1]
    assert scores[2] > scores[3]
    assert abs(scores[2] - (1 / 63 + 1 / 61)) < 1e-9


def test_lexical_search_prioritizes_title_match(tmp_path: Path) -> None:
    store = JsonJobStore(tmp_path / "jobs.json")
    jobs = _seed_jobs(store)
    ranks = lexical_search_jobs(jobs, "python backend", limit=10)
    top_id = min(ranks, key=lambda jid: ranks[jid])
    top_job = store.get_job(top_id)
    assert top_job is not None
    assert "Python" in top_job.title


def test_hybrid_search_with_filters_and_cache(tmp_path: Path) -> None:
    store = JsonJobStore(tmp_path / "jobs.json")
    _seed_jobs(store)
    cache_path = tmp_path / "embeddings.npz"
    cfg = Settings(
        use_json_fallback=True,
        jobs_json_path=tmp_path / "jobs.json",
        embeddings_npz_path=cache_path,
    )
    embedder = StubEmbedder()

    results = hybrid_search(
        query="llm pytorch inference",
        store=store,
        embedder=embedder,
        filters=SearchFilters(remote=True, company_type="startup"),
        limit=5,
        settings=cfg,
    )
    assert len(results) >= 1
    assert results[0].job.company == "Modal"
    assert results[0].fts_rank is not None
    assert results[0].vec_rank is not None

    # Location alias check ("India" matches "Bengaluru, India" and "Remote - India").
    india_results = hybrid_search(
        query="kubernetes python",
        store=store,
        embedder=embedder,
        filters=SearchFilters(location="India"),
        limit=5,
        settings=cfg,
    )
    assert len(india_results) == 2
    assert all(
        "india" in r.job.location.lower() or "bengaluru" in r.job.location.lower()
        for r in india_results
    )

    # Incremental embedding cache must skip already embedded jobs.
    _, newly_embedded = index_json_embeddings(
        store.list_jobs(active_only=True),
        embedder,
        cache_path,
    )
    assert newly_embedded == 0


def test_postgres_ddl_includes_tsvector_gin_and_pgvector_hnsw() -> None:
    ddl = POSTGRES_SCHEMA_SQL.format(embedding_dim=384).lower()
    assert "tsvector" in ddl
    assert "using gin (search_tsv)" in ddl
    assert "vector(384)" in ddl
    assert "using hnsw (embedding vector_cosine_ops)" in ddl


def test_local_embedder_produces_normalized_384d_vectors() -> None:
    embedder = LocalEmbedder(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=Path(".cache/fastembed"),
        dim=384,
    )
    doc_vecs = embedder.embed_documents(["Senior Software Engineer Python Distributed Systems"])
    q_vec = embedder.embed_query("python backend developer")
    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 384
    assert len(q_vec) == 384
    assert abs(float(np.linalg.norm(doc_vecs[0])) - 1.0) < 1e-4
    assert abs(float(np.linalg.norm(q_vec)) - 1.0) < 1e-4
