"""Hybrid search combining lexical search, local vector search, and RRF."""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from app.config import Settings, get_settings
from app.db import JobStore, PostgresJobStore
from app.embeddings import Embedder, get_local_embedder, index_json_embeddings
from app.models import JobRecord, SearchFilters, SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.-]*", re.IGNORECASE)

_LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "india": ("india", "bengaluru", "bangalore", "hyderabad", "pune", "mumbai", "gurgaon", "gurugram", "noida", "chennai", "delhi"),
    "bengaluru": ("bengaluru", "bangalore"),
    "bangalore": ("bangalore", "bengaluru"),
    "gurgaon": ("gurgaon", "gurugram"),
    "gurugram": ("gurugram", "gurgaon"),
    "us": ("united states", "usa", "us", "san francisco", "new york", "seattle", "austin", "boston", "california"),
}


def location_aliases(location: str) -> tuple[str, ...]:
    """Return lowercase canonical aliases for a location filter string."""
    needle = location.strip().lower()
    if not needle:
        return ()
    return _LOCATION_ALIASES.get(needle, (needle,))


def build_location_pattern(location: str) -> re.Pattern[str] | None:
    """Compile a case-insensitive whole-word regex for a location and its aliases."""
    aliases = location_aliases(location)
    if not aliases:
        return None
    joined = "|".join(re.escape(alias) for alias in aliases)
    return re.compile(rf"(?<!\w)(?:{joined})(?!\w)", re.IGNORECASE)


def build_postgres_location_regex(location: str) -> str | None:
    """Build a PostgreSQL POSIX regex matching whole-word location tokens."""
    aliases = location_aliases(location)
    if not aliases:
        return None
    joined = "|".join(re.escape(alias) for alias in aliases)
    return rf"(^|[^[:alnum:]_])({joined})($|[^[:alnum:]_])"


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase searchable terms."""
    return _TOKEN_RE.findall(text.lower())


def matches_filters(job: JobRecord, filters: SearchFilters | None) -> bool:
    """Return True if a job satisfies structured search constraints."""
    if not job.is_active:
        return False
    if filters is None:
        return True
    if filters.remote is not None and job.remote != filters.remote:
        return False
    if filters.company_type is not None and job.company_type != filters.company_type:
        return False
    if filters.source is not None and job.source != filters.source:
        return False
    if filters.company and filters.company.strip().lower() not in job.company.lower():
        return False
    if filters.location:
        pattern = build_location_pattern(filters.location)
        if pattern and not pattern.search(job.location):
            return False
    return True


def reciprocal_rank_fusion(
    lexical_ranks: dict[int, int],
    vector_ranks: dict[int, int],
    k: int = 60,
) -> list[tuple[int, float, int | None, int | None]]:
    """Merge ranked ID maps using Reciprocal Rank Fusion: 1 / (k + rank)."""
    all_ids = set(lexical_ranks) | set(vector_ranks)
    scored: list[tuple[int, float, int | None, int | None]] = []
    for job_id in all_ids:
        l_rank = lexical_ranks.get(job_id)
        v_rank = vector_ranks.get(job_id)
        score = (1.0 / (k + l_rank) if l_rank is not None else 0.0) + (
            1.0 / (k + v_rank) if v_rank is not None else 0.0
        )
        scored.append((job_id, score, l_rank, v_rank))
    scored.sort(key=lambda item: (-item[1], -item[0]))
    return scored


def lexical_search_jobs(
    jobs: list[JobRecord],
    query: str,
    limit: int = 100,
) -> dict[int, int]:
    """Rank jobs by weighted BM25 over title, company, location, and description."""
    query_terms = list(dict.fromkeys(tokenize(query)))
    if not query_terms or not jobs:
        return {}

    doc_tokens: list[tuple[int, Counter[str], int]] = []
    df: Counter[str] = Counter()
    total_len = 0

    for job in jobs:
        if job.id is None:
            continue
        title_tokens = tokenize(job.title) * 3
        company_tokens = tokenize(job.company) * 2
        location_tokens = tokenize(job.location) * 2
        desc_tokens = tokenize(job.description[:2500])
        combined = title_tokens + company_tokens + location_tokens + desc_tokens
        counts = Counter(combined)
        doc_len = len(combined)
        total_len += doc_len
        doc_tokens.append((job.id, counts, doc_len))
        for term in query_terms:
            if counts[term] > 0:
                df[term] += 1

    if not doc_tokens:
        return {}

    n_docs = len(doc_tokens)
    avgdl = max(total_len / n_docs, 1.0)
    k1 = 1.5
    b = 0.75

    scores: list[tuple[int, float]] = []
    for job_id, counts, doc_len in doc_tokens:
        score = 0.0
        for term in query_terms:
            tf = counts[term]
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        if score > 0.0:
            scores.append((job_id, score))

    scores.sort(key=lambda item: (-item[1], -item[0]))
    return {job_id: rank for rank, (job_id, _) in enumerate(scores[:limit], start=1)}


def vector_search_jobs(
    jobs: list[JobRecord],
    embeddings_by_url: dict[str, np.ndarray],
    query_vector: list[float] | np.ndarray,
    limit: int = 100,
) -> tuple[dict[int, int], dict[int, float]]:
    """Rank jobs by cosine similarity against a normalized query vector."""
    q = np.asarray(query_vector, dtype=np.float32)
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q = q / norm

    eligible: list[JobRecord] = []
    vectors: list[np.ndarray] = []
    for job in jobs:
        if job.id is None:
            continue
        vec = embeddings_by_url.get(job.url)
        if vec is not None:
            eligible.append(job)
            vectors.append(vec)

    if not eligible:
        return {}, {}

    matrix = np.stack(vectors).astype(np.float32)
    sims = matrix @ q
    order = np.argsort(-sims)[:limit]
    ranks: dict[int, int] = {}
    sim_scores: dict[int, float] = {}
    for rank, idx in enumerate(order, start=1):
        job_id = int(eligible[int(idx)].id or 0)
        ranks[job_id] = rank
        sim_scores[job_id] = float(sims[int(idx)])
    return ranks, sim_scores


def hybrid_search(
    query: str,
    store: JobStore,
    embedder: Embedder | None = None,
    filters: SearchFilters | None = None,
    limit: int = 20,
    rrf_k: int = 60,
    query_vector: list[float] | None = None,
    settings: Settings | None = None,
) -> list[SearchResult]:
    """Run hybrid lexical + vector search merged with Reciprocal Rank Fusion."""
    cfg = settings or get_settings()
    cleaned_query = query.strip()
    active_embedder = embedder or get_local_embedder()

    effective_qvec = query_vector
    if effective_qvec is None and cleaned_query:
        effective_qvec = active_embedder.embed_query(cleaned_query)

    if isinstance(store, PostgresJobStore):
        return store.hybrid_search(
            query=cleaned_query,
            query_vector=effective_qvec,
            filters=filters,
            limit=limit,
            rrf_k=rrf_k,
        )

    all_jobs = store.list_jobs(active_only=True)
    filtered_jobs = [job for job in all_jobs if matches_filters(job, filters)]
    if not filtered_jobs:
        return []

    if not cleaned_query and effective_qvec is None:
        return [SearchResult(job=job, score=1.0) for job in filtered_jobs[:limit]]

    candidate_limit = max(limit * 5, 100)
    lexical_ranks = (
        lexical_search_jobs(filtered_jobs, cleaned_query, limit=candidate_limit)
        if cleaned_query
        else {}
    )

    vector_ranks: dict[int, int] = {}
    sim_scores: dict[int, float] = {}
    if effective_qvec is not None:
        cache_path = Path(cfg.embeddings_npz_path)
        embeddings_by_url, _ = index_json_embeddings(filtered_jobs, active_embedder, cache_path)
        vector_ranks, sim_scores = vector_search_jobs(
            filtered_jobs,
            embeddings_by_url,
            effective_qvec,
            limit=candidate_limit,
        )

    by_id = {job.id: job for job in filtered_jobs if job.id is not None}

    if lexical_ranks and vector_ranks:
        fused = reciprocal_rank_fusion(lexical_ranks, vector_ranks, k=rrf_k)
        return [
            SearchResult(job=by_id[jid], score=score, fts_rank=l_rank, vec_rank=v_rank)
            for jid, score, l_rank, v_rank in fused[:limit]
            if jid in by_id
        ]
    if vector_ranks:
        ordered = sorted(vector_ranks.items(), key=lambda item: item[1])[:limit]
        return [
            SearchResult(
                job=by_id[jid],
                score=sim_scores.get(jid, 0.0),
                vec_rank=rank,
            )
            for jid, rank in ordered
            if jid in by_id
        ]
    ordered_lex = sorted(lexical_ranks.items(), key=lambda item: item[1])[:limit]
    return [
        SearchResult(
            job=by_id[jid],
            score=1.0 / (rrf_k + rank),
            fts_rank=rank,
        )
        for jid, rank in ordered_lex
        if jid in by_id
    ]
