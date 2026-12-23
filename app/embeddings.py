"""Local embedding generation and incremental vector cache management."""

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from fastembed import TextEmbedding

from app.config import Settings, get_settings
from app.dedupe import canonicalize_url
from app.locks import atomic_replace, get_path_lock
from app.models import JobRecord


class Embedder(Protocol):
    """Protocol for text embedding providers (real local model or test stub)."""

    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages into normalized float vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query into a normalized float vector."""


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 numpy array safely."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


class LocalEmbedder:
    """Free local CPU embedding model powered by fastembed (ONNX Runtime)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path = Path(".cache/fastembed"),
        dim: int = 384,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.dim = dim
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts into L2-normalized vectors."""
        if not texts:
            return []
        model = self._get_model()
        raw = np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32)
        return _normalize_rows(raw).tolist()

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query into an L2-normalized vector."""
        model = self._get_model()
        raw = np.asarray(list(model.query_embed(query)), dtype=np.float32)
        return _normalize_rows(raw)[0].tolist()


@lru_cache(maxsize=1)
def get_local_embedder() -> LocalEmbedder:
    """Return cached LocalEmbedder configured from `.env` settings."""
    cfg = get_settings()
    return LocalEmbedder(
        model_name=cfg.embedding_model,
        cache_dir=cfg.embedding_cache_dir,
        dim=cfg.embedding_dim,
    )


def build_job_embedding_text(job: JobRecord) -> str:
    """Build deterministic text representation of a job for embedding."""
    remote_str = "Remote" if job.remote else "Onsite/Hybrid"
    snippet = job.description[:1500]
    return (
        f"{job.title} | {job.company} ({job.company_type}) | "
        f"{job.location} | {remote_str}\n{snippet}"
    ).strip()


def content_hash(text: str) -> str:
    """Return short SHA-256 hex digest of embedding input text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_embedding_cache(path: Path) -> tuple[dict[str, tuple[str, np.ndarray]], int]:
    """Load cached (url -> (hash, float32 vector)) mapping from compressed npz."""
    if not path.exists():
        return {}, 0
    with np.load(path, allow_pickle=False) as data:
        urls = data["urls"].tolist()
        hashes = data["hashes"].tolist()
        vectors = data["vectors"].astype(np.float32)
    mapping = {
        str(url): (str(h), vectors[idx])
        for idx, (url, h) in enumerate(zip(urls, hashes, strict=True))
    }
    dim = int(vectors.shape[1]) if vectors.ndim == 2 and len(vectors) > 0 else 0
    return mapping, dim


def save_embedding_cache(
    path: Path,
    mapping: dict[str, tuple[str, np.ndarray]],
    dim: int,
) -> None:
    """Persist embedding cache atomically to compressed npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    urls = np.array(list(mapping.keys()), dtype=str)
    hashes = np.array([item[0] for item in mapping.values()], dtype=str)
    if mapping:
        vectors = np.stack([item[1] for item in mapping.values()]).astype(np.float32)
    else:
        vectors = np.zeros((0, dim), dtype=np.float32)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp_name, urls=urls, hashes=hashes, vectors=vectors)
        atomic_replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def index_json_embeddings(
    jobs: list[JobRecord],
    embedder: Embedder,
    cache_path: Path,
) -> tuple[dict[str, np.ndarray], int]:
    """Incrementally embed active jobs missing or changed in local npz cache."""
    with get_path_lock(cache_path):
        cached, cached_dim = load_embedding_cache(cache_path)
        if cached_dim and cached_dim != embedder.dim:
            cached = {}

        # Map canonicalized legacy URLs so URL canonicalization does not force re-embedding.
        by_canon_url: dict[str, tuple[str, tuple[str, np.ndarray]]] = {}
        for raw_url, value in cached.items():
            c_url = canonicalize_url(raw_url)
            if c_url and c_url not in cached and c_url not in by_canon_url:
                by_canon_url[c_url] = (raw_url, value)

        to_embed_urls: list[str] = []
        to_embed_hashes: list[str] = []
        to_embed_texts: list[str] = []
        migrated = False

        for job in jobs:
            text = build_job_embedding_text(job)
            h = content_hash(text)
            entry = cached.get(job.url)
            if entry is None:
                c_url = canonicalize_url(job.url) or job.url
                legacy = by_canon_url.get(c_url)
                if legacy is not None and legacy[1][0] == h:
                    legacy_url, legacy_val = legacy
                    cached[job.url] = legacy_val
                    if legacy_url != job.url:
                        cached.pop(legacy_url, None)
                    entry = legacy_val
                    migrated = True
            if entry is None or entry[0] != h:
                to_embed_urls.append(job.url)
                to_embed_hashes.append(h)
                to_embed_texts.append(text)

        if to_embed_texts:
            vectors = embedder.embed_documents(to_embed_texts)
            for url, h, vec in zip(to_embed_urls, to_embed_hashes, vectors, strict=True):
                cached[url] = (h, np.asarray(vec, dtype=np.float32))
            save_embedding_cache(cache_path, cached, dim=embedder.dim)
        elif migrated:
            save_embedding_cache(cache_path, cached, dim=embedder.dim)

        active_vectors = {
            job.url: cached[job.url][1]
            for job in jobs
            if job.url in cached
        }
        return active_vectors, len(to_embed_texts)


def main() -> None:
    """CLI entrypoint to compute embeddings for all active stored jobs."""
    from app.db import PostgresJobStore, get_job_store

    cfg: Settings = get_settings()
    store = get_job_store(cfg)
    embedder = get_local_embedder()
    active_jobs = store.list_jobs(active_only=True)

    if isinstance(store, PostgresJobStore):
        missing = store.list_missing_embeddings()
        if missing:
            texts = [build_job_embedding_text(job) for job in missing]
            vectors = embedder.embed_documents(texts)
            store.save_embeddings(
                {job.url: vec for job, vec in zip(missing, vectors, strict=True)}
            )
        print(f"Indexed {len(missing)} PostgreSQL jobs (active total: {len(active_jobs)})")
    else:
        _, newly_embedded = index_json_embeddings(active_jobs, embedder, cfg.embeddings_npz_path)
        print(
            f"Indexed {newly_embedded} new/changed JSON jobs "
            f"(active total: {len(active_jobs)}, cache: {cfg.embeddings_npz_path})"
        )


if __name__ == "__main__":
    main()
