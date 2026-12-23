"""Canonical keys, URL normalization, and completeness-aware job deduplication."""

import re
import unicodedata
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.models import JobRecord

_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)
_MULTI_SLASH_RE = re.compile(r"/+")

TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "_hsenc",
        "_hsmi",
        "__s",
        "dclid",
        "fbclid",
        "gbraid",
        "gclid",
        "gh_src",
        "hsctatracking",
        "igshid",
        "lever-origin",
        "lever-source",
        "mc_cid",
        "mc_eid",
        "msclkid",
        "oly_anon_id",
        "oly_enc_id",
        "ref",
        "referrer",
        "si",
        "source",
        "src",
        "trk",
        "trkinfo",
        "wbraid",
        "yclid",
    }
)


def _is_tracking_param(name: str) -> bool:
    """Return True if a query parameter is a known tracking/attribution tag."""
    key = name.strip().casefold()
    return key.startswith("utm_") or key in TRACKING_QUERY_PARAMS


def _normalize_netloc(scheme: str, netloc: str) -> str:
    """Lowercase netloc and strip standard default ports for http/https."""
    lowered = netloc.strip().casefold()
    if scheme == "http" and lowered.endswith(":80"):
        return lowered[:-3]
    if scheme == "https" and lowered.endswith(":443"):
        return lowered[:-4]
    return lowered


def canonicalize_url(url: str | None) -> str:
    """Normalize URL casing, trailing slashes, fragments, and tracking params."""
    if not url:
        return ""
    cleaned = url.strip()
    if not cleaned:
        return ""

    parts = urlsplit(cleaned)
    scheme = parts.scheme.casefold()
    netloc = _normalize_netloc(scheme, parts.netloc) if parts.netloc else ""

    path = _MULTI_SLASH_RE.sub("/", parts.path) if parts.path else ""
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    kept_params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=False)
        if not _is_tracking_param(key)
    ]
    kept_params.sort(key=lambda pair: (pair[0].casefold(), pair[0], pair[1]))
    query = urlencode(kept_params, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def normalize_key_text(text: str | None) -> str:
    """Normalize whitespace, case, Unicode, and punctuation for key matching."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return _NON_WORD_RE.sub(" ", normalized).strip()


def normalize_location_key(location: str | None) -> str:
    """Normalize location text, collapsing missing/'Unspecified' to empty string."""
    cleaned = normalize_key_text(location)
    return "" if cleaned == "unspecified" else cleaned


def _normalize_external_id(external_id: str | None) -> str:
    """Normalize ATS external job ID for exact per-company matching."""
    if not external_id:
        return ""
    return unicodedata.normalize("NFKC", external_id).strip().casefold()


def canonical_job_key(job: JobRecord) -> tuple[str, ...]:
    """Build primary canonical identity key for a JobRecord."""
    company = normalize_key_text(job.company)
    title = normalize_key_text(job.title)
    location = normalize_location_key(job.location)
    if company and title:
        return ("ctl", company, title, location)

    ext_id = _normalize_external_id(job.external_id)
    if ext_id:
        return ("ext", job.source, company, ext_id)

    canon_url = canonicalize_url(job.url)
    if canon_url:
        return ("url", canon_url)

    return ("empty",)


def job_match_keys(job: JobRecord) -> list[tuple[str, ...]]:
    """Return all reliable candidate keys used to cluster duplicate postings."""
    keys: list[tuple[str, ...]] = []

    canon_url = canonicalize_url(job.url)
    if canon_url:
        keys.append(("url", canon_url))

    company = normalize_key_text(job.company)
    ext_id = _normalize_external_id(job.external_id)
    if ext_id:
        keys.append(("ext", job.source, company, ext_id))

    title = normalize_key_text(job.title)
    location = normalize_location_key(job.location)
    if company and title:
        keys.append(("ctl", company, title, location))

    return keys


def job_completeness_score(job: JobRecord) -> int:
    """Score persisted field completeness (higher means more complete record)."""
    score = 0
    if job.description.strip():
        score += 2
    if normalize_location_key(job.location):
        score += 2
    if job.posted_at is not None:
        score += 1
    if normalize_key_text(job.title):
        score += 1
    if normalize_key_text(job.company):
        score += 1
    if canonicalize_url(job.url):
        score += 1
    return score


def _metadata_score(job: JobRecord) -> int:
    """Score optional metadata fields used only as late tie-breakers."""
    score = 0
    if job.department and job.department.strip():
        score += 1
    if _normalize_external_id(job.external_id):
        score += 1
    return score


def _to_epoch(dt: datetime | None) -> float:
    """Convert aware/naive datetime to UTC epoch seconds, or -inf when missing."""
    if dt is None:
        return float("-inf")
    aware = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return aware.timestamp()


def _job_rank_key(job: JobRecord, index: int) -> tuple[int, int, float, int, int, float, int]:
    """Deterministic total-order rank key favoring active, complete, newest records."""
    return (
        1 if job.is_active else 0,
        job_completeness_score(job),
        _to_epoch(job.posted_at),
        len(job.description.strip()),
        _metadata_score(job),
        _to_epoch(job.last_seen_at),
        index,
    )


def _merge_cluster_winner(
    members: list[tuple[tuple[int, int, float, int, int, float, int], JobRecord]],
    *,
    normalize_urls: bool,
) -> JobRecord:
    """Pick the highest-ranked record and backfill any missing fields from siblings."""
    ordered = sorted(members, key=lambda item: item[0], reverse=True)
    winner = ordered[0][1]
    updates: dict[str, object] = {}

    winner_url = canonicalize_url(winner.url)
    if normalize_urls and winner_url and winner_url != winner.url:
        updates["url"] = winner_url
    elif not winner_url:
        for _, sibling in ordered[1:]:
            sib_url = canonicalize_url(sibling.url) if normalize_urls else sibling.url.strip()
            if sib_url:
                updates["url"] = sib_url
                break

    if not winner.description.strip():
        for _, sibling in ordered[1:]:
            if sibling.description.strip():
                updates["description"] = sibling.description
                break

    if not normalize_location_key(winner.location):
        for _, sibling in ordered[1:]:
            if normalize_location_key(sibling.location):
                updates["location"] = sibling.location
                break

    if winner.posted_at is None:
        for _, sibling in ordered[1:]:
            if sibling.posted_at is not None:
                updates["posted_at"] = sibling.posted_at
                break

    if not (winner.department and winner.department.strip()):
        for _, sibling in ordered[1:]:
            if sibling.department and sibling.department.strip():
                updates["department"] = sibling.department
                break

    if not _normalize_external_id(winner.external_id):
        for _, sibling in ordered[1:]:
            if _normalize_external_id(sibling.external_id):
                updates["external_id"] = sibling.external_id
                break

    return winner.model_copy(update=updates) if updates else winner


def deduplicate_jobs(
    jobs: list[JobRecord],
    *,
    normalize_urls: bool = True,
) -> list[JobRecord]:
    """Deduplicate jobs by canonical URL, external ID, and normalized key.

    Groups duplicates/near-duplicates sharing any canonical match key, merges any
    bridging clusters, and keeps the most complete and newest record per cluster.
    """
    if not jobs:
        return []

    key_to_cluster: dict[tuple[str, ...], int] = {}
    clusters: dict[int, list[tuple[tuple[int, int, float, int, int, float, int], JobRecord]]] = {}
    cluster_keys: dict[int, set[tuple[str, ...]]] = {}
    next_cluster_id = 0

    for index, job in enumerate(jobs):
        keys = job_match_keys(job)
        if not keys:
            keys = [("idx", str(index))]

        matched = sorted({key_to_cluster[k] for k in keys if k in key_to_cluster})
        if not matched:
            cid = next_cluster_id
            next_cluster_id += 1
            clusters[cid] = []
            cluster_keys[cid] = set()
        else:
            cid = matched[0]
            for other_cid in matched[1:]:
                clusters[cid].extend(clusters.pop(other_cid))
                moved_keys = cluster_keys.pop(other_cid)
                cluster_keys[cid].update(moved_keys)
                for key in moved_keys:
                    key_to_cluster[key] = cid

        clusters[cid].append((_job_rank_key(job, index), job))
        for key in keys:
            key_to_cluster[key] = cid
            cluster_keys[cid].add(key)

    return [
        _merge_cluster_winner(clusters[cid], normalize_urls=normalize_urls)
        for cid in sorted(clusters)
    ]
