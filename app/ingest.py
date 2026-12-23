"""Job collection pipeline orchestrating fetchers, filtering, and persistence."""

import logging
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import yaml

from app.config import Settings, get_settings
from app.db import JobStore, get_job_store
from app.dedupe import deduplicate_jobs
from app.fetchers import fetch_ashby_jobs, fetch_greenhouse_jobs, fetch_lever_jobs
from app.filters import filter_tech_jobs
from app.models import CompanyConfig, FetchResult, IngestSummary, SourceName, utc_now

logger = logging.getLogger(__name__)

FetcherFn = Callable[[httpx.Client, CompanyConfig, int, float], FetchResult]

_FETCHERS: dict[SourceName, FetcherFn] = {
    "greenhouse": fetch_greenhouse_jobs,
    "lever": fetch_lever_jobs,
    "ashby": fetch_ashby_jobs,
}


def load_companies(config_path: Path = Path("config/companies.yaml")) -> list[CompanyConfig]:
    """Load validated company board entries from YAML configuration."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    entries = raw.get("companies") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError(f"Expected a list of companies in {config_path}")
    return [CompanyConfig.model_validate(item) for item in entries]


def run_ingest(
    companies: list[CompanyConfig] | None = None,
    store: JobStore | None = None,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
    config_path: Path = Path("config/companies.yaml"),
) -> IngestSummary:
    """Fetch boards politely, filter tech jobs, upsert by URL, and mark missing inactive."""
    cfg = settings or get_settings()
    target_companies = companies if companies is not None else load_companies(config_path)
    job_store = store or get_job_store(cfg)
    job_store.ensure_schema()

    summary = IngestSummary(storage_backend=job_store.backend_name)
    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=cfg.fetch_timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": cfg.user_agent},
    )

    succeeded_active_urls: dict[tuple[str, SourceName], set[str]] = {}
    try:
        for index, company in enumerate(target_companies):
            if index > 0 and cfg.fetch_delay_seconds > 0:
                time.sleep(cfg.fetch_delay_seconds)

            summary.companies_attempted += 1
            fetcher = _FETCHERS[company.source]
            try:
                result = fetcher(
                    http_client,
                    company,
                    cfg.fetch_max_retries,
                    cfg.fetch_delay_seconds,
                )
            except Exception as exc:
                result = FetchResult(company=company, succeeded=False, error=str(exc))

            if not result.succeeded:
                summary.companies_failed += 1
                msg = f"{company.source}/{company.slug}: {result.error or 'fetch failed'}"
                summary.errors.append(msg)
                logger.warning("Company fetch failed: %s", msg)
                continue

            summary.companies_succeeded += 1
            summary.raw_fetched += len(result.jobs)

            kept_jobs, excluded = filter_tech_jobs(result.jobs)
            deduped_jobs = deduplicate_jobs(kept_jobs)
            summary.tech_kept += len(deduped_jobs)
            summary.filtered_out += excluded

            now = utc_now()
            inserted, updated = job_store.upsert_jobs(deduped_jobs, now=now)
            summary.inserted += inserted
            summary.updated += updated

            key = (company.name, company.source)
            succeeded_active_urls.setdefault(key, set()).update(job.url for job in deduped_jobs)

        deactivate_now = utc_now()
        for (company_name, source_name), active_urls in succeeded_active_urls.items():
            summary.deactivated += job_store.mark_missing_inactive(
                company=company_name,
                source=source_name,
                active_urls=active_urls,
                now=deactivate_now,
            )
    finally:
        if owns_client:
            http_client.close()

    summary.active_total = job_store.count_active_jobs()
    return summary


def main() -> None:
    """CLI entrypoint for running Stage 1 job ingestion."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run_ingest()
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
