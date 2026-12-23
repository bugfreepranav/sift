"""Shared HTTP retry, HTML cleaning, datetime, and remote-detection helpers."""

import html
import re
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from bs4 import BeautifulSoup

_WHITESPACE_RE = re.compile(r"\s+")
_NON_REMOTE_RE = re.compile(r"\b(?:not|no|non)[-\s]+remote\b", re.IGNORECASE)
_REMOTE_WORD_RE = re.compile(r"\bremote\b", re.IGNORECASE)


def clean_html(raw_html: str | None) -> str:
    """Unescape HTML entities, strip tags, and collapse whitespace."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    soup = BeautifulSoup(unescaped, "html.parser")
    text = soup.get_text(" ", strip=True)
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_whitespace(text: str | None) -> str:
    """Collapse repeated whitespace in plain text."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text).strip()


def parse_datetime(value: Any) -> datetime | None:
    """Parse ISO-8601 strings or epoch millisecond timestamps into UTC."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        seconds = float(value) / 1000.0 if value > 1e11 else float(value)
        return datetime.fromtimestamp(seconds, tz=timezone.utc)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(cleaned)
        except ValueError:
            return None
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return None


def detect_remote(
    *texts: str | None,
    explicit_flag: bool | None = None,
    workplace_type: str | None = None,
) -> bool:
    """Determine if a job supports remote work from flags and location strings."""
    if explicit_flag is True:
        return True
    if workplace_type and workplace_type.strip().lower() == "remote":
        return True
    for raw in texts:
        if not raw:
            continue
        if _NON_REMOTE_RE.search(raw):
            continue
        if _REMOTE_WORD_RE.search(raw):
            return True
    return False


def _parse_retry_after_seconds(header_value: str | None, max_wait: float = 60.0) -> float | None:
    """Parse numeric Retry-After header seconds, bounded to max_wait."""
    if not header_value:
        return None
    try:
        seconds = float(header_value.strip())
    except ValueError:
        return None
    if seconds < 0.0:
        return None
    return min(seconds, max_wait)


def fetch_json_with_retry(
    client: httpx.Client,
    url: str,
    max_retries: int = 3,
    delay_seconds: float = 0.5,
) -> Any:
    """Fetch JSON from URL with bounded retries, Retry-After support, and backoff."""
    attempts = max(1, max_retries)
    last_error: Exception | None = None
    next_wait_override: float | None = None

    for attempt in range(attempts):
        if attempt > 0:
            wait_s = (
                next_wait_override
                if next_wait_override is not None
                else (delay_seconds * (2 ** (attempt - 1)) if delay_seconds > 0 else 0.0)
            )
            next_wait_override = None
            if wait_s > 0:
                time.sleep(wait_s)
        try:
            response = client.get(url)
            if response.status_code == 429 or response.status_code >= 500:
                if response.status_code == 429:
                    next_wait_override = _parse_retry_after_seconds(
                        response.headers.get("Retry-After")
                    )
                last_error = httpx.HTTPStatusError(
                    f"HTTP {response.status_code} for {url}",
                    request=response.request,
                    response=response,
                )
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.TransportError, ValueError) as exc:
            last_error = exc
        except httpx.HTTPStatusError as exc:
            # Do not retry permanent 4xx client errors other than 429.
            raise exc

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to fetch {url}")
