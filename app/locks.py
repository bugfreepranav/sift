"""Process-local synchronization helpers for file-backed fallback stores."""

import os
import threading
import time
from pathlib import Path

_REGISTRY_LOCK = threading.Lock()
_PATH_LOCKS: dict[Path, threading.RLock] = {}


def get_path_lock(path: Path) -> threading.RLock:
    """Return a reusable reentrant lock keyed by resolved filesystem path."""
    resolved = Path(path).resolve()
    with _REGISTRY_LOCK:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[resolved] = lock
        return lock


def atomic_replace(src: str | Path, dst: str | Path, retries: int = 5) -> None:
    """Replace dst with src, retrying transient Windows PermissionError locks."""
    for attempt in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= retries:
                raise
            time.sleep(0.02 * (attempt + 1))
