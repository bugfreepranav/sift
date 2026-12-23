"""Process-local synchronization helpers for file-backed fallback stores."""

import threading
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
