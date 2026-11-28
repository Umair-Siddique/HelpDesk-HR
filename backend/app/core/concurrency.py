"""Thread-safe lazy singletons.

`functools.lru_cache` caches a result but does not stop two threads from running
the builder at the same time on the first call. FastAPI serves sync endpoints
from a thread pool, so the first requests after startup (e.g. the Knowledge Base
page loading /policies and /policies/status together) would build the vector
store twice in parallel, which Chroma's client does not support.
"""

import functools
import threading
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

# Re-entrant: one singleton's builder may call another (retriever -> index).
_build_lock = threading.RLock()


def thread_safe_singleton(builder: Callable[[], T]) -> Callable[[], T]:
    """Build the value once, on first use, even under concurrent first calls."""
    cached = functools.lru_cache(maxsize=None)(builder)

    @functools.wraps(builder)
    def get() -> T:
        if cached.cache_info().currsize:  # fast path once built
            return cached()
        with _build_lock:
            return cached()

    get.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
    return get
