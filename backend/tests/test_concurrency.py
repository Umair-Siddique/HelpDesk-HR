"""Lazy singletons must be built exactly once, even when first requested concurrently."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from app.core.concurrency import thread_safe_singleton


def test_concurrent_first_calls_build_once():
    builds = []

    @thread_safe_singleton
    def expensive():
        builds.append(threading.get_ident())
        time.sleep(0.05)  # widen the race window
        return object()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: expensive(), range(16)))
    assert len(builds) == 1
    assert all(r is results[0] for r in results)


def test_nested_singletons_do_not_deadlock():
    @thread_safe_singleton
    def inner():
        return 1

    @thread_safe_singleton
    def outer():
        return inner() + 1

    assert outer() == 2
