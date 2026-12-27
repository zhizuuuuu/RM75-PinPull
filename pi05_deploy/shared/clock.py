"""One high-resolution, monotonic time domain for all local client timestamps.

CPython 3.11 on Windows uses GetTickCount64 for time.monotonic(), whose
15.625 ms resolution is too coarse for the 10 ms command period. perf_counter
uses QueryPerformanceCounter and is also monotonic. Never subtract these
timestamps from wall-clock time, another clock, or a remote host's timestamps.
"""
from __future__ import annotations

import time


def monotonic() -> float:
    """Return local elapsed-clock seconds, including time spent sleeping."""
    return time.perf_counter()


def info() -> dict:
    """Describe the clock used by monotonic() for saved diagnostic reports."""
    details = time.get_clock_info("perf_counter")
    return {
        "function": "time.perf_counter",
        "implementation": details.implementation,
        "monotonic": details.monotonic,
        "adjustable": details.adjustable,
        "resolution_s": details.resolution,
        "timestamp_scope": "Local host; undefined reference point; not UTC or controller time",
    }
