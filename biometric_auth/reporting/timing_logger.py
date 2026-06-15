"""
time.perf_counter() context manager that appends per-phase rows to a CSV.

Library-only for this pass. Wiring into backend endpoints is deferred to
T7/T8 so we don't touch production paths before the eval pipeline is
validated.

Usage:
    from reporting.timing_logger import phase

    with phase("voice", "ecapa_inference", user="alice"):
        emb = ecapa.embed(wav)

CSV columns: timestamp_iso, modality, phase, elapsed_ms, extra_json
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

_DEFAULT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "chapter4_output", "timing", "phases.csv",
)
_LOCK = threading.Lock()
_HEADER = ["timestamp_iso", "modality", "phase", "elapsed_ms", "extra_json"]


def _ensure_header(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(_HEADER)


@contextmanager
def phase(modality: str, name: str, csv_path: str | None = None, **extra):
    """Time a code block and append one row to the phases CSV.

    Extra kwargs are JSON-encoded into the `extra_json` column so per-call
    metadata (user, sample length, model variant) survives in the log.
    """
    path = csv_path or _DEFAULT_CSV
    t0   = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        row = [
            datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            modality,
            name,
            f"{elapsed_ms:.3f}",
            json.dumps(extra, default=str) if extra else "",
        ]
        with _LOCK:
            _ensure_header(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)


def log_event(modality: str, name: str, elapsed_ms: float,
              csv_path: str | None = None, **extra) -> None:
    """For callers that already measured elapsed time elsewhere."""
    path = csv_path or _DEFAULT_CSV
    row = [
        datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        modality, name, f"{elapsed_ms:.3f}",
        json.dumps(extra, default=str) if extra else "",
    ]
    with _LOCK:
        _ensure_header(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
