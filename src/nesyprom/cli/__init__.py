"""Command-line entry points (run with ``python -m nesyprom.cli.<name>``).

- ``read_interviews``: stage 1, read interviews with an LLM into traces.
- ``fit_jpi``: stage 2, fit the joint probabilistic inference model on traces.
- ``predict_jpi``: stage 3, item, total and screen predictions from traces.
"""

from __future__ import annotations

from pathlib import Path

from nesyprom.runner import read_results
from nesyprom.trace import RecordResult


def load_traces(path: str | Path, command: str) -> list[RecordResult]:
    """The traces in ``path``; exits with a clear message (status 1) when the
    file is missing, is not a traces file, or holds no record."""

    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{command}: traces file not found: {p}")
    try:
        results = read_results(p)
    except (ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"{command}: {p} is not a traces file ({exc})") from exc
    if not results:
        raise SystemExit(f"{command}: no usable records in {p}")
    return results
