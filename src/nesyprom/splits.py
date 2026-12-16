"""Leakage guards: canonical session ids and the test-split access guard.

Ids are compared by canonical session number (``302``, ``302_P`` and ``P302``
are one participant). The held-out test split opens only with ``--final``, and
every such access is logged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["TEST_SPLITS", "canonical_session_id", "guard_test_split"]

#: Split names whose labels may be opened only for the one final evaluation.
TEST_SPLITS = frozenset({"test", "edaic_test"})

# Optional letters, exactly three digits, then optional tails such as ``_P`` or
# ``_TRANSCRIPT.csv``. Ids like ``s_123_9`` deliberately do not match.
_SESSION = re.compile(r"^[A-Za-z]*(\d{3})(?:[_.-][A-Za-z.]+)*$")


def canonical_session_id(raw: str) -> str:
    match = _SESSION.match(raw.strip())
    if match is None:
        raise ValueError(f"no 3-digit session id in {raw!r}")
    return match.group(1)


def guard_test_split(
    split: str,
    *,
    final: bool,
    log_path: Path,
    manifest: Mapping[str, Any],
    test_splits: frozenset[str] = TEST_SPLITS,
) -> None:
    """Refuse test-split access without ``--final``; log every final access."""

    if split not in test_splits:
        return
    if not final:
        raise PermissionError(
            f"split {split!r} is the held-out test set: pass --final for the one "
            "final evaluation (every access is logged)"
        )
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "config_hash": manifest.get("config_hash"),
        "git_commit": manifest.get("git_commit"),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
