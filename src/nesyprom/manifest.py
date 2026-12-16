"""Run manifest: what exactly produced a results file (config, prompts, split,
model, code version). Written next to every run so results are attributable."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "build_manifest",
    "config_hash",
    "git_commit",
    "prompt_hash",
    "split_hash",
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hash(config: Mapping[str, Any]) -> str:
    """Hash of the canonical JSON form (key order does not matter)."""

    return _sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    )


def split_hash(ids: Iterable[str]) -> str:
    """Order-independent hash of record ids."""

    return _sha256("\n".join(sorted(ids)))


def _spec_text(name: str, kind: str, repo: Path) -> str:
    # Mirrors spec.load_protocol / load_source_profile name resolution.
    path = Path(name)
    if not path.suffix:
        path = repo / "configs" / kind / f"{name}.json"
    return path.read_text(encoding="utf-8")


def prompt_hash(config: Mapping[str, Any], *, repo: Path) -> str:
    """Hash of every prompt template plus the protocol and source JSON that
    are rendered into the prompts."""

    parts = [
        p.read_text(encoding="utf-8")
        for p in sorted((repo / "src" / "nesyprom" / "prompts").glob("*.py"))
    ]
    parts.append(_spec_text(str(config["protocol"]), "protocols", repo))
    parts.append(_spec_text(str(config["source"]), "sources", repo))
    return _sha256("\x00".join(parts))


def git_commit(repo: Path) -> tuple[str, bool | None]:
    """(sha, dirty). Dirty means tracked files differ from HEAD; untracked
    files are ignored. ``("unknown", None)`` when git or the repo is missing."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    try:
        sha = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None
    return sha, dirty


def build_manifest(
    config: Mapping[str, Any],
    *,
    model_id: str,
    split: str,
    record_ids: Sequence[str],
    repo: Path,
) -> dict[str, Any]:
    sha, dirty = git_commit(repo)
    return {
        "config_hash": config_hash(config),
        "prompt_hash": prompt_hash(config, repo=repo),
        "split": split,
        "split_hash": split_hash(record_ids),
        "n_records": len(record_ids),
        "model_id": model_id,
        "git_commit": sha,
        "dirty": dirty,
        "python": platform.python_version(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
