"""Config-driven wiring shared by the ``nesyprom.cli`` commands.

A run config (JSON, see ``configs/runs``) names the dataset, protocol, source
profile, LLM backend and pipeline options. Any field can be overridden with
``--set a.b=value`` (value parsed as JSON when possible).
"""

from __future__ import annotations

import json
import sys
import threading
import traceback
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

from nesyprom.data.daic_woz import load_daic_woz
from nesyprom.data.e_daic import load_e_daic
from nesyprom.llm import CallLedger, StructuredCaller, build_client
from nesyprom.llm.clients import is_local_base_url
from nesyprom.manifest import build_manifest, config_hash, git_commit
from nesyprom.pipeline import MindPipeline, PipelineConfig
from nesyprom.records import Record
from nesyprom.spec import (
    ProtocolSpec,
    SourceProfile,
    load_protocol,
    load_source_profile,
)
from nesyprom.splits import guard_test_split
from nesyprom.trace import RecordResult

__all__ = [
    "apply_overrides",
    "build_caller",
    "build_pipeline",
    "load_config",
    "load_records",
    "load_run_records",
    "read_results",
    "run_records",
    "write_manifest",
]

REPO = Path(__file__).resolve().parents[2]
TEST_ACCESS_LOG = REPO / "results" / "test_access.jsonl"


class Reader(Protocol):
    """Anything that turns one record into a trace; ``MindPipeline`` does."""

    def run(self, record: Record) -> RecordResult: ...


def _resolve(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    for item in overrides:
        key, _, raw = item.partition("=")
        try:
            value: Any = json.loads(raw)
        except ValueError:
            value = raw
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return config


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    config: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return apply_overrides(config, overrides)


def load_records(
    config: Mapping[str, Any],
    protocol: ProtocolSpec,
    split: str,
    ids: Sequence[str] | None = None,
) -> list[Record]:
    ds = config["dataset"]
    name = ds["name"]
    if name == "daic_woz":
        if split not in ds["labels"]:
            raise KeyError(f"no DAIC-WOZ labels for split {split!r}")
        labels = ds["labels"][split]
        label_paths = [labels] if isinstance(labels, str) else list(labels)
        return load_daic_woz(
            protocol,
            transcripts_dir=_resolve(ds["transcripts_dir"]),  # type: ignore[arg-type]
            labels_csv=[_resolve(p) for p in label_paths],  # type: ignore[misc]
            split=split,
            ids=ids,
            source=load_source_profile(config["source"])
            if config.get("source")
            else None,
        )
    if name == "e_daic":
        csvs = ds["split_csvs"]
        if split not in csvs:
            raise KeyError(f"no E-DAIC labels for split {split!r}")
        paths = [csvs[split]] if isinstance(csvs[split], str) else list(csvs[split])
        return load_e_daic(
            protocol,
            root=_resolve(ds["root"]),  # type: ignore[arg-type]
            split_csvs={split: [str(_resolve(p)) for p in paths]},
            detailed_labels_csv=_resolve(ds.get("detailed_labels_csv")),
            split=split,
            ids=ids,
            source=load_source_profile(config["source"]),
            exclude_overlap_with_daic=bool(ds.get("exclude_overlap_with_daic", True)),
            merge_gap_s=float(ds.get("merge_gap_s", 1.5)),
        )
    raise ValueError(f"unknown dataset {name!r}")


#: Datasets whose licence (EULA) restricts sending transcripts to third-party
#: APIs. Hosted providers are refused for them unless explicitly allowed.
LICENSED_LOCAL_ONLY = frozenset({"daic_woz", "e_daic"})


def build_caller(config: Mapping[str, Any]) -> StructuredCaller:
    llm = dict(config["llm"])
    dataset = config.get("dataset", {}).get("name", "")
    provider = llm.get("provider", "ollama")
    if dataset in LICENSED_LOCAL_ONLY and not llm.get("allow_hosted_for_licensed_data"):
        # ollama is local by design; local_openai only for a local, RFC1918
        # or allow-listed host.
        local = provider == "ollama" or (
            provider == "local_openai"
            and is_local_base_url(
                str(llm.get("base_url", "")), llm.get("local_hosts") or []
            )
        )
        if not local:
            raise RuntimeError(
                f"{dataset} transcripts must stay on a local model (EULA): use "
                "provider 'ollama', or 'local_openai' with a localhost/private "
                "base_url or llm.local_hosts; set llm.allow_hosted_for_licensed_data"
                "=true only if the licence allows it"
            )
    llm.pop("allow_hosted_for_licensed_data", None)
    if llm.get("cache"):
        llm["cache"] = str(_resolve(str(llm["cache"])))
    return StructuredCaller(build_client(llm), CallLedger())


def build_pipeline(
    config: Mapping[str, Any], caller: StructuredCaller
) -> tuple[MindPipeline, ProtocolSpec, SourceProfile]:
    """The reader pipeline of a run config (``protocol``, ``source``, ``pipeline``)."""

    protocol = load_protocol(config["protocol"])
    source = load_source_profile(config["source"])
    pipeline = MindPipeline(
        caller, protocol, source, PipelineConfig.from_dict(config["pipeline"])
    )
    return pipeline, protocol, source


def load_run_records(
    config: Mapping[str, Any],
    protocol: ProtocolSpec,
    split: str,
    ids: Sequence[str] | None = None,
    *,
    final: bool = False,
    access_log: Path = TEST_ACCESS_LOG,
) -> list[Record]:
    """``load_records`` for a run: the test split needs ``final`` (and every
    access is logged to ``access_log``) before any label is read."""

    guard_test_split(
        split,
        final=final,
        log_path=access_log,
        manifest={
            "config_hash": config_hash(config),
            "git_commit": git_commit(REPO)[0],
        },
    )
    return load_records(config, protocol, split, ids)


def write_manifest(
    config: Mapping[str, Any],
    caller: StructuredCaller,
    split: str,
    records: Sequence[Record],
    out_path: str | Path,
) -> Path:
    """Write ``<out stem>.manifest.json`` next to the results file."""

    manifest = build_manifest(
        config,
        model_id=caller.model_id,
        split=split,
        record_ids=[r.id for r in records],
        repo=REPO,
    )
    if "system_name" in config:
        manifest["system"] = config["system_name"]
    path = Path(out_path).with_suffix(".manifest.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def read_results(path: str | Path) -> list[RecordResult]:
    out: list[RecordResult] = []
    p = Path(path)
    if not p.exists():
        return out
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for n, line in enumerate(lines):
        try:
            out.append(RecordResult.from_dict(json.loads(line)))
        except ValueError:
            if n == len(lines) - 1:  # partial write from an interrupted run
                sys.stderr.write(f"[nesyprom] {p}: skipping truncated last line\n")
                continue
            raise
    return out


def run_records(
    pipeline: Reader,
    records: Sequence[Record],
    out_path: str | Path,
    *,
    workers: int = 1,
    resume: bool = True,
    verbose: bool = True,
) -> list[RecordResult]:
    """Run and append one JSON line per record; skip ids already present."""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r.record_id: r for r in read_results(out)} if resume else {}
    todo = [r for r in records if r.id not in done]
    lock = threading.Lock()
    results = dict(done)
    mode = "a" if resume else "w"
    with open(out, mode, encoding="utf-8") as handle:

        def work(record: Record) -> None:
            try:
                res = pipeline.run(record)
            except Exception:  # keep the batch alive; log and move on
                sys.stderr.write(
                    f"[nesyprom] {record.id} failed:\n{traceback.format_exc()}\n"
                )
                return
            with lock:
                handle.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
                handle.flush()
                results[record.id] = res
                if verbose:
                    sys.stderr.write(
                        f"[nesyprom] {record.id}: {res.cost.get('calls', 0)} calls "
                        f"({len(results)}/{len(records)})\n"
                    )

        if workers <= 1:
            for record in todo:
                work(record)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for future in as_completed([pool.submit(work, r) for r in todo]):
                    future.result()
    return [results[r.id] for r in records if r.id in results]
