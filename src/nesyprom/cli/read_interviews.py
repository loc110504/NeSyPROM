"""Stage 1: read interviews with an LLM into one trace per participant.

For every PHQ-8 item the reader pipeline extracts verified evidence quotes,
decides whether the evidence is identifiable, and reads a level (with
answer-token probabilities) when it is. One ``RecordResult`` JSON per line is
appended to ``<out>/traces.jsonl``; a run manifest is written next to it. A rerun
with the same ``--out`` skips the participants that are already done.

The LLM endpoint comes from the run config (``llm`` block, an OpenAI-compatible
server such as vLLM). Transcripts of licensed datasets stay on local models.

Example::

    python -m nesyprom.cli.read_interviews \\
        --config configs/runs/daic_woz_qwen35_9b.json --split train --out runs/train
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from nesyprom.llm import StructuredCaller
from nesyprom.records import Record
from nesyprom.runner import (
    build_caller,
    build_pipeline,
    load_config,
    load_run_records,
    read_results,
    run_records,
    write_manifest,
)
from nesyprom.trace import RecordResult

TRACES = "traces.jsonl"


class _Timed:
    """Adds the record's summed call latency to the trace ``cost``."""

    def __init__(self, pipeline: object, caller: StructuredCaller) -> None:
        self.pipeline = pipeline
        self.caller = caller

    def run(self, record: Record) -> RecordResult:
        result: RecordResult = self.pipeline.run(record)  # type: ignore[attr-defined]
        rows = self.caller.ledger.for_record(record.id)
        result.cost["latency_s"] = round(sum(r.latency_s for r in rows), 3)
        return result


def _check_resume(old: str | None, manifest: Path, traces: Path) -> None:
    """Refuse to append to traces made by a different config or prompts."""

    if old is None or not traces.exists():
        return
    before = json.loads(old)
    after = json.loads(manifest.read_text(encoding="utf-8"))
    if any(before.get(k) != after.get(k) for k in ("config_hash", "prompt_hash")):
        manifest.write_text(old, encoding="utf-8")  # keep the manifest matching traces
        raise RuntimeError(
            f"{traces} was produced by a different config or prompts; use "
            "--no-resume or a new --out"
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m nesyprom.cli.read_interviews",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", required=True, help="run config JSON (configs/runs)")
    ap.add_argument(
        "--split",
        required=True,
        choices=("train", "dev", "test"),
        help="which label file / participant list to read; the test split also "
        "needs --final",
    )
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="participants read in parallel (default: 'workers' of the config)",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config field, e.g. --set llm.max_concurrency=4 (repeatable; "
        "the value is parsed as JSON when possible)",
    )
    ap.add_argument(
        "--ids",
        default="",
        help="comma-separated participant ids (default: every id of the split)",
    )
    ap.add_argument(
        "--final",
        action="store_true",
        help="allow reading the held-out test split; every access is appended to "
        "<out>/test_access.jsonl (the test set is meant to be opened once)",
    )
    ap.add_argument(
        "--no-resume",
        action="store_true",
        help="overwrite <out>/traces.jsonl instead of skipping finished participants",
    )
    return ap


def main(
    argv: Sequence[str] | None = None, *, caller: StructuredCaller | None = None
) -> int:
    """``caller``: inject an LLM client (tests); default: built from the config."""

    args = build_parser().parse_args(argv)
    config = load_config(args.config, args.set)
    if caller is None:
        caller = build_caller(config)
    pipeline, protocol, _ = build_pipeline(config, caller)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [i for i in args.ids.split(",") if i] or None
    records = load_run_records(
        config,
        protocol,
        args.split,
        ids,
        final=args.final,
        access_log=out / "test_access.jsonl",
    )
    if not records:
        sys.stderr.write(f"[nesyprom] no participants to read in split {args.split}\n")
        return 1
    traces = out / TRACES
    manifest = traces.with_suffix(".manifest.json")
    old = manifest.read_text(encoding="utf-8") if manifest.exists() else None
    write_manifest(config, caller, args.split, records, traces)
    if not args.no_resume:
        _check_resume(old, manifest, traces)
    workers = args.workers if args.workers is not None else config.get("workers", 1)
    ids_of_records = {r.id for r in records}
    resumed = (
        0
        if args.no_resume
        else len({r.record_id for r in read_results(traces)} & ids_of_records)
    )
    done = run_records(
        _Timed(pipeline, caller),
        records,
        traces,
        workers=workers,
        resume=not args.no_resume,
    )
    finished = {r.record_id for r in done}
    failed_ids = [r.id for r in records if r.id not in finished]
    print(
        f"read {len(done)} of {len(records)} participants "
        f"({len(done) - resumed} new, {resumed} already done, "
        f"{len(failed_ids)} failed): {traces}"
    )
    if failed_ids:
        sys.stderr.write(
            f"[nesyprom] failed: {failed_ids[:10]}"
            f"{' ...' if len(failed_ids) > 10 else ''}; "
            "rerun with the same --out to retry them\n"
        )
    return 1 if failed_ids else 0


if __name__ == "__main__":
    raise SystemExit(main())
