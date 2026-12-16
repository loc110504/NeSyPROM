"""Stage 2: fit the joint probabilistic inference (JPI) model.

Input: the traces of stage 1 for the TRAINING participants and their PHQ-8
labels (a DAIC-WOZ style CSV with ``Participant_ID``, the eight ``PHQ8_*`` item
columns and ``PHQ8_Score``). The reader's draft reads (channel ``L``) and the
evidence-stage absence flags are joined per participant and criterion, and a
graded-response model with read and absence indicators is fitted by MAP-EM on
a latent-severity grid. Output: a JSON artifact (``amber_v3_final/v1`` holding an
``amber_joint/v1`` model) read by ``predict_jpi``.

Example::

    python -m nesyprom.cli.fit_jpi --traces runs/train/traces.jsonl \\
        --labels data/daic_woz/labels/train_split_Depression_AVEC2017.csv \\
        --out jpi_model.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from nesyprom.analysis.g2 import CandidateSet, build_people, final_artifact
from nesyprom.analysis.obs import observe
from nesyprom.cli import load_traces
from nesyprom.data.daic_woz import read_labels
from nesyprom.fusion.joint import JointConfig, fit_joint
from nesyprom.records import Gold
from nesyprom.spec import ProtocolSpec, load_protocol

#: The final configuration: draft reads of the ``local_question`` evidence context.
CSET = CandidateSet("local_question", ("L",))


def gold_from_rows(
    rows: Mapping[str, Mapping[str, str]], protocol: ProtocolSpec
) -> dict[str, Gold]:
    """Label rows -> item labels (protocol order) and PHQ-8 total per participant."""

    out = {}
    for pid, row in rows.items():
        items = tuple(
            int(float(row[c.label_key])) if row.get(c.label_key, "") != "" else None
            for c in protocol.scored_criteria
        )
        raw = row.get("PHQ8_Score") or row.get("PHQ_Score") or ""
        known = [v for v in items if v is not None]
        total = (
            int(float(raw))
            if raw != ""
            else (sum(known) if len(known) == len(items) else None)
        )
        out[pid] = Gold(items, total)
    return out


def warn(message: str) -> None:
    print(f"fit_jpi: warning: {message}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m nesyprom.cli.fit_jpi",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--traces", required=True, help="traces.jsonl of the train split")
    ap.add_argument("--labels", required=True, help="train labels CSV (item level)")
    ap.add_argument("--out", required=True, help="fitted model JSON to write")
    ap.add_argument("--n-grid", type=int, default=61, help="latent grid nodes")
    ap.add_argument("--cutoff", type=int, default=10, help="screening cut-off on total")
    ap.add_argument("--max-iter", type=int, default=100, help="EM iterations")
    ap.add_argument("--tol", type=float, default=1e-4, help="EM convergence tolerance")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    protocol = load_protocol("phq8")
    criteria = [c.id for c in protocol.scored_criteria]
    if not Path(args.labels).is_file():
        raise SystemExit(f"fit_jpi: labels file not found: {args.labels}")
    golds = gold_from_rows(read_labels(args.labels), protocol)
    all_results = load_traces(args.traces, "fit_jpi")
    results = [r for r in all_results if r.record_id in golds]
    unlabelled = sorted({r.record_id for r in all_results} - set(golds))
    untraced = sorted(set(golds) - {r.record_id for r in all_results})
    if unlabelled:
        warn(
            f"{len(unlabelled)} of {len(all_results)} traced participants have no "
            f"label and are left out, e.g. {unlabelled[:5]}"
        )
    if untraced:
        warn(
            f"{len(untraced)} of {len(golds)} labelled participants have no trace "
            f"and are left out, e.g. {untraced[:5]}"
        )
    if not results:
        raise SystemExit("fit_jpi: no participant has both a trace and a label")
    obs = {
        "L": [observe(r, criteria, golds[r.record_id], path="final") for r in results]
    }
    people, dropped = build_people(criteria, golds, CSET, obs)
    assert not dropped, dropped
    config = JointConfig(n_grid=args.n_grid, cutoff=args.cutoff, absence_source="stage")
    model = fit_joint(people, config, max_iter=args.max_iter, tol=args.tol)
    artifact = final_artifact(
        "joint",
        CSET,
        criteria,
        model.to_dict(),
        {"estimator": "joint", "items": "joint"},
        {
            "split": "train",
            "n_participants": len(people),
            "n_grid": args.n_grid,
            "max_iter": args.max_iter,
            "tol": args.tol,
            "em_iterations": model.n_iter,
            "converged": model.converged,
        },
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=1), encoding="utf-8")
    print(
        f"fitted JPI on {len(people)} participants: {model.n_iter} EM iterations, "
        f"converged={model.converged}; wrote {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
