"""Stage 3: predict PHQ-8 item levels, total and screen from traces.

Input: a fitted model (``fit_jpi``) and the traces of stage 1 for new
participants. No labels are needed. For each participant the CSV holds the eight
item levels (posterior medians), the PHQ-8 total (lower median of its predictive
distribution), ``p_screen`` = P(total >= cutoff) and ``screen`` = 1 when
``p_screen >= 0.5``. The optional JSONL adds the full item and total
distributions. Outputs are screening estimates, never diagnoses.

Example::

    python -m nesyprom.cli.predict_jpi --model jpi_model.json \\
        --traces runs/dev/traces.jsonl --out predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

from nesyprom.analysis.g2 import FinalEstimator, build_people
from nesyprom.analysis.obs import observe
from nesyprom.cli import load_traces


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m nesyprom.cli.predict_jpi",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--model", required=True, help="model JSON written by fit_jpi")
    ap.add_argument("--traces", required=True, help="traces.jsonl to predict from")
    ap.add_argument("--out", required=True, help="predictions CSV to write")
    ap.add_argument(
        "--jsonl", default=None, help="also write predictions with distributions"
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"predict_jpi: model file not found: {model_path}")
    try:
        est = FinalEstimator.from_dict(json.loads(model_path.read_text("utf-8")))
    except (ValueError, KeyError, TypeError) as exc:
        raise SystemExit(
            f"predict_jpi: {model_path} is not a fit_jpi model ({exc})"
        ) from exc
    criteria = list(est.criteria)
    results = load_traces(args.traces, "predict_jpi")
    observations = [observe(r, criteria, None, path="final") for r in results]
    people, dropped = build_people(
        criteria, {}, est.cset, {name: observations for name in est.needs}
    )
    assert not dropped, dropped
    fused = [(p.participant, est.predict(p)) for p in people]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["participant_id", *criteria, "total", "p_screen", "screen"])
        for pid, f in fused:
            writer.writerow(
                [pid, *f.items, int(f.total), f"{f.p_screen:.6f}", f.screen]
            )
    if args.jsonl:
        path = Path(args.jsonl)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for pid, f in fused:
                row = {
                    "participant_id": pid,
                    "items": dict(zip(criteria, f.items, strict=True)),
                    "total": int(f.total),
                    "p_screen": f.p_screen,
                    "screen": f.screen,
                    "estimated": dict(zip(criteria, f.estimated, strict=True)),
                    "item_probs": dict(zip(criteria, f.item_probs, strict=True)),
                    "total_probs": list(f.total_probs),
                }
                handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(fused)} predictions to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
