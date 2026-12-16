"""DAIC-WOZ loader (raw ``*_TRANSCRIPT.csv`` + AVEC2017 split CSVs).

Consecutive rows of the same speaker are merged into turns. Each participant
turn becomes a segment whose ``context`` is the preceding interviewer turn
(trimmed to its last ``context_words`` words, which is where Ellie's actual
question sits after back-channel remarks such as "that's good"). A short
interviewer turn with no question ("mhm", "that makes sense") is appended to
the previous question rather than replacing it.

With a source profile whose ``context_policy`` is ``none``, segments carry no
interviewer text at all (prompts also hide it; this keeps it out of traces).
Under ``local_question`` and ``full_qa`` they carry the preceding question. In
every case the record's ``metadata["interviewer_turns"]`` holds the merged
interviewer turns in order (only the ``questions_only`` control reads them).

Item labels exist for train/dev only; the test split has totals only
(``full_test_split.csv``), so test records carry ``gold_total`` and no items.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

from nesyprom.modules.verifier import normalize
from nesyprom.records import Record, Segment
from nesyprom.spec import ProtocolSpec, SourceProfile

__all__ = ["interviewer_turns", "load_daic_woz", "read_labels", "transcript_segments"]


def _turns(path: str | Path) -> list[tuple[str, str, str]]:
    """Consecutive rows of one speaker merged: (speaker, text, start_time)."""

    turns: list[tuple[str, str, str]] = []
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            speaker = (row.get("speaker") or "").strip()
            text = (row.get("value") or "").strip()
            if not speaker or not text:
                continue
            if turns and turns[-1][0] == speaker:
                prev = turns[-1]
                turns[-1] = (speaker, f"{prev[1]} {text}", prev[2])
            else:
                turns.append((speaker, text, (row.get("start_time") or "").strip()))
    return turns


def interviewer_turns(path: str | Path) -> tuple[str, ...]:
    """Every non-participant turn, merged and in order, untrimmed."""

    return tuple(text for speaker, text, _ in _turns(path) if speaker != "Participant")


def transcript_segments(
    path: str | Path,
    *,
    context_words: int = 30,
    backchannel_words: int = 6,
    keep_context: bool = True,
) -> list[Segment]:
    turns = _turns(path)
    segments: list[Segment] = []
    last_question = ""
    n = 0
    for speaker, text, start in turns:
        if speaker == "Participant":
            if not normalize(text):
                continue  # pure tags such as "<laughter>"
            n += 1
            segments.append(
                Segment(
                    id=f"t{n:03d}",
                    text=text,
                    speaker="Participant",
                    context=last_question if keep_context else "",
                    timestamp=start or None,
                )
            )
        else:
            words = text.split()
            if len(words) < backchannel_words and last_question:
                # "that makes sense" / "mhm": keep the topic's question too.
                words = f"{last_question} ... {text}".split()
            last_question = " ".join(words[-context_words:])
    return segments


def read_labels(path: str | Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(line for line in handle if line.strip()):
            pid = (row.get("Participant_ID") or row.get("participant_ID") or "").strip()
            if pid:
                rows[pid] = {k: (v or "").strip() for k, v in row.items() if k}
    return rows


def load_daic_woz(
    protocol: ProtocolSpec,
    *,
    transcripts_dir: str | Path,
    labels_csv: str | Path | Sequence[str | Path],
    split: str,
    ids: Iterable[str] | None = None,
    source: SourceProfile | None = None,
) -> list[Record]:
    keep_context = source is None or source.context_policy != "none"
    paths = [labels_csv] if isinstance(labels_csv, (str, Path)) else list(labels_csv)
    labels: dict[str, dict[str, str]] = {}
    for path in paths:
        labels.update(read_labels(path))
    wanted = list(ids) if ids is not None else sorted(labels, key=int)
    missing = [pid for pid in wanted if pid not in labels]
    if missing:
        raise KeyError(f"ids without labels in {split}: {missing[:5]}")
    records = []
    for pid in wanted:
        row = labels.get(pid, {})
        gold: dict[str, str] = {}
        for c in protocol.scored_criteria:
            value = row.get(c.label_key, "")
            if value != "":
                gold[c.id] = c.code_for_score(int(float(value)))
        total_raw = row.get("PHQ8_Score") or row.get("PHQ_Score") or ""
        path = Path(transcripts_dir) / f"{pid}_TRANSCRIPT.csv"
        records.append(
            Record(
                id=pid,
                source_id="daic_woz",
                protocol_id=protocol.id,
                segments=tuple(transcript_segments(path, keep_context=keep_context)),
                gold=gold,
                gold_total=int(float(total_raw)) if total_raw else None,
                metadata={
                    "split": split,
                    "gender": row.get("Gender", ""),
                    "interviewer_turns": interviewer_turns(path),
                },
            )
        )
    return records
