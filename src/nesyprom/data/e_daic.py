"""E-DAIC loader (Google-ASR participant transcripts + AVEC2019 label files).

Expected layout: ``<root>/XXX_P/XXX_Transcript.csv`` per participant, split
CSVs (``Participant_ID, Gender, PHQ_Binary, PHQ_Score, ...``) and
``Detailed_PHQ8_Labels.csv`` with the eight item answers.

The formats follow the E-DAIC documentation; this code was not checked against
the released files (it is tested on synthetic files only). Every reader
therefore sniffs the delimiter and header and raises ``ValueError`` (listing
what it found) instead of guessing:

- a transcript needs a text column and start/end time columns; with a speaker
  column only participant rows are kept;
- ASR rows closer than ``merge_gap_s`` seconds become one participant segment
  (a dropped interviewer row also ends a segment);
- item labels are matched to the protocol's ``label_key`` after lowercasing and
  stripping non-alphanumerics, so ``PHQ8_NoInterest`` equals ``PHQ_8NoInterest``.

Sessions 300-492 are the DAIC-WOZ sessions (WoZ interviewer); 600-718 were run
by an automated agent. The WoZ sessions are dropped (and logged) by default so
E-DAIC never overlaps DAIC-WOZ train/dev/test.
"""

from __future__ import annotations

import csv
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from nesyprom.modules.verifier import normalize
from nesyprom.records import Record, Segment
from nesyprom.spec import ProtocolSpec, SourceProfile
from nesyprom.splits import canonical_session_id

__all__ = ["e_daic_segments", "load_e_daic"]

log = logging.getLogger(__name__)

WOZ_IDS = range(300, 493)  # same sessions as DAIC-WOZ
AI_IDS = range(600, 719)  # automated-agent sessions

_START = ("starttime", "start", "begin", "starttimesec")
_END = ("endtime", "end", "stoptime", "stop", "endtimesec")
_TEXT = ("text", "value", "transcript", "utterance")
_SPEAKER = ("speaker", "role")
_PARTICIPANT = frozenset({"participant", "p", "subject", "user"})


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _column(header: Sequence[str], names: Iterable[str]) -> str | None:
    by_key = {_key(h): h for h in header}
    return next((by_key[n] for n in names if n in by_key), None)


def _read_table(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    """Rows of a delimited file with the delimiter sniffed from its head."""

    text = Path(path).read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"{path}: empty file")
    try:
        delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",\t;|").delimiter
    except csv.Error:
        delimiter = ","  # single-column or too short to sniff
    reader = csv.DictReader(
        (line for line in text.splitlines() if line.strip()), delimiter=delimiter
    )
    header = [h.strip() for h in (reader.fieldnames or [])]
    rows = [
        {k.strip(): (v or "").strip() for k, v in row.items() if k} for row in reader
    ]
    return header, rows


def e_daic_segments(path: str | Path, *, merge_gap_s: float) -> list[Segment]:
    header, rows = _read_table(path)
    text_col = _column(header, _TEXT)
    start_col = _column(header, _START)
    end_col = _column(header, _END)
    if text_col is None or start_col is None or end_col is None:
        raise ValueError(
            f"{path}: need text and start/end time columns, found header {header}"
        )
    speaker_col = _column(header, _SPEAKER)
    segments: list[Segment] = []
    parts: list[str] = []
    first_start = ""
    last_end = 0.0

    def flush() -> None:
        if parts and normalize(" ".join(parts)):  # skip pure tags
            segments.append(
                Segment(
                    id=f"t{len(segments) + 1:03d}",
                    text=" ".join(parts),
                    speaker="Participant",
                    timestamp=first_start or None,
                )
            )
        parts.clear()

    kept = 0
    for row in rows:
        if speaker_col is not None and _key(row[speaker_col]) not in _PARTICIPANT:
            flush()  # an interviewer row ends the participant turn
            continue
        text = row[text_col]
        if not text:
            continue
        kept += 1
        try:
            start, end = float(row[start_col]), float(row[end_col])
        except ValueError as exc:
            raise ValueError(f"{path}: non-numeric time in row {row}") from exc
        if parts and start - last_end >= merge_gap_s:
            flush()
        if not parts:
            first_start = row[start_col]
        parts.append(text)
        last_end = end
    flush()
    if speaker_col is not None and rows and not kept:
        seen = sorted({row[speaker_col] for row in rows})
        raise ValueError(f"{path}: no participant rows; speaker values {seen}")
    return segments


def _read_labels(
    paths: str | Path | Sequence[str | Path], required: Sequence[str]
) -> dict[str, dict[str, str]]:
    """Rows by canonical 3-digit id, with every ``required`` column present."""

    out: dict[str, dict[str, str]] = {}
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        header, rows = _read_table(path)
        id_col = _column(header, ("participantid",))
        if id_col is None or any(_column(header, (r,)) is None for r in required):
            raise ValueError(
                f"{path}: need Participant_ID and {list(required)}, "
                f"found header {header}"
            )
        for row in rows:
            if row[id_col]:
                out[canonical_session_id(row[id_col])] = {
                    _key(k): v for k, v in row.items()
                }
    return out


def _find_transcript(root: Path, pid: str) -> Path:
    wanted = f"{pid}_transcript.csv"  # matched case-insensitively
    for path in (root / f"{pid}_P").glob("*.csv"):
        if path.name.lower() == wanted:
            return path
    raise FileNotFoundError(f"E-DAIC transcript not found: {root}/{pid}_P/{wanted}")


def load_e_daic(
    protocol: ProtocolSpec,
    *,
    root: str | Path,
    split_csvs: Mapping[str, str | Sequence[str]],
    detailed_labels_csv: str | Path | None,
    split: str,
    ids: Iterable[str] | None = None,
    source: SourceProfile,
    exclude_overlap_with_daic: bool = True,
    merge_gap_s: float = 1.5,
) -> list[Record]:
    if source.question_context:
        raise ValueError(
            "E-DAIC has no interviewer text: use a question_context=false source"
        )
    if split not in split_csvs:
        raise KeyError(f"no E-DAIC split file for {split!r}; have {sorted(split_csvs)}")
    labels = _read_labels(split_csvs[split], ["phqscore"])
    items: dict[str, dict[str, str]] = {}
    keys = {c.id: _key(c.label_key) for c in protocol.scored_criteria if c.label_key}
    if detailed_labels_csv is not None:
        items = _read_labels(detailed_labels_csv, list(keys.values()))
    wanted = sorted(
        {canonical_session_id(i) for i in ids} if ids is not None else labels
    )
    missing = [pid for pid in wanted if pid not in labels]
    if missing:
        raise KeyError(f"ids without labels in {split}: {missing[:5]}")
    if exclude_overlap_with_daic:
        shared = [pid for pid in wanted if int(pid) in WOZ_IDS]
        if shared:
            log.warning(
                "e_daic: dropping %d session(s) shared with DAIC-WOZ (300-492): %s",
                len(shared),
                shared[:5],
            )
            wanted = [pid for pid in wanted if pid not in shared]
    records = []
    for pid in wanted:
        row = labels[pid]
        gold = {
            c.id: c.code_for_score(int(float(items[pid][keys[c.id]])))
            for c in protocol.scored_criteria
            if pid in items and items[pid].get(keys.get(c.id, ""), "") != ""
        }
        total = row["phqscore"]
        binary = row.get("phqbinary", "")
        inconsistent = (
            int(float(binary)) != int(float(total) >= 10) if binary and total else None
        )
        segments = e_daic_segments(
            _find_transcript(Path(root), pid), merge_gap_s=merge_gap_s
        )
        records.append(
            Record(
                id=pid,
                source_id="e_daic",
                protocol_id=protocol.id,
                segments=tuple(segments),
                gold=gold,
                gold_total=int(float(total)) if total else None,
                metadata={
                    "split": split,
                    "gender": row.get("gender", ""),
                    "interviewer": "ai" if int(pid) in AI_IDS else "woz",
                    "label_inconsistent": inconsistent,
                    "asr": True,
                },
            )
        )
    return records
