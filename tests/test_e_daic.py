"""E-DAIC loader on synthetic fixtures (the real files are not in the repo)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from nesyprom.data.e_daic import e_daic_segments, load_e_daic
from nesyprom.records import Record
from nesyprom.runner import build_caller
from nesyprom.spec import load_protocol

from .fakes import source_profile

PHQ = load_protocol("phq8")
SOURCE = source_profile("e_daic")
ITEM_COLS = [
    "PHQ_8NoInterest",
    "PHQ_8Depressed",
    "PHQ_8Sleep",
    "PHQ_8Tired",
    "PHQ_8Appetite",
    "PHQ_8Failure",
    "PHQ_8Concentrating",
    "PHQ_8Moving",
]
ASR = [("0.0", "1.0", "i have been"), ("5.0", "6.0", "sleeping badly")]


def write_transcript(root: Path, pid: str, rows: list[tuple[str, str, str]]) -> None:
    folder = root / f"{pid}_P"
    folder.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{s},{e},{t},0.9\n" for s, e, t in rows)
    (folder / f"{pid}_Transcript.csv").write_text(
        "Start_Time,End_Time,Text,Confidence\n" + body, encoding="utf-8"
    )


def make_e_daic(
    root: Path,
    sessions: dict[str, tuple[int, int, list[int]]],
    *,
    split: str = "dev",
    item_cols: list[str] | None = None,
) -> tuple[dict[str, str], Path]:
    """``sessions``: id -> (PHQ_Binary, PHQ_Score, eight item scores). Returns
    the ``split_csvs`` mapping and the detailed-labels path."""

    for pid in sessions:
        write_transcript(root, pid, ASR)
    labels = root / f"{split}_split.csv"
    labels.write_text(
        "Participant_ID,Gender,PHQ_Binary,PHQ_Score,PCL-C (PTSD),PTSD Severity\n"
        + "".join(f"{p},female,{b},{s},0,17\n" for p, (b, s, _) in sessions.items()),
        encoding="utf-8",
    )
    cols = item_cols or ITEM_COLS
    detailed = root / "Detailed_PHQ8_Labels.csv"
    header = "Participant_ID," + ",".join(cols) + "\n"
    rows = "".join(
        f"{p}," + ",".join(map(str, items)) + "\n"
        for p, (_, _, items) in sessions.items()
    )
    if detailed.exists():  # a second split adds rows to the shared file
        header = ""
    with open(detailed, "a", encoding="utf-8") as handle:
        handle.write(header + rows)
    return {split: str(labels)}, detailed


def load(
    root: Path, split_csvs: dict[str, str], detailed: Path | None, **kw: Any
) -> list[Record]:
    return load_e_daic(
        PHQ,
        root=root,
        split_csvs=split_csvs,
        detailed_labels_csv=detailed,
        split="dev",
        source=SOURCE,
        **kw,
    )


class EDaicLoaderTests(unittest.TestCase):
    def test_e_daic_loader_reads_participant_only_asr_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csvs, detailed = make_e_daic(root, {"600": (1, 12, [1] * 8)})
            (record,) = load(root, csvs, detailed)
            self.assertEqual(
                [(s.id, s.text, s.speaker, s.context) for s in record.segments],
                [
                    ("t001", "i have been", "Participant", ""),
                    ("t002", "sleeping badly", "Participant", ""),
                ],
            )
            self.assertEqual(record.source_id, "e_daic")
            self.assertTrue(record.metadata["asr"])
            self.assertEqual(record.gold_total, 12)
            # a tab-delimited file with a speaker column keeps participant rows only
            path = root / "601_P" / "601_Transcript.csv"
            path.parent.mkdir()
            path.write_text(
                "Start_Time\tEnd_Time\tText\tSpeaker\n"
                "0.0\t1.0\thow are you\tEllie\n"
                "2.0\t3.0\tnot great\tParticipant\n"
                "4.0\t5.0\tsince when\tEllie\n"
                "5.2\t6.0\tlast week\tParticipant\n",
                encoding="utf-8",
            )
            segments = e_daic_segments(path, merge_gap_s=1.5)
            self.assertEqual([s.text for s in segments], ["not great", "last week"])

    def test_asr_rows_closer_than_gap_are_merged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_transcript(
                root,
                "600",
                [
                    ("0.0", "1.0", "i feel"),
                    ("1.5", "2.0", "tired"),  # gap 0.5 s: same segment
                    ("2.0", "3.0", "all the time"),  # gap 0.0 s: same segment
                    ("5.0", "6.0", "no appetite"),  # gap 2.0 s: new segment
                ],
            )
            path = root / "600_P" / "600_Transcript.csv"
            merged = e_daic_segments(path, merge_gap_s=1.5)
            self.assertEqual(
                [s.text for s in merged], ["i feel tired all the time", "no appetite"]
            )
            self.assertEqual(merged[0].timestamp, "0.0")
            self.assertEqual(len(e_daic_segments(path, merge_gap_s=0.1)), 3)

    def test_item_labels_match_detailed_file_ignoring_underscores(self) -> None:
        for spelling in ("PHQ_8", "PHQ8_", "phq8"):
            cols = [c.replace("PHQ_8", spelling) for c in ITEM_COLS]
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                csvs, detailed = make_e_daic(
                    root,
                    {"600": (1, 14, [0, 1, 2, 3, 0, 1, 2, 3])},
                    item_cols=cols,
                )
                (record,) = load(root, csvs, detailed)
                got = [record.gold[c.id] for c in PHQ.scored_criteria]
                self.assertEqual(
                    got, ["0", "1", "2", "3", "0", "1", "2", "3"], spelling
                )

    def test_e_daic_excludes_sessions_shared_with_daic_woz(self) -> None:
        sessions = {"302": (0, 3, [0] * 8), "600": (1, 11, [1] * 8)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csvs, detailed = make_e_daic(root, sessions)
            with self.assertLogs("nesyprom.data.e_daic", level="WARNING") as logs:
                records = load(root, csvs, detailed)
            self.assertEqual([r.id for r in records], ["600"])
            self.assertIn("302", logs.output[0])
            kept = load(root, csvs, detailed, exclude_overlap_with_daic=False)
            self.assertEqual([r.id for r in kept], ["302", "600"])

    def test_sessions_600_to_718_flagged_ai_interviewer(self) -> None:
        sessions = {
            "302": (0, 3, [0] * 8),
            "600": (1, 11, [1] * 8),
            "718": (1, 11, [1] * 8),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csvs, detailed = make_e_daic(root, sessions)
            records = load(root, csvs, detailed, exclude_overlap_with_daic=False)
            self.assertEqual(
                {r.id: r.metadata["interviewer"] for r in records},
                {"302": "woz", "600": "ai", "718": "ai"},
            )

    def test_label_inconsistency_is_flagged_not_dropped(self) -> None:
        sessions = {"600": (1, 5, [0] * 8), "601": (1, 12, [1] * 8)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csvs, detailed = make_e_daic(root, sessions)
            records = load(root, csvs, detailed)
            self.assertEqual(
                {r.id: r.metadata["label_inconsistent"] for r in records},
                {"600": True, "601": False},
            )

    def test_missing_label_column_error_lists_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csvs, detailed = make_e_daic(
                root,
                {"600": (1, 12, [1] * 8)},
                item_cols=[c for c in ITEM_COLS if c != "PHQ_8Sleep"] + ["PHQ_8Other"],
            )
            with self.assertRaises(ValueError) as ctx:
                load(root, csvs, detailed)
            self.assertIn("PHQ_8NoInterest", str(ctx.exception))
            self.assertIn("PHQ_8Other", str(ctx.exception))

    def test_hosted_provider_refused_for_e_daic(self) -> None:
        config = {"dataset": {"name": "e_daic"}, "llm": {"provider": "together"}}
        with self.assertRaises(RuntimeError):
            build_caller(config)


if __name__ == "__main__":
    unittest.main()
