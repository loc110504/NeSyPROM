"""The three command-line stages, offline: a scripted LLM, the synthetic interviews
written as DAIC-WOZ files, synthetic labels, all in a temporary directory."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nesyprom.cli import fit_jpi, predict_jpi, read_interviews
from nesyprom.pipeline import MindPipeline
from nesyprom.records import Record
from nesyprom.trace import RecordResult

from . import golden_common as gc
from .test_golden import TOL, fixture

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "runs" / "daic_woz_qwen35_9b.json"
FIT_ARGS = [f"--{k.replace('_', '-')}={v}" for k, v in gc.E2E_FIT.items()]


def dataset_overrides(root: Path) -> list[str]:
    labels = root / "labels" / "train.csv"
    out = ["--set", f"dataset.transcripts_dir={root / 'transcripts'}"]
    for split in ("train", "dev", "test"):
        out += ["--set", f"dataset.labels.{split}={labels}"]
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class PipelineCliTests(unittest.TestCase):
    """read_interviews -> fit_jpi -> predict_jpi, compared with the original implementation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        data = cls.root / "data"
        data.mkdir()
        gc.write_daic_files(data)
        cls.data = data
        cls.out = cls.root / "run"
        cls.caller, cls.client = gc.scripted_caller("nesyprom")
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            cls._run_stages()

    @classmethod
    def _run_stages(cls) -> None:
        data = cls.data
        code = read_interviews.main(
            [
                *("--config", str(CONFIG), "--split", "train", "--out", str(cls.out)),
                *("--workers", "2"),
                *dataset_overrides(data),
            ],
            caller=cls.caller,
        )
        assert code == 0
        cls.traces = cls.out / "traces.jsonl"
        cls.model = cls.root / "model.json"
        fit_jpi.main(
            [
                *("--traces", str(cls.traces)),
                *("--labels", str(data / "labels" / "train.csv")),
                *("--out", str(cls.model)),
                *FIT_ARGS,
            ]
        )
        cls.csv = cls.root / "pred.csv"
        cls.jsonl = cls.root / "pred.jsonl"
        predict_jpi.main(
            [
                *("--model", str(cls.model), "--traces", str(cls.traces)),
                *("--out", str(cls.csv), "--jsonl", str(cls.jsonl)),
            ]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_read_interviews_writes_one_trace_per_participant_and_a_manifest(
        self,
    ) -> None:
        rows = [json.loads(x) for x in self.traces.read_text().splitlines()]
        self.assertEqual(
            sorted(r["record_id"] for r in rows), [f"90{i}" for i in range(1, 7)]
        )
        manifest = json.loads((self.out / "traces.manifest.json").read_text())
        self.assertEqual(manifest["n_records"], 6)
        self.assertEqual(manifest["split"], "train")
        self.assertIn("prompt_hash", manifest)
        self.assertIn("latency_s", rows[0]["cost"])

    def test_fit_matches_the_original_implementation(self) -> None:
        gold = fixture("golden_end_to_end.json")
        artifact = json.loads(self.model.read_text())
        self.assertEqual(artifact["schema"], "amber_v3_final/v1")
        self.assertEqual(artifact["set"]["channels"], ["L"])
        gc.assert_close(self, artifact, gold["artifact"], TOL, "artifact")

    def test_predictions_match_the_original_implementation(self) -> None:
        gold = fixture("golden_end_to_end.json")["predictions"]
        rows = {r["participant_id"]: r for r in read_csv(self.csv)}
        self.assertEqual(sorted(rows), sorted(gold))
        criteria = json.loads(self.model.read_text())["criteria"]
        for pid, row in rows.items():
            f = gold[pid]
            self.assertEqual([int(row[c]) for c in criteria], f["items"])
            self.assertEqual(int(row["total"]), f["total"])
            self.assertAlmostEqual(float(row["p_screen"]), f["p_screen"], places=6)
            self.assertEqual(int(row["screen"]), f["screen"])
        for line in self.jsonl.read_text().splitlines():
            row = json.loads(line)
            f = gold[row["participant_id"]]
            gc.assert_close(self, row["total_probs"], f["total_probs"], TOL)
            gc.assert_close(
                self, list(row["item_probs"].values()), f["item_probs"], TOL
            )

    def test_prediction_columns_and_ranges(self) -> None:
        criteria = json.loads(self.model.read_text())["criteria"]
        rows = read_csv(self.csv)
        self.assertEqual(
            list(rows[0]),
            ["participant_id", *criteria, "total", "p_screen", "screen"],
        )
        self.assertEqual(len(criteria), 8)
        for row in rows:
            items = [int(row[c]) for c in criteria]
            self.assertTrue(all(0 <= v <= 3 for v in items))
            self.assertTrue(0 <= int(row["total"]) <= 24)
            p = float(row["p_screen"])
            self.assertTrue(0.0 <= p <= 1.0)
            self.assertEqual(int(row["screen"]), int(p >= 0.5))
        first = json.loads(self.jsonl.read_text().splitlines()[0])
        self.assertAlmostEqual(sum(first["total_probs"]), 1.0)
        self.assertEqual(len(first["total_probs"]), 25)
        self.assertEqual(len(first["item_probs"]), 8)

    def test_predict_needs_no_labels(self) -> None:
        # the labels file is not an input of predict_jpi at all
        self.assertNotIn("--labels", predict_jpi.build_parser().format_help())

    def test_rerun_resumes_without_new_llm_calls(self) -> None:
        before = len(self.client.requests)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = read_interviews.main(
                [
                    *("--config", str(CONFIG), "--split", "train"),
                    *("--out", str(self.out), *dataset_overrides(self.data)),
                ],
                caller=self.caller,
            )
        self.assertEqual(code, 0)
        self.assertIn(
            "6 of 6 participants (0 new, 6 already done, 0 failed)", stdout.getvalue()
        )
        self.assertEqual(len(self.client.requests), before)
        self.assertEqual(len(self.traces.read_text().splitlines()), 6)

    def test_rerun_with_a_different_config_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            read_interviews.main(
                [
                    *("--config", str(CONFIG), "--split", "train"),
                    *("--out", str(self.out), "--set", "pipeline.per_criterion=3"),
                    *dataset_overrides(self.data),
                ],
                caller=self.caller,
            )
        # the manifest that matches the traces is kept
        manifest = json.loads((self.out / "traces.manifest.json").read_text())
        self.assertEqual(manifest["n_records"], 6)

    def test_test_split_needs_final_and_every_access_is_logged(self) -> None:
        out = self.root / "test_run"
        args = [
            *("--config", str(CONFIG), "--split", "test", "--out", str(out)),
            *("--ids", "901", *dataset_overrides(self.data)),
        ]
        with self.assertRaises(PermissionError):
            read_interviews.main(args, caller=self.caller)
        self.assertFalse((out / "traces.jsonl").exists())
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = read_interviews.main([*args, "--final"], caller=self.caller)
        self.assertEqual(code, 0)
        log = (out / "test_access.jsonl").read_text().splitlines()
        self.assertEqual(json.loads(log[0])["split"], "test")
        self.assertEqual(len((out / "traces.jsonl").read_text().splitlines()), 1)


class CliGuardTests(unittest.TestCase):
    def test_hosted_provider_is_refused_for_licensed_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError) as c:
            read_interviews.main(
                [
                    *("--config", str(CONFIG), "--split", "train", "--out", tmp),
                    *("--set", "llm.provider=together"),
                ]
            )
        self.assertIn("EULA", str(c.exception))


class CliRobustnessTests(unittest.TestCase):
    """Missing or unusable inputs end with a clear message and a non-zero status;
    mismatches between traces and labels are reported, not hidden."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        gc.write_daic_files(cls.root)
        cls.caller, _ = gc.scripted_caller("nesyprom")
        cls.traces = cls.root / "run" / "traces.jsonl"
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = read_interviews.main(
                [
                    *("--config", str(CONFIG), "--split", "train"),
                    *("--out", str(cls.root / "run"), *dataset_overrides(cls.root)),
                ],
                caller=cls.caller,
            )
        assert code == 0
        cls.labels = cls.root / "labels" / "train.csv"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def fit(self, traces: Path, labels: Path, out: str = "m.json") -> tuple[str, Path]:
        stderr = io.StringIO()
        target = self.root / out
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            fit_jpi.main(
                [
                    *("--traces", str(traces), "--labels", str(labels)),
                    *("--out", str(target), *FIT_ARGS[:1], "--max-iter=2"),
                ]
            )
        return stderr.getvalue(), target

    def write_labels(self, name: str, keep: list[str]) -> Path:
        path = self.root / name
        rows = [r for r in read_csv(self.labels) if r["Participant_ID"] in keep]
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_fit_warns_about_traces_without_a_label_and_fits_the_rest(self) -> None:
        labels = self.write_labels("five.csv", [f"90{i}" for i in range(1, 6)])
        warnings, model = self.fit(self.traces, labels)
        self.assertIn("1 of 6 traced participants have no label", warnings)
        self.assertIn("906", warnings)
        fit = json.loads(model.read_text())["fit"]
        self.assertEqual(fit["n_participants"], 5)

    def test_fit_warns_about_labelled_participants_without_a_trace(self) -> None:
        partial = self.root / "partial.jsonl"
        lines = self.traces.read_text().splitlines()[:4]
        partial.write_text("\n".join(lines) + "\n")
        warnings, model = self.fit(partial, self.labels, "partial.json")
        self.assertIn("2 of 6 labelled participants have no trace", warnings)
        self.assertEqual(json.loads(model.read_text())["fit"]["n_participants"], 4)

    def test_fit_without_any_matching_participant_fails(self) -> None:
        labels = self.write_labels("none.csv", ["901"])
        partial = self.root / "other.jsonl"
        partial.write_text("\n".join(self.traces.read_text().splitlines()[2:3]) + "\n")
        with self.assertRaises(SystemExit) as caught:
            self.fit(partial, labels)
        self.assertIn(
            "no participant has both a trace and a label", str(caught.exception)
        )

    def test_missing_files_exit_with_a_clear_message(self) -> None:
        gone = self.root / "gone"
        _, model = self.fit(self.traces, self.labels, "valid.json")
        cases = [
            (
                fit_jpi,
                ["--traces", str(gone), "--labels", str(self.labels)],
                "traces file not found",
            ),
            (
                fit_jpi,
                ["--traces", str(self.traces), "--labels", str(gone)],
                "labels file not found",
            ),
            (
                predict_jpi,
                ["--model", str(gone), "--traces", str(self.traces)],
                "model file not found",
            ),
            (
                predict_jpi,
                ["--model", str(model), "--traces", str(gone)],
                "traces file not found",
            ),
        ]
        for module, args, message in cases:
            with self.subTest(module=module.__name__, message=message):
                with self.assertRaises(SystemExit) as caught:
                    module.main([*args, "--out", str(self.root / "x")])
                self.assertIn(message, str(caught.exception))

    def test_an_empty_traces_file_has_no_usable_records(self) -> None:
        empty = self.root / "empty.jsonl"
        empty.write_text("\n")
        for module, args in (
            (fit_jpi, ["--labels", str(self.labels)]),
            (predict_jpi, ["--model", str(self.root / "m.json")]),
        ):
            with self.subTest(module=module.__name__):
                if module is predict_jpi:
                    self.fit(self.traces, self.labels)
                with self.assertRaises(SystemExit) as caught:
                    module.main(
                        [*args, "--traces", str(empty), "--out", str(self.root / "x")]
                    )
                self.assertIn("no usable records", str(caught.exception))

    def test_predict_rejects_a_file_that_is_not_a_model(self) -> None:
        not_model = self.root / "not_model.json"
        not_model.write_text('{"schema": "other"}')
        with self.assertRaises(SystemExit) as caught:
            predict_jpi.main(
                [*("--model", str(not_model), "--traces", str(self.traces)),
                 *("--out", str(self.root / "x"))]
            )  # fmt: skip
        self.assertIn("is not a fit_jpi model", str(caught.exception))

    def test_read_interviews_reports_failed_participants(self) -> None:
        real = MindPipeline.run

        def flaky(pipeline: MindPipeline, record: Record) -> RecordResult:
            if record.id == "902":
                raise RuntimeError("boom")
            return real(pipeline, record)

        out = self.root / "flaky"
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(MindPipeline, "run", flaky),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = read_interviews.main(
                [
                    *("--config", str(CONFIG), "--split", "train", "--out", str(out)),
                    *("--ids", "901,902", *dataset_overrides(self.root)),
                ],
                caller=self.caller,
            )
        self.assertEqual(code, 1)
        self.assertIn(
            "1 of 2 participants (1 new, 0 already done, 1 failed)", stdout.getvalue()
        )
        self.assertIn("failed: ['902']", stderr.getvalue())


class HelpTests(unittest.TestCase):
    def test_every_cli_has_help(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        expected = {
            "read_interviews": ["--config", "--split", "--out", "--workers", "--set"],
            "fit_jpi": ["--traces", "--labels", "--out", "--n-grid", "--cutoff"],
            "predict_jpi": ["--model", "--traces", "--out", "--jsonl"],
        }
        for name, flags in expected.items():
            done = subprocess.run(
                [sys.executable, "-m", f"nesyprom.cli.{name}", "--help"],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(done.returncode, 0, done.stderr)
            for flag in flags:
                self.assertIn(flag, done.stdout, f"{name} {flag}")


if __name__ == "__main__":
    unittest.main()
