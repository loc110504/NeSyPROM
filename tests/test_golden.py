"""Golden equivalence with the original implementation of the method.

The fixtures (``fixtures/golden_*.json``, synthetic content only) were written by
running ``golden_common`` on the original implementation. Here the same functions run on
``nesyprom``: the reader must send the same LLM requests and produce the same
trace fields that the joint model consumes, and the joint model must fit and
predict the same numbers.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from . import golden_common as gc

ROOT = Path(__file__).resolve().parents[1]
RUN_CONFIG = ROOT / "configs" / "runs" / "daic_woz_qwen35_9b.json"
#: Floats are compared to 1e-9 (relative or absolute) so that a different libm
#: does not break the test; on the machine that wrote the fixtures they are equal.
TOL = 1e-9


def fixture(name: str) -> dict[str, Any]:
    data = json.loads((gc.FIXTURES / name).read_text(encoding="utf-8"))
    data.pop("note")
    return dict(data)


class ReaderGoldenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gold = fixture("golden_reader.json")
        cls.got = gc.reader_run("nesyprom", RUN_CONFIG)

    def test_run_config_uses_the_original_pipeline_settings(self) -> None:
        self.assertEqual(self.got["pipeline"], self.gold["pipeline"])
        self.assertEqual(self.got["source"], self.gold["source"])

    def test_every_llm_request_is_identical(self) -> None:
        self.assertEqual(sorted(self.got["requests"]), sorted(self.gold["requests"]))
        for rid, expected in self.gold["requests"].items():
            got = self.got["requests"][rid]
            self.assertEqual(len(got), len(expected), rid)
            for n, (a, b) in enumerate(zip(got, expected, strict=True)):
                # role, system, user, schema, max_tokens, temperature, seed, logprobs
                self.assertEqual(a, b, f"{rid} request {n} ({b['role']})")

    def test_traces_are_identical(self) -> None:
        self.assertEqual(self.got["traces"], self.gold["traces"])

    def test_trace_config_is_identical_but_for_the_memory_store(self) -> None:
        # The original implementation also logged the fingerprint of an empty, unused memory
        # store; this release has no memory store.
        expected = {
            k: v
            for k, v in self.gold["trace_config"].items()
            if k not in ("memory_fingerprint", "memory_frozen")
        }
        self.assertEqual(self.got["trace_config"], expected)

    def test_fields_consumed_by_the_joint_model_are_identical(self) -> None:
        self.assertEqual(self.got["observations"], self.gold["observations"])
        self.assertEqual(self.got["people"], self.gold["people"])

    def test_the_fixture_exercises_the_reader(self) -> None:
        roles = {q["role"] for rs in self.gold["requests"].values() for q in rs}
        self.assertEqual(roles, {"m1.evidence", "m1.recheck", "m2.draft"})
        states = {
            c["identifiability"]
            for t in self.gold["traces"].values()
            for c in t["criteria"].values()
        }
        self.assertGreaterEqual(len(states), 3)
        self.assertTrue(any(t["rejections"] for t in self.gold["traces"].values()))


class JpiGoldenTests(unittest.TestCase):
    def test_simulated_fit_and_predictions_match(self) -> None:
        gold = fixture("golden_jpi.json")
        run = gc.jpi_simulation("nesyprom")
        self.assertEqual(run["n_iter"], gold["n_iter"])
        self.assertEqual(run["converged"], gold["converged"])
        gc.assert_close(self, run["model"], gold["model"], TOL, "model")
        gc.assert_close(self, run["predictions"], gold["predictions"], TOL, "pred")


if __name__ == "__main__":
    unittest.main()
