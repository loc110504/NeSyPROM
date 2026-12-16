"""The shipped run configs, protocol and source profiles load and say what they should."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from nesyprom.pipeline import PipelineConfig
from nesyprom.spec import load_protocol, load_source_profile

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RUNS = sorted((CONFIGS / "runs").glob("*.json"))


def strings(node: Any) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, dict):
        return [s for v in node.values() for s in strings(v)]
    if isinstance(node, list):
        return [s for v in node for s in strings(v)]
    return []


class RunConfigTests(unittest.TestCase):
    def test_the_four_paper_runs_are_shipped(self) -> None:
        self.assertEqual(
            [p.stem for p in RUNS],
            [
                "daic_woz_llama31_8b",
                "daic_woz_qwen35_9b",
                "e_daic_llama31_8b",
                "e_daic_qwen35_9b",
            ],
        )

    def test_each_run_reads_with_the_final_settings(self) -> None:
        for path in RUNS:
            raw = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(path.name):
                self.assertEqual(load_protocol(raw["protocol"]).id, "phq8")
                self.assertEqual(
                    load_source_profile(raw["source"]).context_policy, "local_question"
                )
                pipeline = PipelineConfig.from_dict(raw["pipeline"])
                self.assertEqual(pipeline.routing_mode, "direct")
                self.assertEqual(pipeline.identifiability_mode, "v3")
                self.assertTrue(pipeline.use_logprobs)
                self.assertEqual(raw["llm"]["provider"], "local_openai")
                self.assertIs(raw["llm"]["stream"], True)
                self.assertEqual(raw["workers"], 8)
                self.assertNotIn("artifacts", raw)

    def test_no_machine_specific_text(self) -> None:
        for path in CONFIGS.rglob("*.json"):
            for text in strings(json.loads(path.read_text(encoding="utf-8"))):
                for bad in ("/hom" + "e/", "/mn" + "t/", "C:\\", "@", ".edu", ".ai"):
                    self.assertNotIn(bad, text, path.name)
                if text.startswith("http"):
                    self.assertTrue(text.startswith("http://localhost"), text)

    def test_every_source_and_protocol_loads(self) -> None:
        for path in (CONFIGS / "sources").glob("*.json"):
            self.assertEqual(load_source_profile(path.stem).id, path.stem)
        for path in (CONFIGS / "protocols").glob("*.json"):
            self.assertEqual(load_protocol(path.stem).id, path.stem)


if __name__ == "__main__":
    unittest.main()
