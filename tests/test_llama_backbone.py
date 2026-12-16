"""Second backbone (Llama-3.1-8B-Instruct-FP8): configs differ from the Qwen ones
only in the llm block."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from nesyprom.llm import LLMRequest, build_client
from nesyprom.manifest import prompt_hash

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "configs" / "runs"
MODEL = "nvidia/Llama-3.1-8B-Instruct-FP8"
PAIRS = {
    "daic_woz_qwen35_9b.json": "daic_woz_llama31_8b.json",
    "e_daic_qwen35_9b.json": "e_daic_llama31_8b.json",
}


def load(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


class LlamaConfigTest(unittest.TestCase):
    def test_only_the_llm_block_and_note_differ_from_qwen(self) -> None:
        for qwen, llama in PAIRS.items():
            a, b = load(RUNS / qwen), load(RUNS / llama)
            for key in set(a) | set(b):
                if key not in ("llm", "_note"):
                    self.assertEqual(a.get(key), b.get(key), f"{llama}: {key}")

    def test_llm_block_changes_model_cache_and_drops_qwen_thinking_field(self) -> None:
        for qwen, llama in PAIRS.items():
            a, b = load(RUNS / qwen)["llm"], load(RUNS / llama)["llm"]
            self.assertEqual(b["model"], MODEL)
            self.assertNotIn("extra_body", b)
            self.assertIn("llama31_8b", b["cache"])
            for key in set(a) - {"model", "extra_body", "cache", "stream"}:
                self.assertEqual(a[key], b[key], f"{llama}: llm.{key}")

    def test_prompt_hash_equals_qwen_run(self) -> None:
        for qwen, llama in PAIRS.items():
            self.assertEqual(
                prompt_hash(load(RUNS / qwen), repo=ROOT),
                prompt_hash(load(RUNS / llama), repo=ROOT),
            )

    def test_cache_key_names_the_model(self) -> None:
        qwen = build_client(
            {**load(RUNS / "daic_woz_qwen35_9b.json")["llm"], "cache": None}
        )
        llama = build_client(
            {**load(RUNS / "daic_woz_llama31_8b.json")["llm"], "cache": None}
        )
        request = LLMRequest(system="s", user="u", schema={}, role="r")
        self.assertNotEqual(
            request.cache_key(qwen.model_id), request.cache_key(llama.model_id)
        )
        self.assertIn(MODEL, llama.model_id)
        self.assertNotIn(":xb", llama.model_id)  # no extra_body in the request


if __name__ == "__main__":
    unittest.main()
