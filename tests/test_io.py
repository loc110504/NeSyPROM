"""Transcript loading, result files and HTTP clients (mocked)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nesyprom import records
from nesyprom.data.daic_woz import transcript_segments
from nesyprom.llm import CachedClient, ContextOverflowError, LLMRequest, OllamaClient
from nesyprom.pipeline import MindPipeline, PipelineConfig
from nesyprom.runner import read_results, run_records
from nesyprom.spec import load_protocol

from .fakes import STANDARD_EVIDENCE, FakeLLM, caller_for, phq_record, source_profile
from .golden_common import load_interviews

FIXTURES = Path(__file__).resolve().parent / "fixtures"
PHQ = load_protocol("phq8")


class DataTests(unittest.TestCase):
    def test_daic_transcript_merges_turns_and_attaches_question(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "999_TRANSCRIPT.csv"
            path.write_text(
                "start_time\tstop_time\tspeaker\tvalue\n"
                "1\t2\tEllie\tthat's good\n"
                "2\t3\tEllie\thow have you been sleeping\n"
                "3\t4\tParticipant\tnot so well\n"
                "4\t5\tParticipant\ti wake up a lot\n"
                "5\t6\tParticipant\t<laughter>\n"
                "6\t7\tEllie\tokay\n"
                "7\t8\tParticipant\t<laughter>\n",
                encoding="utf-8",
            )
            segs = transcript_segments(path)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].text, "not so well i wake up a lot <laughter>")
        self.assertEqual(segs[0].context, "that's good how have you been sleeping")

    def test_read_results_skips_truncated_last_line(self) -> None:
        caller, _ = caller_for(FakeLLM(evidence_items=list(STANDARD_EVIDENCE)))
        pipe = MindPipeline(caller, PHQ, source_profile("daic_woz"), PipelineConfig())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.jsonl"
            run_records(pipe, [phq_record("a")], out, verbose=False)
            with open(out, "a", encoding="utf-8") as handle:
                handle.write('{"record_id": "b", "crit')
            self.assertEqual([r.record_id for r in read_results(out)], ["a"])


class ProbeTests(unittest.TestCase):
    def test_synthetic_interviews_load_as_records(self) -> None:
        recs = load_interviews(records, "phq8")
        self.assertEqual(len(recs), 6)
        for r in recs:
            self.assertTrue(r.segments)
            self.assertTrue(all(s.speaker == "Participant" for s in r.segments))
            self.assertTrue(set(r.gold) <= {c.id for c in PHQ.criteria})


class _Reply:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode()

    def __enter__(self) -> _Reply:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class ClientTests(unittest.TestCase):
    def test_ollama_body_sets_context_schema_and_logprobs(self) -> None:
        sent = {}

        def fake_urlopen(request, timeout):  # type: ignore[no-untyped-def]
            sent["body"] = json.loads(request.data)
            return _Reply(
                {
                    "message": {"content": '{"option": 1}'},
                    "prompt_eval_count": 100,
                    "eval_count": 5,
                    "done_reason": "stop",
                    "logprobs": [
                        {
                            "token": "1",
                            "logprob": -0.1,
                            "top_logprobs": [{"token": "2", "logprob": -2.0}],
                        }
                    ],
                }
            )

        client = OllamaClient("llama3.1:8b", num_ctx=8192)
        schema = {"type": "object"}
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            resp = client.complete(
                LLMRequest("sys", "user", schema, max_tokens=50, seed=3, logprobs=True)
            )
        body = sent["body"]
        self.assertEqual(body["options"]["num_ctx"], 8192)
        self.assertEqual(body["options"]["num_predict"], 50)
        self.assertEqual(body["options"]["temperature"], 0.0)
        self.assertEqual(body["format"], schema)
        self.assertTrue(body["logprobs"])
        self.assertEqual(resp.logprobs[0].top[0], ("2", -2.0))  # type: ignore[index]

    def test_ollama_refuses_prompts_that_would_be_truncated(self) -> None:
        client = OllamaClient(num_ctx=512)
        with self.assertRaises(ContextOverflowError):
            client.complete(LLMRequest("s", "x" * 5000, {}, max_tokens=100))

    def test_cache_roundtrip_keeps_logprobs(self) -> None:
        calls = []

        class Inner:
            model_id = "inner"

            def complete(self, request: LLMRequest):  # type: ignore[no-untyped-def]
                from nesyprom.llm import LLMResponse
                from nesyprom.llm.base import TokenLogprob

                calls.append(request)
                return LLMResponse(
                    "{}", 3, 1, logprobs=(TokenLogprob("1", -0.5, (("0", -1.0),)),)
                )

        with tempfile.TemporaryDirectory() as tmp:
            cache = CachedClient(Inner(), Path(tmp) / "c.sqlite")
            req = LLMRequest("s", "u", {}, logprobs=True)
            cache.complete(req)
            again = cache.complete(req)
            cache.close()
        self.assertEqual(len(calls), 1)
        self.assertTrue(again.cached)
        self.assertEqual(again.logprobs[0].top, (("0", -1.0),))  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
