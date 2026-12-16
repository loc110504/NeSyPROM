"""End-to-end pipeline behaviour with a scripted LLM (no network)."""

from __future__ import annotations

import unittest

from nesyprom.pipeline import MindPipeline, PipelineConfig
from nesyprom.spec import load_protocol
from nesyprom.trace import RecordResult

from .fakes import STANDARD_EVIDENCE, FakeLLM, caller_for, phq_record, source_profile

PHQ = load_protocol("phq8")
DAIC = source_profile("daic_woz")


def make(fake: FakeLLM, **cfg: object) -> tuple[MindPipeline, object]:
    caller, client = caller_for(fake)
    return MindPipeline(caller, PHQ, DAIC, PipelineConfig(**cfg)), client  # type: ignore[arg-type]


def standard_fake() -> FakeLLM:
    return FakeLLM(
        evidence_items=list(STANDARD_EVIDENCE),
        drafts={
            "Feeling down, depressed, or hopeless": (
                1,
                [1, 2],
                ["hedging"],
                {0: 0.1, 1: 0.6, 2: 0.3},
            ),
            "Trouble falling or staying asleep, or sleeping too much": (
                2,
                [2],
                [],
                {1: 0.1, 2: 0.85, 3: 0.05},
            ),
            "Little interest or pleasure in doing things": (
                0,
                [0],
                [],
                {0: 0.9, 1: 0.1},
            ),
        },
    )


class PipelineTests(unittest.TestCase):
    def test_quote_verifier_rejects_fabrication_and_interviewer_text(self) -> None:
        pipe, _ = make(standard_fake())
        res = pipe.run(phq_record())
        reasons = {(r.criterion_id, r.reason) for r in res.rejections}
        self.assertIn(("phq8_4_tired", "not_verbatim"), reasons)
        self.assertIn(
            ("phq8_2_depressed", "not_verbatim"), reasons
        )  # quoted the question
        self.assertEqual(res.criteria["phq8_4_tired"].state, "insufficient_evidence")

    def test_insufficient_evidence_policy_and_recheck(self) -> None:
        fake = standard_fake()
        fake.recheck_items = [
            {
                "criterion": "phq8_5_appetite",
                "segment": "t002",
                "quote": "just work stress",
                "stance": "unclear",
                "relevance": "low",
                "time_expression": "",
            }
        ]
        caller, _ = caller_for(fake)
        pipe = MindPipeline(
            caller,
            PHQ,
            DAIC,
            PipelineConfig(),
            insufficient_policy={"phq8_4_tired": "1"},
        )
        res = pipe.run(phq_record())
        tired = res.criteria["phq8_4_tired"]
        self.assertEqual(
            (tired.final_code, tired.state, tired.recheck_done),
            ("1", "insufficient_evidence", True),
        )
        appetite = res.criteria["phq8_5_appetite"]
        self.assertEqual(appetite.evidence[0].origin, "recheck")
        self.assertTrue(appetite.draft.flags["sparse"])

    def test_safety_override_uses_unscored_criterion(self) -> None:
        res = make(standard_fake())[0].run(phq_record())
        self.assertTrue(res.safety["flag"])
        self.assertEqual(res.safety["hits"][0]["criterion"], "phq8_safety_self_harm")
        self.assertNotIn("phq8_safety_self_harm", res.aggregate["item_scores"])

    def test_trace_roundtrip(self) -> None:
        res = make(standard_fake())[0].run(phq_record())
        again = RecordResult.from_dict(res.to_dict())
        self.assertEqual(again.to_dict(), res.to_dict())

    def test_failed_draft_marks_criterion_failed(self) -> None:
        fake = standard_fake()
        original = fake.__call__

        def broken(req):  # type: ignore[no-untyped-def]
            if req.role == "m2.draft" and "Trouble falling" in req.user:
                return "not json"
            return original(req)

        caller, _ = caller_for(fake)
        caller.client.responder = broken  # type: ignore[attr-defined]
        res = MindPipeline(caller, PHQ, DAIC, PipelineConfig()).run(phq_record())
        self.assertEqual(res.criteria["phq8_3_sleep"].state, "failed")

    def test_evidence_validity_counts_all_proposals(self) -> None:
        res = make(standard_fake())[0].run(phq_record())
        self.assertEqual(res.cost["evidence_proposals"], len(STANDARD_EVIDENCE))
        # two fabricated quotations in STANDARD_EVIDENCE are rejected
        self.assertEqual(res.cost["evidence_verified"], len(STANDARD_EVIDENCE) - 2)


if __name__ == "__main__":
    unittest.main()
