"""NeSyPROM input changes (V3-1..V3-4): context policy, evidence funnel,
factorized identifiability and scorer-input variants. Offline, synthetic text only."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from typing import Any

from nesyprom.data.daic_woz import load_daic_woz
from nesyprom.llm import LLMRequest
from nesyprom.modules.draft import PromptTooLongError
from nesyprom.modules.identifiability import (
    basis_of,
    compatible_set,
    factorize,
    identifiability_state,
)
from nesyprom.pipeline import MindPipeline, PipelineConfig
from nesyprom.records import Record, Segment
from nesyprom.spec import (
    SpecError,
    load_protocol,
    source_from_dict,
)
from nesyprom.trace import CriterionTrace, EvidenceItem, RecordResult

from .fakes import FIXTURE_SOURCES, FakeLLM, caller_for, source_profile
from .v3_capture import capture, keys, probe_record

ROOT = Path(__file__).resolve().parents[1]
PHQ = load_protocol("phq8")
SLEEP = PHQ.criterion("phq8_3_sleep")
P0 = "daic_woz_participant_only"
P1 = "daic_woz"
LOCAL_Q = "daic_woz_local_question"
MARKER = "zebra-question-marker"

# sha256 over the cache keys of every request of one role, captured under the v2 code
# (before V3-1..V3-4) on the synthetic interviews with the scripted LLM of v3_capture.
V2_HASHES: dict[str, dict[str, Any]] = {
    "daic_woz_participant_only/0": {
        "m1.evidence": "3856d9add4fe1685348551ac92bdde172473354dfda174565034f6fefa4c0420",
        "m1.recheck": "f5600a3339b99b8fff5186a8510999aea0c3ddaad83bfbc1d68a46252899e7f8",
        "m2.draft": "e0a0001899c268f99b1d4aa74202550d9f79ca2ea5ad331b8545c27b97431509",
        "_n": 11,
    },
    "daic_woz_participant_only/1": {
        "m1.evidence": "f98902be3c440c9814d7274c5339f63ce86f4492aeb875f10e9cb3a8c7bae9d9",
        "m1.recheck": "62a302095e43a1f3d902d82a9a57d39fe20c7ac3091f96c25cae8bc61c69db51",
        "m2.draft": "77922b2f3c5b83d5061a8abbc3a16d92cd68fc3002846d179637367865a03d17",
        "_n": 10,
    },
    "daic_woz/0": {
        "m1.evidence": "a700c7ed39a156b0bde3ed0aa647977b160640b5a51be073cb9bd10cebc27be7",
        "m1.recheck": "e36b8a0848bc8429dcc8d288905754d31be7647cb6f7c7b178d3cbcfd5794a90",
        "m2.draft": "95998ad2220872620acd1a1337f46b4061b74447c45190bac662a433587b6e7a",
        "_n": 11,
    },
    "daic_woz/1": {
        "m1.evidence": "1f1f15882d6160e1db0712b1f52da31ab4918461b2e4c8c63b60625fcc39cd5d",
        "m1.recheck": "7288c3d5d34e177f4a4e98d9fca859c75c4bb4ec2a8edf05e7127b1fa1caa82d",
        "m2.draft": "1403e3d47a12ac40e2f18493827f3bdc9e02be51243dc3f567ac7f4ecd9212d4",
        "_n": 11,
    },
}


def digests(requests: list[LLMRequest]) -> dict[str, Any]:
    by: dict[str, list[str]] = defaultdict(list)
    for request, key in zip(requests, keys(requests), strict=True):
        by[request.role].append(key)
    out: dict[str, Any] = {
        role: hashlib.sha256("\n".join(v).encode()).hexdigest()
        for role, v in sorted(by.items())
    }
    out["_n"] = len(requests)
    return out


def item(
    quote: str,
    stance: str = "supports",
    relevance: str = "high",
    scope: str = "in_window",
    phrase: str = "",
    eid: str = "E1",
) -> EvidenceItem:
    return EvidenceItem(
        eid,
        SLEEP.id,
        "t001",
        quote,
        "",
        relevance,  # type: ignore[arg-type]
        stance,  # type: ignore[arg-type]
        "",
        "extract",
        "exact",
        scope,  # type: ignore[arg-type]
        phrase,
    )


def proposal(
    criterion: str, segment: str, quote: str, stance: str = "supports", **extra: str
) -> dict[str, str]:
    return {
        "criterion": criterion,
        "segment": segment,
        "quote": quote,
        "stance": stance,
        "relevance": "high",
        "time_expression": "",
        **extra,
    }


def qa_record() -> Record:
    segs = (
        Segment("t001", "yeah a lot", "Participant", f"{MARKER} how is your sleep"),
        Segment("t002", "not really", "Participant", ""),
        Segment(
            "t003",
            "i wake up three times a night most nights",
            "Participant",
            f"{MARKER} tell me about your nights",
        ),
        Segment(
            "t004",
            "i love hiking with my dog on weekends",
            "Participant",
            f"{MARKER} what do you enjoy",
        ),
        Segment(
            "t005",
            "last year i ate too much but these days i eat a lot more",
            "Participant",
            "",
        ),
    )
    return Record("r1", "daic_woz", "phq8", segs)


SLEEP_ID = "phq8_3_sleep"
APPETITE_ID = "phq8_5_appetite"
FUNNEL_PROPOSALS = [
    proposal(SLEEP_ID, "t001", "yeah a lot"),  # topicless, has a question
    proposal(SLEEP_ID, "t002", "not really", "against"),  # topicless, no question
    proposal(SLEEP_ID, "t003", "i wake up three times a night"),
    proposal(SLEEP_ID, "t003", "i wake up three times a night"),  # exact duplicate
    proposal(SLEEP_ID, "t003", "wake up three times"),  # contained in the longer quote
    proposal(SLEEP_ID, "t001", f"{MARKER} how is your sleep"),  # interviewer wording
    proposal("phq8_1_anhedonia", "t004", "i love hiking with my dog", "against"),
    {
        **proposal(
            APPETITE_ID, "t005", "last year i ate too much but these days i eat"
        ),
        "temporal_scope": "historical",
        "relevance": "low",
    },
]


def run(
    source: str,
    record: Record,
    fake: FakeLLM,
    **options: Any,
) -> tuple[RecordResult, list[LLMRequest]]:
    caller, client = caller_for(fake)
    pipe = MindPipeline(caller, PHQ, source_profile(source), PipelineConfig(**options))
    result = pipe.run(record)
    return result, list(client.requests)  # type: ignore[attr-defined]


class PromptInvarianceTests(unittest.TestCase):
    def test_default_options_keep_v2_cache_keys(self) -> None:
        for name, expected in V2_HASHES.items():
            source, index = name.split("/")
            with self.subTest(name):
                requests, _ = capture(source, probe_record(int(index)))
                self.assertEqual(digests(requests), expected)

    def test_explicit_defaults_keep_v2_cache_keys(self) -> None:
        for name, expected in V2_HASHES.items():
            source, index = name.split("/")
            with self.subTest(name):
                requests, _ = capture(
                    source,
                    probe_record(int(index)),
                    identifiability_mode="v2",
                    draft_input="evidence",
                    draft_absent=False,
                )
                self.assertEqual(digests(requests), expected)

    def test_v3_identifiability_changes_no_prompt(self) -> None:
        requests, _ = capture(P0, probe_record(0), identifiability_mode="v3")
        self.assertEqual(digests(requests), V2_HASHES[f"{P0}/0"])


class SourceProfileTests(unittest.TestCase):
    def test_policy_of_existing_profiles_is_derived(self) -> None:
        self.assertEqual(source_profile(P0).context_policy, "none")
        self.assertEqual(source_profile(P1).context_policy, "full_qa")

    def test_local_question_profile(self) -> None:
        src = source_profile(LOCAL_Q)
        self.assertEqual(src.context_policy, "local_question")
        # downstream prompts must not show the question
        self.assertFalse(src.question_context)

    def test_inconsistent_policy_is_rejected(self) -> None:
        base = json.loads(
            (FIXTURE_SOURCES / "daic_woz.json").read_text(encoding="utf-8")
        )
        with self.assertRaises(SpecError):
            source_from_dict({**base, "context_policy": "local_question"})
        with self.assertRaises(SpecError):
            source_from_dict({**base, "context_policy": "none"})
        with self.assertRaises(SpecError):
            source_from_dict(
                {**base, "context_policy": "bogus", "question_context": False}
            )


class LoaderTests(unittest.TestCase):
    def load(self, source: str) -> Record:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "999_TRANSCRIPT.csv").write_text(
                "start_time\tstop_time\tspeaker\tvalue\n"
                "0\t1\tEllie\thi how are you\n"
                "1\t2\tParticipant\tfine thanks\n"
                "2\t3\tEllie\thow have you been sleeping\n"
                "3\t4\tEllie\tlately\n"
                "4\t5\tParticipant\tnot great\n"
                "5\t6\tEllie\tokay\n"
                "6\t7\tParticipant\tyeah\n",
                encoding="utf-8",
            )
            (root / "labels.csv").write_text(
                "Participant_ID,PHQ8_Binary,PHQ8_Score,Gender\n999,0,5,female\n",
                encoding="utf-8",
            )
            return load_daic_woz(
                PHQ,
                transcripts_dir=root,
                labels_csv=root / "labels.csv",
                split="train",
                source=source_profile(source),
            )[0]

    def test_interviewer_turns_are_exposed_under_every_policy(self) -> None:
        for source in (P0, LOCAL_Q, P1):
            with self.subTest(source):
                rec = self.load(source)
                self.assertEqual(
                    rec.metadata["interviewer_turns"],
                    ("hi how are you", "how have you been sleeping lately", "okay"),
                )

    def test_segment_context_follows_the_policy(self) -> None:
        self.assertEqual({s.context for s in self.load(P0).segments}, {""})
        for source in (LOCAL_Q, P1):
            with self.subTest(source):
                ctx = [s.context for s in self.load(source).segments]
                self.assertEqual(ctx[0], "hi how are you")
                self.assertEqual(ctx[1], "how have you been sleeping lately")


class LocalQuestionTests(unittest.TestCase):
    def fake(self) -> FakeLLM:
        return FakeLLM(evidence_items=list(FUNNEL_PROPOSALS))

    def sleep_quotes(self, source: str, **options: Any) -> dict[str, EvidenceItem]:
        result, _ = run(source, qa_record(), self.fake(), **options)
        return {e.quote: e for e in result.criteria[SLEEP_ID].evidence}

    def test_extractor_sees_question_as_referent_only_context(self) -> None:
        _, requests = run(LOCAL_Q, qa_record(), self.fake())
        user = next(r.user for r in requests if r.role == "m1.evidence")
        self.assertIn(f"{MARKER} how is your sleep", user)
        self.assertIn("yeah a lot", user)
        self.assertRegex(user, r"(?i)context only")
        self.assertRegex(user, r"(?i)never quote")

    def test_short_reply_passes_only_with_a_question(self) -> None:
        quotes = self.sleep_quotes(LOCAL_Q)
        self.assertIn("yeah a lot", quotes)  # question context + attributed
        self.assertNotIn("not really", quotes)  # no question context

    def test_policy_none_and_full_qa_are_unchanged(self) -> None:
        none = self.sleep_quotes(P0)
        self.assertNotIn("yeah a lot", none)
        self.assertNotIn("not really", none)
        full = self.sleep_quotes(P1)
        self.assertIn("yeah a lot", full)
        self.assertIn("not really", full)

    def test_resolved_reply_carries_a_code_written_gloss(self) -> None:
        quotes = self.sleep_quotes(LOCAL_Q)
        self.assertEqual(quotes["yeah a lot"].gloss, "reply to a question about sleep")
        self.assertEqual(quotes["i wake up three times a night"].gloss, "")
        for e in quotes.values():
            self.assertNotIn(MARKER, e.gloss + e.quote + e.context)
        for e in self.sleep_quotes(P1).values():
            self.assertEqual(e.gloss, "")

    def test_interviewer_wording_never_reaches_the_reader_prompt(self) -> None:
        result, requests = run(LOCAL_Q, qa_record(), self.fake())
        roles = {r.role for r in requests}
        self.assertTrue({"m1.evidence", "m2.draft"} <= roles)
        for r in requests:
            if r.role.startswith("m1."):
                continue
            self.assertNotIn(MARKER, r.system + r.user, r.role)
        glossed = [
            r.user
            for r in requests
            if r.role == "m2.draft" and "reply to a question about sleep" in r.user
        ]
        self.assertEqual(len(glossed), 1)
        # the interviewer's own words are not evidence: the verifier rejects them
        self.assertTrue(
            any(
                rej.criterion_id == SLEEP_ID and rej.reason == "not_verbatim"
                for rej in result.rejections
            )
        )
        for trace in result.criteria.values():
            for e in trace.evidence:
                self.assertNotIn(MARKER, e.quote + e.context)

    def test_quotes_are_still_verified_against_participant_text(self) -> None:
        quotes = self.sleep_quotes(LOCAL_Q)
        self.assertNotIn(f"{MARKER} how is your sleep", quotes)


class FunnelTests(unittest.TestCase):
    def funnels(
        self, source: str = P1, **options: Any
    ) -> tuple[dict[str, dict[str, int]], RecordResult]:
        fake = FakeLLM(evidence_items=list(FUNNEL_PROPOSALS))
        result, _ = run(source, qa_record(), fake, **options)
        return {cid: t.funnel for cid, t in result.criteria.items()}, result

    def test_counts_add_up_for_every_criterion(self) -> None:
        for source in (P0, P1, LOCAL_Q):
            funnels, _ = self.funnels(source)
            for cid, f in funnels.items():
                with self.subTest(f"{source}/{cid}"):
                    drops = f["quote_rejected"] + f["topicless"] + f["dedup"]
                    self.assertEqual(
                        f["extracted"], f["kept"] + drops + f["truncated_topk"]
                    )

    def test_known_counts(self) -> None:
        f = self.funnels(LOCAL_Q)[0][SLEEP_ID]
        self.assertEqual(
            f,
            {
                "extracted": 6,
                "quote_rejected": 1,  # the interviewer wording
                "topicless": 1,  # "not really" has no question
                "topicless_resolved": 1,  # "yeah a lot" passed through its question
                "rescoped_historical": 0,
                "low_relevance": 0,
                "dedup": 2,  # exact duplicate + contained quote
                "truncated_topk": 0,
                "kept": 2,
            },
        )
        p0 = self.funnels(P0)[0][SLEEP_ID]
        self.assertEqual(
            (p0["topicless"], p0["topicless_resolved"], p0["kept"]), (2, 0, 1)
        )

    def test_rescoped_historical_and_low_relevance_are_counted(self) -> None:
        f = self.funnels(P1)[0][APPETITE_ID]
        self.assertEqual((f["rescoped_historical"], f["low_relevance"]), (1, 1))
        self.assertEqual(f["extracted"], f["kept"])

    def test_top_k_truncation_is_counted(self) -> None:
        funnels, _ = self.funnels(P1, max_per_criterion=1)
        f = funnels[SLEEP_ID]
        self.assertEqual((f["kept"], f["truncated_topk"]), (1, 2))
        self.assertEqual(
            f["extracted"], f["kept"] + f["quote_rejected"] + f["dedup"] + 2
        )

    def test_recheck_funnel_is_merged_and_still_adds_up(self) -> None:
        first = {
            **proposal(APPETITE_ID, "t005", "i eat a lot more"),
            "relevance": "low",
        }
        fake = FakeLLM(
            evidence_items=[first],
            recheck_items=[
                first,
                proposal(APPETITE_ID, "t005", "last year i ate too much"),
            ],
        )
        result, _ = run(P1, qa_record(), fake)
        trace = result.criteria[APPETITE_ID]
        self.assertTrue(trace.recheck_done)
        f = trace.funnel
        self.assertEqual(f["kept"], len(trace.evidence))
        self.assertEqual(f["extracted"], 3)
        self.assertEqual(f["dedup"], 1)  # the repeated item merged into the old one
        self.assertEqual(
            f["extracted"],
            f["kept"]
            + f["quote_rejected"]
            + f["topicless"]
            + f["dedup"]
            + f["truncated_topk"],
        )

    def test_funnel_has_no_effect_on_the_outcome(self) -> None:
        a, _ = run(P1, qa_record(), FakeLLM(evidence_items=list(FUNNEL_PROPOSALS)))
        for trace in a.criteria.values():
            self.assertEqual(
                set(trace.funnel),
                {
                    "extracted",
                    "quote_rejected",
                    "topicless",
                    "topicless_resolved",
                    "rescoped_historical",
                    "low_relevance",
                    "dedup",
                    "truncated_topk",
                    "kept",
                },
            )

    def test_old_traces_without_new_fields_still_load(self) -> None:
        result, _ = run(P1, qa_record(), FakeLLM(evidence_items=list(FUNNEL_PROPOSALS)))
        raw = result.to_dict()
        new_fields = {"funnel", "presence", "frequency_info", "score_identifiable"}
        for crit in raw["criteria"].values():
            for field in new_fields:
                crit.pop(field, None)
            for ev in crit["evidence"]:
                ev.pop("gloss", None)
        old = RecordResult.from_dict(raw)
        for trace in old.criteria.values():
            self.assertEqual(trace.funnel, {})
            self.assertEqual(trace.presence, "")
            self.assertFalse(trace.score_identifiable)
        again = RecordResult.from_dict(result.to_dict())
        self.assertEqual(
            again.criteria[SLEEP_ID].funnel, result.criteria[SLEEP_ID].funnel
        )
        self.assertIsInstance(old.criteria[SLEEP_ID], CriterionTrace)


class FactorizationTests(unittest.TestCase):
    # (name, items, state, presence, frequency_info, identifiable, v3 basis)
    CASES: list[tuple[str, list[EvidenceItem], str, str, str, bool, str]] = [
        ("empty", [], "ABSENT", "none", "none", False, "IMPUTED"),
        (
            "historical only",
            [item("i slept badly last year", scope="historical")],
            "OUT_OF_WINDOW",
            "none",
            "none",
            False,
            "IMPUTED",
        ),
        (
            "low relevance only",
            [item("i sleep badly", relevance="low")],
            "RELEVANT_INSUFFICIENT",
            "none",
            "none",
            False,
            "INFERRED",
        ),
        (
            "unqualified denial",
            [item("i sleep fine", "against")],
            "NEGATED",
            "denied",
            "none",
            True,
            "IDENTIFIED",
        ),
        (
            "qualified denial",
            [item("not really sleeping that well", "against")],
            "NEGATED",
            "denied",
            "none",
            False,
            "INFERRED",
        ),
        (
            "support, no frequency",
            [item("i sleep badly")],
            "SUPPORTED_RANGE",
            "supported",
            "range",
            False,
            "INFERRED",
        ),
        (
            "support, frequency phrase",
            [item("i sleep badly most nights", phrase="most nights")],
            "SUPPORTED_SPECIFIC",
            "supported",
            "specific",
            False,
            "INFERRED",
        ),
        (
            "support, explicit days",
            [item("i wake up three nights a week")],
            "SUPPORTED_SPECIFIC",
            "supported",
            "specific",
            True,
            "IDENTIFIED",
        ),
        (
            "support + overlapping denial",
            [
                item("i sleep badly"),
                item("not really sleeping that well", "against", eid="E2"),
            ],
            "SUPPORTED_RANGE",
            "mixed",
            "range",
            True,
            "IDENTIFIED",
        ),
        (
            "support + disjoint denial",
            [
                item("i wake up every night", phrase="every night"),
                item("i sleep fine", "against", eid="E2"),
            ],
            "CONFLICTING",
            "mixed",
            "specific",
            False,
            "INFERRED",
        ),
    ]

    def test_truth_table(self) -> None:
        for name, items, state, presence, freq, identifiable, basis in self.CASES:
            with self.subTest(name):
                self.assertEqual(identifiability_state(items, SLEEP), state)
                f = factorize(items, SLEEP)
                self.assertEqual(
                    (f.presence, f.frequency_info, f.score_identifiable),
                    (presence, freq, identifiable),
                )
                self.assertEqual(
                    f.score_identifiable, len(compatible_set(items, SLEEP)) == 1
                )
                self.assertEqual(basis_of(state, f.score_identifiable), basis)  # type: ignore[arg-type]

    def test_basis_of_without_factor_is_the_v2_mapping(self) -> None:
        self.assertEqual(basis_of("SUPPORTED_RANGE"), "IDENTIFIED")
        self.assertEqual(basis_of("NEGATED"), "IDENTIFIED")

    def run_trace(self, items: list[dict[str, str]], **options: Any) -> CriterionTrace:
        result, _ = run(P1, qa_record(), FakeLLM(evidence_items=items), **options)
        return result.criteria[SLEEP_ID]

    def test_mixed_support_and_denial_keeps_both_sides(self) -> None:
        items = [
            proposal(SLEEP_ID, "t003", "i wake up three times a night"),
            proposal(SLEEP_ID, "t002", "not really", "against"),
        ]
        v2 = self.run_trace(items)
        v3 = self.run_trace(items, identifiability_mode="v3")
        self.assertEqual(v2.presence, "")
        self.assertEqual(v3.presence, "mixed")
        self.assertEqual({e.stance for e in v3.evidence}, {"supports", "against"})
        self.assertEqual(v3.compatible, ["1"])  # the intersection of both sides
        self.assertTrue(v3.score_identifiable)
        # the deterministic conflict flag already relabels a two-sided item
        # CONFLICTING after the draft, in v2 and in v3 alike
        self.assertEqual((v2.identifiability, v2.basis), ("CONFLICTING", "INFERRED"))
        self.assertEqual((v3.identifiability, v3.basis), ("CONFLICTING", "INFERRED"))

    def test_range_is_inferred_in_v3_and_identified_in_v2(self) -> None:
        items = [proposal(SLEEP_ID, "t003", "i wake up three times a night")]
        v2 = self.run_trace(items)
        v3 = self.run_trace(items, identifiability_mode="v3")
        self.assertEqual(
            (v2.identifiability, v2.basis), ("SUPPORTED_RANGE", "IDENTIFIED")
        )
        self.assertEqual(
            (v3.identifiability, v3.basis), ("SUPPORTED_RANGE", "INFERRED")
        )
        self.assertEqual(
            (v3.presence, v3.frequency_info, v3.score_identifiable),
            ("supported", "range", False),
        )

    def test_triggers_are_unchanged_in_v3(self) -> None:
        fake = FakeLLM(evidence_items=list(FUNNEL_PROPOSALS))
        a, _ = run(P1, qa_record(), fake)
        b, _ = run(
            P1,
            qa_record(),
            FakeLLM(evidence_items=list(FUNNEL_PROPOSALS)),
            identifiability_mode="v3",
        )
        for cid in a.criteria:
            self.assertEqual(
                a.criteria[cid].identifiability, b.criteria[cid].identifiability
            )
            self.assertEqual(a.criteria[cid].recheck_done, b.criteria[cid].recheck_done)
            self.assertEqual(a.criteria[cid].final_code, b.criteria[cid].final_code)

    def test_v3_needs_identifiability(self) -> None:
        with self.assertRaises(ValueError):
            PipelineConfig(identifiability_mode="v3", identifiability=False)
        with self.assertRaises(ValueError):
            PipelineConfig(identifiability_mode="v4")  # type: ignore[arg-type]


def draft_record() -> Record:
    segs = (
        Segment("t001", "yeah a lot", "Participant", f"{MARKER} how is your sleep"),
        Segment("t002", "i wake up three times a night", "Participant", "tell me more"),
        Segment(
            "t003", "i love hiking with my dog", "Participant", "what do you enjoy"
        ),
    )
    return Record(
        "r2",
        "daic_woz",
        "phq8",
        segs,
        metadata={
            "interviewer_turns": (
                "how is your sleep",
                "tell me more",
                "what do you enjoy",
            )
        },
    )


class DraftInputTests(unittest.TestCase):
    def fake(self) -> FakeLLM:
        return FakeLLM(
            evidence_items=[
                proposal(SLEEP_ID, "t002", "i wake up three times a night"),
                proposal(
                    "phq8_1_anhedonia", "t003", "i love hiking with my dog", "against"
                ),
            ]
        )

    def draft(
        self, source: str, criterion: str = SLEEP_ID, **options: Any
    ) -> LLMRequest:
        _, requests = run(source, draft_record(), self.fake(), **options)
        return next(
            r
            for r in requests
            if r.role == "m2.draft"
            and f"Criterion: {PHQ.criterion(criterion).name}" in r.user
        )

    def test_transcript_index_shows_every_participant_turn_and_no_interviewer(
        self,
    ) -> None:
        r = self.draft(P1, draft_input="transcript_index")
        for text in (
            "yeah a lot",
            "i wake up three times a night",
            "i love hiking with my dog",
        ):
            self.assertIn(text, r.user)
        for seg_id in ("t001", "t002", "t003"):
            self.assertIn(f"[{seg_id}]", r.user)
        for turn in ("how is your sleep", "tell me more", "what do you enjoy", MARKER):
            self.assertNotIn(turn, r.system + r.user)
        # the kept evidence of this criterion is pointed to by id
        self.assertRegex(r.user, r"E\d+\s*[=:(]\s*t002")
        self.assertNotRegex(r.user, r"E\d+\s*[=:(]\s*t003")

    def test_transcript_index_keeps_the_v2_rubric_and_schema(self) -> None:
        base = self.draft(P1)
        r = self.draft(P1, draft_input="transcript_index")
        self.assertEqual(r.schema, base.schema)
        for part in ("Options:", "How to rate:", "Reading defaults:", "Return JSON:"):
            self.assertIn(part, r.user)
        rubric = base.user.split("Reading defaults:")[1].split("Return JSON:")[0]
        self.assertIn(rubric, r.user)
        self.assertEqual(r.max_tokens, base.max_tokens)

    def test_questions_only_shows_interviewer_turns_and_nothing_else(self) -> None:
        r = self.draft(P0, draft_input="questions_only")
        for turn in ("how is your sleep", "tell me more", "what do you enjoy"):
            self.assertIn(turn, r.user)
        for text in (
            "yeah a lot",
            "i wake up three times a night",
            "i love hiking with my dog",
        ):
            self.assertNotIn(text, r.system + r.user)
        self.assertNotRegex(r.user, r"\[E\d+\]")
        self.assertIn("Options:", r.user)

    def test_questions_only_falls_back_to_segment_questions(self) -> None:
        rec = draft_record()
        bare = Record(rec.id, rec.source_id, rec.protocol_id, rec.segments)
        _, requests = run(P1, bare, self.fake(), draft_input="questions_only")
        user = next(r.user for r in requests if r.role == "m2.draft")
        self.assertIn("tell me more", user)
        self.assertIn("what do you enjoy", user)

    def test_questions_only_without_interviewer_text_is_an_error(self) -> None:
        segs = tuple(Segment(s.id, s.text, s.speaker) for s in draft_record().segments)
        with self.assertRaisesRegex(ValueError, "interviewer"):
            run(
                P0,
                Record("r3", "daic_woz", "phq8", segs),
                self.fake(),
                draft_input="questions_only",
            )

    def test_absent_items_are_drafted_only_with_draft_absent(self) -> None:
        absent = "phq8_4_tired"
        off, off_requests = run(
            P1, draft_record(), self.fake(), draft_input="transcript_index"
        )
        self.assertTrue(off.criteria[absent].imputed)
        self.assertEqual(
            sum(r.role == "m2.draft" for r in off_requests),
            sum(not t.imputed for t in off.criteria.values()),
        )
        on, on_requests = run(
            P1,
            draft_record(),
            self.fake(),
            draft_input="transcript_index",
            draft_absent=True,
        )
        trace = on.criteria[absent]
        self.assertFalse(trace.imputed)
        self.assertEqual(trace.state, "assessed")
        self.assertEqual(trace.identifiability, "ABSENT")  # state is kept
        self.assertNotEqual(trace.basis, "IMPUTED")
        self.assertEqual(sum(r.role == "m2.draft" for r in on_requests), 8)

    def test_draft_absent_with_evidence_input_skips_only_empty_evidence(self) -> None:
        result, requests = run(P1, draft_record(), self.fake(), draft_absent=True)
        self.assertTrue(result.criteria["phq8_4_tired"].imputed)  # nothing to show
        self.assertEqual(result.criteria["phq8_4_tired"].identifiability, "ABSENT")
        self.assertLess(sum(r.role == "m2.draft" for r in requests), 8)

    def test_token_budget_guard_fails_loudly(self) -> None:
        for mode in ("transcript_index", "questions_only"):
            with (
                self.subTest(mode),
                self.assertRaisesRegex(PromptTooLongError, r"max_model_len"),
            ):
                run(
                    P0,
                    draft_record(),
                    self.fake(),
                    draft_input=mode,
                    max_model_len=200,
                )
        # a roomy window passes, and so does the evidence input whatever the limit
        run(P0, draft_record(), self.fake(), draft_input="transcript_index")
        run(P0, draft_record(), self.fake(), max_model_len=200)

    def test_invalid_options_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PipelineConfig(draft_input="full")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PipelineConfig(max_model_len=0)


if __name__ == "__main__":
    unittest.main()
