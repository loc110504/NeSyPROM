"""Evidence state, the seven identifiability states, imputation and evaluation."""

from __future__ import annotations

import unittest
from typing import Any

from nesyprom.modules.evidence import rescope_historical, topicless_reply
from nesyprom.modules.identifiability import (
    basis_of,
    compatible_set,
    identifiability_state,
    informative,
    level_constraint,
    upgrade_for_conflict,
)
from nesyprom.pipeline import MindPipeline, PipelineConfig
from nesyprom.records import Record, Segment
from nesyprom.spec import load_protocol
from nesyprom.trace import EvidenceItem, RecordResult

from .fakes import FakeLLM, caller_for, criterion_in, phq_record, source_profile
from .test_pipeline import standard_fake

PHQ = load_protocol("phq8")
DAIC = source_profile("daic_woz")
SLEEP = PHQ.criterion("phq8_3_sleep")
TIRED = PHQ.criterion("phq8_4_tired")


def item(
    ident: str = "E1",
    stance: str = "supports",
    relevance: str = "high",
    scope: str = "unclear",
    freq: str = "",
    quote: str = "i wake up a lot",
) -> EvidenceItem:
    return EvidenceItem(
        ident,
        SLEEP.id,
        "t001",
        quote,
        "",
        relevance,  # type: ignore[arg-type]
        stance,  # type: ignore[arg-type]
        temporal_scope=scope,  # type: ignore[arg-type]
        frequency_phrase=freq,
    )


def sleep_fake(**fields: str) -> FakeLLM:
    """Evidence for sleep only, with extra evidence-call fields on the item."""

    base = {
        "criterion": SLEEP.id,
        "segment": "t001",
        "quote": "i wake up like three times a night",
        "stance": "supports",
        "relevance": "high",
        "time_expression": "",
    }
    return FakeLLM(evidence_items=[{**base, **fields}])


def run(
    fake: FakeLLM, record: Record | None = None, **kwargs: Any
) -> tuple[RecordResult, Any]:
    caller, client = caller_for(fake)
    cfg = kwargs.pop("cfg", {})
    pipe = MindPipeline(caller, PHQ, DAIC, PipelineConfig(**cfg), **kwargs)
    return pipe.run(record or phq_record()), client


def draft_names(client: Any) -> list[str]:
    return [criterion_in(r.user) for r in client.requests if r.role == "m2.draft"]


class StateRuleTests(unittest.TestCase):
    def test_absent_when_no_verified_quote(self) -> None:
        self.assertEqual(identifiability_state([], SLEEP), "ABSENT")
        res, _ = run(standard_fake())
        tired = res.criteria["phq8_4_tired"]  # its only quote was fabricated
        self.assertEqual(tired.identifiability, "ABSENT")
        self.assertEqual((tired.basis, tired.imputed), ("IMPUTED", True))
        self.assertEqual(tired.compatible, list(TIRED.codes))

    def test_historical_only_evidence_is_out_of_window_not_level_zero(self) -> None:
        state = identifiability_state([item(scope="historical")], SLEEP)
        self.assertEqual(state, "OUT_OF_WINDOW")
        fake = sleep_fake(temporal_scope="historical")
        res, client = run(fake, insufficient_policy={SLEEP.id: "2"})
        sleep = res.criteria[SLEEP.id]
        self.assertEqual(sleep.identifiability, "OUT_OF_WINDOW")
        self.assertEqual(sleep.final_code, "2")  # the imputation, never 'absent'
        self.assertEqual(sleep.evidence[0].temporal_scope, "historical")
        self.assertNotIn(SLEEP.name, draft_names(client))

    def test_explicit_denial_is_negated_not_absent(self) -> None:
        denial = item(stance="against", quote="i sleep fine")
        self.assertEqual(identifiability_state([denial], SLEEP), "NEGATED")
        self.assertEqual(compatible_set([denial], SLEEP), ("0",))
        res, _ = run(standard_fake())
        anhedonia = res.criteria["phq8_1_anhedonia"]  # "i love hiking" (against)
        self.assertEqual(anhedonia.identifiability, "NEGATED")
        self.assertEqual(anhedonia.basis, "IDENTIFIED")

    def test_support_and_denial_is_conflicting(self) -> None:
        items = [item("E1"), item("E2", stance="against", quote="i sleep fine")]
        self.assertEqual(identifiability_state(items, SLEEP), "CONFLICTING")
        self.assertEqual(basis_of("CONFLICTING"), "INFERRED")
        # support {1,2,3} and unqualified denial {0} are disjoint -> union
        self.assertEqual(compatible_set(items, SLEEP), SLEEP.codes)

    def test_support_and_hedged_denial_is_supported_not_conflicting(self) -> None:
        items = [item("E1"), item("E2", stance="against", quote="not really much")]
        # support {1,2,3} and qualified denial {0,1} meet at level 1
        self.assertEqual(identifiability_state(items, SLEEP), "SUPPORTED_RANGE")
        self.assertEqual(compatible_set(items, SLEEP), ("1",))

    def test_relevant_but_uninformative_is_insufficient(self) -> None:
        for weak in (item(relevance="low"), item(stance="unclear")):
            self.assertEqual(
                identifiability_state([weak], SLEEP), "RELEVANT_INSUFFICIENT"
            )
        mixed = [item("E1", scope="historical"), item("E2", relevance="low")]
        self.assertEqual(identifiability_state(mixed, SLEEP), "RELEVANT_INSUFFICIENT")
        self.assertFalse(informative(item(relevance="low")))
        self.assertFalse(informative(item(scope="historical")))
        self.assertTrue(informative(item(relevance="medium", scope="in_window")))

    def test_frequency_phrase_makes_supported_specific(self) -> None:
        self.assertEqual(
            identifiability_state([item(freq="most nights")], SLEEP),
            "SUPPORTED_SPECIFIC",
        )
        self.assertEqual(identifiability_state([item()], SLEEP), "SUPPORTED_RANGE")
        res, _ = run(sleep_fake(frequency_phrase="three times a night"))
        sleep = res.criteria[SLEEP.id]
        self.assertEqual(sleep.identifiability, "SUPPORTED_SPECIFIC")
        self.assertEqual(sleep.compatible, ["1", "2", "3"])

    def test_frequency_phrase_not_in_quote_is_dropped(self) -> None:
        res, _ = run(sleep_fake(frequency_phrase="every single day"))
        sleep = res.criteria[SLEEP.id]
        self.assertEqual(sleep.evidence[0].frequency_phrase, "")
        self.assertEqual(sleep.identifiability, "SUPPORTED_RANGE")
        # case and punctuation follow the verifier's normalisation
        res, _ = run(sleep_fake(frequency_phrase="Three Times A Night."))
        self.assertTrue(res.criteria[SLEEP.id].evidence[0].frequency_phrase)

    def test_historical_quote_that_also_speaks_about_now_is_in_window(self) -> None:
        mixed = "last year was bad. now just a couple of bad days in the past two weeks"
        self.assertEqual(rescope_historical("historical", mixed), "in_window")
        ended = "back in the spring i had insomnia but that's over now"
        self.assertEqual(rescope_historical("historical", ended), "historical")
        self.assertEqual(
            rescope_historical("historical", "i used to run"), "historical"
        )
        self.assertEqual(rescope_historical("unclear", mixed), "unclear")

    def test_recent_anchor_in_historical_quote_is_in_window(self) -> None:
        for quote in (
            "after my review at work last tuesday i felt like a failure that day",
            "i felt down that day and the next one, and once more over the weekend",
            "i couldn't sleep yesterday",
            "i felt awful the other day",
            "i was exhausted last night",
            "i felt low two days ago",
            "i felt low a couple of days ago",
            "i cried on friday and felt empty",
            "i felt flat last weekend",
        ):
            self.assertEqual(
                rescope_historical("historical", quote), "in_window", quote
            )

    def test_recent_anchor_beyond_window_stays_historical(self) -> None:
        self.assertEqual(
            rescope_historical("historical", "i felt low 20 days ago"), "historical"
        )
        self.assertEqual(
            rescope_historical("historical", "i felt low last tuesday", 3), "historical"
        )

    def test_old_anchor_stays_historical(self) -> None:
        for quote in (
            "last year i felt like a failure",
            "back in march i could not sleep",
            "i felt down on and off in 2019",
        ):
            self.assertEqual(
                rescope_historical("historical", quote), "historical", quote
            )

    def test_recent_anchor_with_ended_marker_stays_historical(self) -> None:
        for quote in (
            "i felt down last tuesday but that's over now",
            "i felt awful yesterday, not anymore",
            "last year was rough, that's long over",
            "last year i was slowed down, that's long over, the last two weeks i've been normal",
        ):
            self.assertEqual(
                rescope_historical("historical", quote), "historical", quote
            )

    def test_recent_anchor_does_not_touch_other_scopes(self) -> None:
        self.assertEqual(
            rescope_historical("unclear", "i felt low last tuesday"), "unclear"
        )

    def test_topicless_reply_is_recognised(self) -> None:
        for reply in (
            "yeah, a lot",
            "not really",
            "low. really low",
            "no i think that's it",
            "fine",
        ):
            self.assertTrue(topicless_reply(reply), reply)
        for reply in ("i can't sleep", "my appetite's normal", "low energy every day"):
            self.assertFalse(topicless_reply(reply), reply)

    def test_verifier_outcome_is_kept_as_quote_status(self) -> None:
        res, _ = run(sleep_fake())
        self.assertEqual(res.criteria[SLEEP.id].evidence[0].quote_status, "exact")
        res, _ = run(sleep_fake(segment="t002"))  # quote lives in t001
        self.assertEqual(res.criteria[SLEEP.id].evidence[0].quote_status, "relocated")

    def test_profiler_cited_conflict_upgrades_supported(self) -> None:
        items = [item("E1"), item("E2", quote="some weeks it is worse")]
        self.assertEqual(identifiability_state(items, SLEEP), "SUPPORTED_RANGE")
        self.assertEqual(
            upgrade_for_conflict("SUPPORTED_RANGE", items, ["E1", "E2"]), "CONFLICTING"
        )
        # one cited atom (or a non-informative one) is not enough
        self.assertEqual(
            upgrade_for_conflict("SUPPORTED_RANGE", items, ["E1"]), "SUPPORTED_RANGE"
        )
        self.assertEqual(upgrade_for_conflict("ABSENT", items, ["E1", "E2"]), "ABSENT")

        record = Record(
            "r1",
            "daic_woz",
            "phq8",
            (
                Segment("t001", "i wake up like three times a night", "Participant"),
                Segment(
                    "t002",
                    "some weeks i sleep okay but lately it is bad",
                    "Participant",
                ),
            ),
        )
        fake = FakeLLM(
            evidence_items=[
                {
                    "criterion": SLEEP.id,
                    "segment": "t001",
                    "quote": "i wake up like three times a night",
                    "stance": "supports",
                    "relevance": "high",
                },
                {
                    "criterion": SLEEP.id,
                    "segment": "t002",
                    "quote": "lately it is bad",
                    "stance": "supports",
                    "relevance": "high",
                },
            ]
        )
        caller, _ = caller_for(fake)
        original = fake.__call__

        def responder(req: Any) -> Any:
            out = original(req)
            if req.role == "m2.draft":
                out["flags"] = [{"type": "conflict", "evidence": "E1 E2"}]
            return out

        caller.client.responder = responder  # type: ignore[attr-defined]
        res = MindPipeline(caller, PHQ, DAIC, PipelineConfig()).run(record)
        sleep = res.criteria[SLEEP.id]
        self.assertEqual(
            (sleep.identifiability, sleep.basis), ("CONFLICTING", "INFERRED")
        )
        calm, _ = run(fake, record)
        self.assertEqual(calm.criteria[SLEEP.id].identifiability, "SUPPORTED_RANGE")


class LevelConstraintTests(unittest.TestCase):
    def test_denial_is_qualified_by_a_hedge(self) -> None:
        plain = item(stance="against", quote="no i sleep fine")
        hedged = item(stance="against", quote="not really, i sleep okay")
        self.assertEqual(level_constraint(plain, SLEEP), {"0"})
        self.assertEqual(level_constraint(hedged, SLEEP), {"0", "1"})
        self.assertEqual(level_constraint(item(), SLEEP), {"1", "2", "3"})
        self.assertEqual(
            level_constraint(item(stance="unclear"), SLEEP), set(SLEEP.codes)
        )

    def test_compatible_set_intersects_then_falls_back_to_union(self) -> None:
        support = item("E1")
        hedged = item("E2", stance="against", quote="not much")
        self.assertEqual(compatible_set([support, hedged], SLEEP), ("1",))
        self.assertEqual(compatible_set([], SLEEP), SLEEP.codes)
        self.assertEqual(compatible_set([item(scope="historical")], SLEEP), SLEEP.codes)


if __name__ == "__main__":
    unittest.main()
