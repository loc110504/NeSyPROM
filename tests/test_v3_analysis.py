"""Offline tests for trace observations and channel joins (nesyprom.analysis)."""

import unittest
from typing import Any

from nesyprom.analysis.channels import join_channels, trace_channel
from nesyprom.analysis.obs import ItemObs, ParticipantObs, _presence, observe
from nesyprom.fusion.joint import ChannelRead
from nesyprom.modules.identifiability import factorize
from nesyprom.records import Gold
from nesyprom.spec import load_protocol
from nesyprom.trace import (
    CriterionTrace,
    Draft,
    EvidenceItem,
    RecordResult,
)

CRITERIA = tuple(f"c{i}" for i in range(8))


def item(
    pid: str,
    crit: str,
    gold: int | None,
    pred: int,
    *,
    state: str = "SUPPORTED_SPECIFIC",
    presence: str = "supported",
    imputed: bool = False,
    compatible: tuple[int, ...] = (0, 1, 2, 3),
    flags: dict[str, bool] | None = None,
    paths: dict[str, int] | None = None,
    read: int | None = -1,
) -> ItemObs:
    return ItemObs(
        pid=pid,
        criterion=crit,
        gold=gold,
        pred=pred,
        read=None if imputed else (pred if read == -1 else read),
        probs=None,
        state=state,
        presence=presence,
        compatible=compatible,
        imputed=imputed,
        n_evidence=0 if imputed else 1,
        flags=flags or {},
        paths=paths or {},
        has_temporal=True,
    )


def person(pid: str, gold_total: int | None, rows: list[ItemObs]) -> ParticipantObs:
    return ParticipantObs(pid, tuple(rows), gold_total)


class ChannelTests(unittest.TestCase):
    def parts(self, pid: str, shift: int = 0) -> ParticipantObs:
        return person(
            pid,
            None,
            [
                item(pid, "c0", 2, 1 + shift, compatible=(1,)),
                item(pid, "c1", 1, 0, imputed=True, state="ABSENT"),
                item(pid, "c2", 0, 0, state="NEGATED", presence="denied"),
            ],
        )

    def test_trace_channel_maps_read_stratum_and_compatible_set(self) -> None:
        got = trace_channel([self.parts("p1")])
        self.assertEqual(got["p1"]["c0"], ChannelRead(1, "specific", (1,)))
        self.assertEqual(got["p1"]["c1"].read, None)
        self.assertEqual(got["p1"]["c1"].stratum, "absent")
        self.assertEqual(got["p1"]["c2"].stratum, "range")

    def test_join_is_by_participant_and_criterion_id_not_by_position(self) -> None:
        a = trace_channel([self.parts("p1"), self.parts("p2", 1)])
        # the second channel lists criteria and participants in another order
        b = {
            "p2": {c: r for c, r in reversed(list(a["p2"].items()))},
            "p1": {c: r for c, r in reversed(list(a["p1"].items()))},
        }
        golds = {"p1": Gold((2, 1, 0), 3), "p2": Gold((0, 0, 0), 0)}
        joined, dropped = join_channels(("c0", "c1", "c2"), golds, {"ev": a, "tx": b})
        self.assertEqual([j.participant for j in joined], ["p1", "p2"])
        self.assertEqual(dropped, [])
        for j in joined:
            self.assertEqual(j.channels["ev"], j.channels["tx"])
        self.assertEqual(joined[0].gold, (2, 1, 0))
        self.assertEqual(joined[0].gold_total, 3)
        self.assertEqual(joined[1].channels["ev"][0].read, 2)

    def test_participants_missing_from_a_channel_are_dropped_and_listed(self) -> None:
        a = trace_channel([self.parts("p1"), self.parts("p2"), self.parts("p3")])
        b = {k: v for k, v in a.items() if k != "p2"}
        joined, dropped = join_channels(("c0", "c1", "c2"), {}, {"ev": a, "tx": b})
        self.assertEqual([j.participant for j in joined], ["p1", "p3"])
        self.assertEqual(dropped, ["p2"])
        self.assertIsNone(joined[0].gold)

    def test_unknown_criterion_id_is_an_error(self) -> None:
        a = trace_channel([self.parts("p1")])
        with self.assertRaises(ValueError):
            join_channels(("c0", "c1"), {}, {"ev": a})

    def test_a_criterion_a_channel_never_read_is_an_absent_read(self) -> None:
        a = {"p1": {"c0": ChannelRead(2, "range")}}
        joined, _ = join_channels(("c0", "c1"), {}, {"ev": a})
        self.assertIsNone(joined[0].channels["ev"][1].read)

    def test_adding_a_channel_is_one_call(self) -> None:
        a = trace_channel([self.parts("p1")])
        criteria = tuple(f"c{i}" for i in range(8))
        joined, _ = join_channels(criteria, {}, {"ev": a, "second": a})
        self.assertEqual(sorted(joined[0].channels), ["ev", "second"])


def trace(
    cid: str,
    *,
    final: str,
    state: str = "assessed",
    ident: str = "SUPPORTED_SPECIFIC",
    compatible: list[str] | None = None,
    top: str = "1",
    imputed: bool = False,
    outcomes: dict[str, str] | None = None,
    evidence: list[EvidenceItem] | None = None,
) -> CriterionTrace:
    draft = Draft(
        probs={} if imputed else {"0": 0.1, "1": 0.7, "2": 0.1, "3": 0.1},
        top=top,
        prob_method="logprob",
        flags={"implicit": True},
        flag_evidence={},
        rationale="",
        status="no_evidence" if imputed else "ok",
    )
    return CriterionTrace(
        criterion_id=cid,
        evidence=evidence or [],
        draft=draft,
        plausible=("0", "1", "2", "3"),
        plausible_method="none",
        spread=0.0,
        path="direct",
        p_m=0.0,
        p_t=0.0,
        recheck_done=False,
        meaning=None,
        temporal=None,
        adjudication=None,
        final_code=final,
        final_score=int(final),
        state=state,  # type: ignore[arg-type]
        path_outcomes=outcomes or {},
        identifiability=ident,
        compatible=compatible or ["0", "1", "2", "3"],
        imputed=imputed,
    )


class ObservationTests(unittest.TestCase):
    def result(self) -> RecordResult:
        criteria = {
            "c0": trace(
                "c0",
                final="3",
                top="1",
                outcomes={"direct": "1", "meaning": "2", "temporal": "1", "both": "3"},
                evidence=[
                    EvidenceItem("E1", "c0", "s1", "synthetic", "synthetic", "high")
                ],
            ),
            "c1": trace(
                "c1",
                final="2",
                state="insufficient_evidence",
                ident="ABSENT",
                imputed=True,
            ),
        }
        return RecordResult("p", "phq8", "daic", criteria, {}, {}, {})

    def test_observe_final_versus_direct_path(self) -> None:
        gold = Gold((2, 2), 4)
        final = observe(self.result(), ("c0", "c1"), gold, path="final")
        direct = observe(self.result(), ("c0", "c1"), gold, path="direct")
        self.assertEqual([i.pred for i in final.items], [3, 2])
        self.assertEqual([i.pred for i in direct.items], [1, 2])
        self.assertEqual(final.gold_total, 4)
        self.assertEqual(direct.items[0].paths["both"], 3)
        self.assertEqual(direct.items[0].read, 1)
        self.assertIsNone(direct.items[1].read)
        self.assertTrue(direct.items[1].imputed)

    def test_observation_carries_strata_reads_and_gold(self) -> None:
        gold = Gold((2, 2), 4)
        obs = observe(self.result(), ("c0", "c1"), gold, path="direct")
        self.assertEqual([i.stratum for i in obs.items], ["range", "absent"])
        self.assertEqual(obs.items[0].read, 1)
        self.assertIsNone(obs.items[1].read)
        self.assertAlmostEqual(sum(obs.items[0].probs or ()), 1.0)
        self.assertEqual([i.gold for i in obs.items], [2, 2])
        self.assertEqual(obs.gold_total, 4)

    def test_stratum_uses_the_shared_definition(self) -> None:
        cases = [
            ("ABSENT", "none", (0, 1, 2, 3), None, "absent"),
            ("CONFLICTING", "mixed", (0, 1), 0, "unresolved"),
            ("RELEVANT_INSUFFICIENT", "none", (0, 1, 2, 3), 0, "unresolved"),
            ("SUPPORTED_SPECIFIC", "supported", (2,), 2, "specific"),
            ("SUPPORTED_SPECIFIC", "supported", (1, 2, 3), 2, "range"),
            ("NEGATED", "denied", (0,), 0, "specific"),
            ("NEGATED", "denied", (0, 1), 0, "range"),
            ("SUPPORTED_RANGE", "supported", (2, 3), 2, "range"),
            ("SUPPORTED_RANGE", "supported", (3,), 3, "specific"),
            ("SUPPORTED_RANGE", "mixed", (1, 2, 3), 1, "unresolved"),
        ]
        for state, presence, compatible, read, want in cases:
            got = item(
                "p",
                "c0",
                1,
                1,
                state=state,
                presence=presence,
                compatible=compatible,
                read=read,
                imputed=read is None,
            ).stratum
            self.assertEqual(got, want, (state, presence, compatible))

    def test_presence_matches_factorize(self) -> None:
        criterion = load_protocol("phq8").scored_criteria[0]

        def ev(
            stance: str, relevance: str = "high", scope: str = "in_window"
        ) -> EvidenceItem:
            return EvidenceItem(
                "E",
                criterion.id,
                "s",
                "synthetic",
                "synthetic",
                relevance,  # type: ignore[arg-type]
                stance=stance,
                temporal_scope=scope,  # type: ignore[arg-type]
            )

        for items in (
            [],
            [ev("supports")],
            [ev("against")],
            [ev("supports"), ev("against")],
            [ev("against", relevance="low")],
            [ev("supports", scope="historical")],
            [ev("unclear")],
        ):
            self.assertEqual(_presence(items), factorize(items, criterion).presence)

    def test_observe_keeps_no_text(self) -> None:
        obs = observe(self.result(), ("c0", "c1"), None, path="final")
        self.assertIsNone(obs.gold_total)
        self.assertIsNone(obs.items[0].gold)
        fields: dict[str, Any] = obs.items[0].__dict__
        self.assertNotIn("quote", fields)


SENTINEL = "SENTINEL_PARTICIPANT_TEXT"


if __name__ == "__main__":
    unittest.main()
