"""Offline tests for the channel join and the final JPI artifact (analysis.g2).

Synthetic data only: every participant, trace and label here is generated.
"""

import json
import random
import unittest
from collections.abc import Sequence
from typing import Any

from nesyprom.analysis.channels import join_channels
from nesyprom.analysis.g2 import (
    CandidateSet,
    FinalEstimator,
    build_people,
    final_artifact,
    stage_absence,
)
from nesyprom.analysis.obs import ParticipantObs
from nesyprom.fusion.joint import ChannelRead, JointConfig, JointParticipant, fit_joint
from nesyprom.records import Gold

from .test_v3_analysis import item, person

SENTINEL = "SENTINEL_PARTICIPANT_TEXT"
CRITERIA = tuple(f"c{i}" for i in range(8))
SETS = {
    "L": CandidateSet("local_question", ("L",)),
    "T": CandidateSet("local_question", ("T",)),
    "L+T": CandidateSet("local_question", ("L", "T")),
    "L+T+H": CandidateSet("local_question", ("L", "T", "H")),
}


def obs_rows(
    pid: str,
    absent: Sequence[int],
    reads: Sequence[int],
    states: dict[int, str] | None = None,
) -> ParticipantObs:
    """Eight criteria; ``absent`` items are imputed (pred 0, no read)."""

    rows = []
    for i, c in enumerate(CRITERIA):
        if i in absent:
            rows.append(
                item(
                    pid,
                    c,
                    i % 4,
                    0,
                    state=(states or {}).get(i, "ABSENT"),
                    presence="none",
                    imputed=True,
                )
            )
        else:
            rows.append(item(pid, c, i % 4, reads[i], read=reads[i]))
    return person(pid, sum(i % 4 for i in range(8)), rows)


GOLDS = {
    f"p{k}": Gold(tuple(i % 4 for i in range(8)), sum(i % 4 for i in range(8)))
    for k in range(4)
}


def synthetic_obs() -> dict[str, list[ParticipantObs]]:
    pids = [f"p{k}" for k in range(4)]
    return {
        "L": [obs_rows(p, [0, 3], [1] * 8, {3: "OUT_OF_WINDOW"}) for p in pids],
        "T": [obs_rows(p, [], [1] * 8) for p in pids],
        "H": [obs_rows(p, [], [0] * 8) for p in pids],
    }


class JoinTests(unittest.TestCase):
    def build(self, name: str, obs: dict[str, list[ParticipantObs]] | None = None):
        return build_people(CRITERIA, GOLDS, SETS[name], obs or synthetic_obs())

    def test_an_imputed_item_is_a_missing_read_not_a_zero(self) -> None:
        people, dropped = self.build("L")
        reads = people[0].channels["L"]
        self.assertIsNone(reads[0].read)
        self.assertIsNone(reads[3].read)
        self.assertEqual(reads[1].read, 1)
        self.assertEqual(dropped, [])

    def test_absence_comes_from_the_context_evidence_stage_even_without_its_draft(
        self,
    ) -> None:
        people, _ = self.build("T")
        p = people[0]
        self.assertEqual(set(p.channels), {"T"})
        self.assertTrue(all(r.read == 1 for r in p.channels["T"]))
        self.assertEqual(
            p.absent, (True, False, False, True, False, False, False, False)
        )

    def test_absence_is_taken_from_the_evidence_channel_alone(self) -> None:
        people, _ = self.build("L+T")
        self.assertEqual(
            people[0].absent, (True, False, False, True, False, False, False, False)
        )
        self.assertEqual(set(people[0].channels), {"L", "T"})

    def test_golds_are_attached_and_channels_are_joined_by_id(self) -> None:
        obs = synthetic_obs()
        obs["H"] = obs["H"][:3]
        people, dropped = self.build("L+T+H", obs)
        self.assertEqual([p.participant for p in people], ["p0", "p1", "p2"])
        self.assertEqual(dropped, ["p3"])
        self.assertEqual(people[0].gold, tuple(i % 4 for i in range(8)))
        self.assertEqual(people[0].gold_total, 12)

    def test_a_missing_source_is_named(self) -> None:
        obs = synthetic_obs()
        del obs["L"]
        with self.assertRaises(ValueError) as caught:
            self.build("T", obs)
        self.assertIn("L", str(caught.exception))

    def test_stage_absence_counts_absent_and_out_of_window_only(self) -> None:
        flags = stage_absence(synthetic_obs()["L"])
        self.assertEqual(
            flags["p0"], (True, False, False, True, False, False, False, False)
        )
        rows = [
            item("p", "c0", 1, 1, state="RELEVANT_INSUFFICIENT", read=1),
            item("p", "c1", 1, 0, state="ABSENT", presence="none", imputed=True),
        ]
        self.assertEqual(stage_absence([person("p", 2, rows)])["p"], (False, True))

    def test_join_channels_can_carry_absence_flags(self) -> None:
        from nesyprom.analysis.channels import trace_channel

        obs = synthetic_obs()
        people, dropped = join_channels(
            CRITERIA,
            GOLDS,
            {"T": trace_channel(obs["T"])},
            absence=stage_absence(obs["L"][:2]),
        )
        self.assertEqual([p.participant for p in people], ["p0", "p1"])
        self.assertEqual(dropped, ["p2", "p3"])
        self.assertEqual(people[0].absent[0], True)  # type: ignore[index]


def scripted_estimator() -> tuple[FinalEstimator, dict[str, Any]]:
    rng = random.Random(5)
    people = []
    for k in range(40):
        theta = rng.gauss(0, 1)
        gold = tuple(
            min(3, max(0, round(theta + rng.gauss(0, 0.8) + 1))) for _ in range(8)
        )
        reads = tuple(
            ChannelRead(min(3, max(0, round(theta + rng.gauss(0, 1.0) + 1))), "range")
            for _ in range(8)
        )
        absent = tuple(rng.random() < 0.3 for _ in range(8))
        people.append(JointParticipant(f"p{k}", {"L": reads}, gold, sum(gold), absent))
    cset = CandidateSet("local_question", ("L",))
    model = fit_joint(
        people, JointConfig(n_grid=15, absence_source="stage"), max_iter=4
    )
    raw = final_artifact(
        "joint",
        cset,
        CRITERIA,
        model.to_dict(),
        {"verdict": "adopt_joint"},
        {"split": "train", "n_participants": 40},
    )
    return FinalEstimator.from_dict(json.loads(json.dumps(raw))), {
        "people": people,
        "raw": raw,
        "cset": cset,
    }


class FinalEstimatorTests(unittest.TestCase):
    def test_joint_artifact_round_trips_and_names_its_inputs(self) -> None:
        est, ctx = scripted_estimator()
        self.assertEqual(est.estimator, "joint")
        self.assertEqual(est.channels, ("L",))
        self.assertEqual(est.needs, ("L",))
        self.assertEqual(est.items, "joint")
        self.assertEqual(ctx["raw"]["schema"], "amber_v3_final/v1")
        self.assertIn("evidence stage", ctx["raw"]["set"]["absence_source"])
        person = ctx["people"][0]
        out = est.predict(person)
        self.assertAlmostEqual(sum(out.total_probs), 1.0)

    def test_only_the_joint_estimator_is_supported(self) -> None:
        _, ctx = scripted_estimator()
        with self.assertRaises(ValueError):
            final_artifact("band_control", ctx["cset"], CRITERIA, {}, {}, {})
        with self.assertRaises(ValueError):
            FinalEstimator.from_dict({**ctx["raw"], "estimator": "band_control"})

    def test_unknown_artifacts_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FinalEstimator.from_dict({"schema": "other"})
