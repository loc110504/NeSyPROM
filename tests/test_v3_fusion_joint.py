"""Offline tests for the joint latent-severity model J (synthetic data only)."""

import json
import math
import random
import unittest
from collections.abc import Sequence
from dataclasses import replace

from nesyprom.fusion.grm import GRMItem
from nesyprom.fusion.joint import (
    ChannelRead,
    JointConfig,
    JointModel,
    JointParticipant,
    fit_joint,
    read_key,
)
from nesyprom.fusion.model import ABSENT

GOLD_ITEMS = (
    GRMItem(1.2, (-0.8, 0.4, 1.5)),
    GRMItem(1.5, (-0.4, 0.6, 1.4)),
    GRMItem(1.0, (-1.0, 0.2, 1.2)),
    GRMItem(1.3, (-0.6, 0.5, 1.6)),
)
READ_ITEMS = (
    GRMItem(2.0, (-0.5, 0.5, 1.5)),
    GRMItem(1.6, (-0.3, 0.6, 1.4)),
    GRMItem(2.4, (-0.7, 0.3, 1.2)),
    GRMItem(1.8, (-0.2, 0.7, 1.7)),
)


def draw(item: GRMItem, theta: float, rng: random.Random) -> int:
    u, acc = rng.random(), 0.0
    for k, p in enumerate(item.probs(theta)):
        acc += p
        if u < acc:
            return k
    return 3


def simulate(
    n: int,
    seed: int,
    *,
    gold_items: Sequence[GRMItem] = GOLD_ITEMS,
    read_items: Sequence[GRMItem] = READ_ITEMS,
    p_absent: float | tuple[float, float] = 0.0,
    channel: str = "ev",
    stratum: str = "range",
    prefix: str = "p",
) -> list[JointParticipant]:
    """Reads are drawn from θ alone (not from the gold level of their own item).
    ``p_absent``: a constant, or (intercept, slope) of a logistic in θ."""

    rng = random.Random(seed)
    out = []
    for k in range(n):
        theta = rng.gauss(0.0, 1.0)
        gold = tuple(draw(it, theta, rng) for it in gold_items)
        reads = []
        for it in read_items:
            if isinstance(p_absent, tuple):
                p = 1.0 / (1.0 + math.exp(-(p_absent[0] + p_absent[1] * theta)))
            else:
                p = p_absent
            if rng.random() < p:
                reads.append(ChannelRead(None, ABSENT))
            else:
                reads.append(ChannelRead(draw(it, theta, rng), stratum))
        out.append(
            JointParticipant(f"{prefix}{k}", {channel: tuple(reads)}, gold, sum(gold))
        )
    return out


def without_gold(people: Sequence[JointParticipant]) -> list[JointParticipant]:
    return [JointParticipant(p.participant, p.channels) for p in people]


def gold_loglik(model: JointModel, people: Sequence[JointParticipant]) -> float:
    """Mean held-out log-probability of the gold items under the predictive."""

    total, n = 0.0, 0
    for p in people:
        fused = model.predict(JointParticipant(p.participant, p.channels))
        assert p.gold is not None
        for probs, y in zip(fused.item_probs, p.gold, strict=True):
            total += math.log(max(probs[y], 1e-9))
            n += 1
    return total / n


class JointFitTests(unittest.TestCase):
    def test_recovers_read_parameters_that_depend_on_theta_directly(self) -> None:
        train = simulate(900, seed=1)
        model = fit_joint(
            train, JointConfig(absence=False, n_grid=31), max_iter=60, tol=1e-3
        )
        for i, true in enumerate(READ_ITEMS):
            got = model.reads[read_key("criterion", "ev", i, "range")]
            self.assertAlmostEqual(got.a, true.a, delta=0.45)
            for tb, gb in zip(true.b, got.b, strict=True):
                self.assertAlmostEqual(gb, tb, delta=0.35)
        for true, got in zip(GOLD_ITEMS, model.grm.items, strict=True):
            self.assertAlmostEqual(got.a, true.a, delta=0.45)

    def test_random_absence_is_ignored(self) -> None:
        train = simulate(900, seed=4, p_absent=0.3)
        held = simulate(300, seed=5, p_absent=0.3, prefix="h")
        on = fit_joint(train, JointConfig(n_grid=31), max_iter=40, tol=1e-3)
        off = fit_joint(
            train, JointConfig(absence=False, n_grid=31), max_iter=40, tol=1e-3
        )
        self.assertEqual(len(on.absences), len(READ_ITEMS))
        for ab in on.absences.values():
            self.assertLess(abs(ab.slope), 0.35)
        self.assertAlmostEqual(
            gold_loglik(on, held), gold_loglik(off, held), delta=0.01
        )

    def test_informative_absence_is_used(self) -> None:
        weak = tuple(GRMItem(0.35, (-0.5, 0.5, 1.5)) for _ in READ_ITEMS)
        informative = (-0.2, -2.0)  # high severity -> the item is reported
        train = simulate(900, seed=6, read_items=weak, p_absent=informative)
        held = simulate(300, seed=7, read_items=weak, p_absent=informative, prefix="h")
        on = fit_joint(train, JointConfig(n_grid=31), max_iter=40, tol=1e-3)
        off = fit_joint(
            train, JointConfig(absence=False, n_grid=31), max_iter=40, tol=1e-3
        )
        for ab in on.absences.values():
            self.assertLess(ab.slope, -0.8)
        self.assertGreater(gold_loglik(on, held), gold_loglik(off, held) + 0.01)

    def test_posteriors_and_totals_sum_to_one(self) -> None:
        train = simulate(200, seed=8, p_absent=0.25)
        model = fit_joint(train, JointConfig(n_grid=21), max_iter=15, tol=1e-3)
        for p in simulate(5, seed=9, p_absent=0.25, prefix="h"):
            fused = model.predict(p)
            self.assertAlmostEqual(sum(model.theta_posterior(p)), 1.0)
            self.assertAlmostEqual(sum(fused.total_probs), 1.0)
            self.assertEqual(len(fused.total_probs), 3 * len(GOLD_ITEMS) + 1)
            for probs in fused.item_probs:
                self.assertAlmostEqual(sum(probs), 1.0)
            self.assertAlmostEqual(
                fused.p_screen, sum(fused.total_probs[model.config.cutoff :])
            )

    def test_all_high_reads_raise_theta_and_absent_items_follow(self) -> None:
        train = simulate(400, seed=10, p_absent=0.2)
        model = fit_joint(
            train, JointConfig(absence=False, n_grid=31), max_iter=30, tol=1e-3
        )

        def person(levels: list[int | None]) -> JointParticipant:
            reads = tuple(
                ChannelRead(None, ABSENT) if v is None else ChannelRead(v, "range")
                for v in levels
            )
            return JointParticipant("x", {"ev": reads})

        high = model.predict(person([3, 3, 3, None]))
        low = model.predict(person([0, 0, 0, None]))
        self.assertGreater(high.item_probs[3][3], low.item_probs[3][3])
        self.assertGreaterEqual(high.items[3], low.items[3])
        self.assertGreater(high.total, low.total)
        self.assertEqual(high.estimated, (False, False, False, True))

    def test_missing_gold_cells_and_unlabelled_people_are_allowed(self) -> None:
        people = simulate(200, seed=11)
        holes = [
            JointParticipant(
                p.participant,
                p.channels,
                tuple(
                    None if k == 1 and i % 4 == 0 else g for k, g in enumerate(p.gold)
                )
                if p.gold
                else None,
                p.gold_total,
            )
            for i, p in enumerate(people)
        ] + without_gold(simulate(20, seed=12, prefix="u"))
        model = fit_joint(holes, JointConfig(n_grid=21), max_iter=10, tol=1e-3)
        self.assertEqual(len(model.grm.items), len(GOLD_ITEMS))

    def test_inconsistent_input_is_rejected(self) -> None:
        mixed = simulate(5, seed=30) + simulate(5, seed=31, channel="tx", prefix="q")
        with self.assertRaises(ValueError):
            fit_joint(mixed, JointConfig(n_grid=15), max_iter=2)
        with self.assertRaises(ValueError):
            fit_joint(without_gold(simulate(10, seed=32)), JointConfig(n_grid=15))
        with self.assertRaises(ValueError):
            fit_joint([], JointConfig(n_grid=15))

    def test_convergence_is_recorded_and_survives_the_artifact(self) -> None:
        train = simulate(120, seed=33)
        cfg = JointConfig(absence=False, n_grid=15)
        cut = fit_joint(train, cfg, max_iter=2, tol=1e-12)
        self.assertEqual((cut.n_iter, cut.converged), (2, False))
        done = fit_joint(train, cfg, max_iter=300, tol=1e-2)
        self.assertTrue(done.converged)
        self.assertLess(done.n_iter, 300)
        again = JointModel.from_dict(json.loads(json.dumps(done.to_dict())))
        self.assertEqual((again.n_iter, again.converged), (done.n_iter, True))

    def test_fit_is_deterministic(self) -> None:
        train = simulate(150, seed=13, p_absent=0.2)
        cfg = JointConfig(n_grid=21)
        a = fit_joint(train, cfg, max_iter=8, tol=1e-3).to_dict()
        b = fit_joint(train, cfg, max_iter=8, tol=1e-3).to_dict()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))


class JointVariantTests(unittest.TestCase):
    def test_stratum_sharing_gives_one_read_indicator_per_stratum(self) -> None:
        people = []
        for p in simulate(150, seed=14):
            reads = tuple(
                ChannelRead(c.read, ("specific", "range", "unresolved")[i % 3])
                for i, c in enumerate(p.channels["ev"])
            )
            people.append(JointParticipant(p.participant, {"ev": reads}, p.gold))
        shared = fit_joint(
            people, JointConfig(share="stratum", n_grid=21), max_iter=6, tol=1e-3
        )
        own = fit_joint(people, JointConfig(n_grid=21), max_iter=6, tol=1e-3)
        self.assertEqual(
            sorted(shared.reads),
            sorted(
                read_key("stratum", "ev", 0, s)
                for s in ("specific", "range", "unresolved")
            ),
        )
        self.assertEqual(len(own.reads), len(READ_ITEMS))

    def test_constrain_keeps_items_inside_the_compatible_set(self) -> None:
        train = simulate(150, seed=15)
        free = fit_joint(train, JointConfig(n_grid=21), max_iter=6, tol=1e-3)
        pinned = JointModel(
            free.grm,
            free.reads,
            free.absences,
            JointConfig(n_grid=21, constrain=True),
            free.channels,
        )
        base = simulate(1, seed=16, prefix="h")[0]
        reads = tuple(
            ChannelRead(c.read, c.stratum, (0,) if i == 0 else None)
            for i, c in enumerate(base.channels["ev"])
        )
        person = JointParticipant("h", {"ev": reads})
        self.assertAlmostEqual(pinned.predict(person).item_probs[0][0], 1.0)
        self.assertLess(free.predict(person).item_probs[0][0], 1.0)
        self.assertAlmostEqual(sum(pinned.predict(person).total_probs), 1.0)

    def test_absence_indicator_needs_both_outcomes_in_train(self) -> None:
        model = fit_joint(
            simulate(100, seed=17), JointConfig(n_grid=21), max_iter=4, tol=1e-3
        )
        self.assertEqual(model.absences, {})

    def test_two_channels_are_both_used(self) -> None:
        a = simulate(500, seed=18, channel="ev")
        b = simulate(500, seed=19, channel="tx")
        merged = [
            JointParticipant(
                x.participant, {"ev": x.channels["ev"], "tx": y.channels["tx"]}, x.gold
            )
            for x, y in zip(a, b, strict=True)
        ]
        model = fit_joint(
            merged, JointConfig(absence=False, n_grid=21), max_iter=8, tol=1e-3
        )
        self.assertEqual(model.channels, ("ev", "tx"))
        self.assertEqual(len(model.reads), 2 * len(READ_ITEMS))
        fused = model.predict(merged[0])
        self.assertEqual(fused.estimated, (False,) * len(READ_ITEMS))

    def test_a_participant_missing_a_fitted_channel_is_rejected(self) -> None:
        model = fit_joint(
            simulate(60, seed=20), JointConfig(n_grid=21), max_iter=3, tol=1e-3
        )
        with self.assertRaises(ValueError):
            model.predict(JointParticipant("x", {"other": ()}))


class JointArtifactTests(unittest.TestCase):
    def test_round_trip_reproduces_predictions(self) -> None:
        train = simulate(200, seed=21, p_absent=(-0.5, -1.0))
        model = fit_joint(train, JointConfig(n_grid=21), max_iter=8, tol=1e-3)
        raw = json.loads(json.dumps(model.to_dict()))
        self.assertEqual(raw["schema"], "amber_joint/v1")
        again = JointModel.from_dict(raw)
        person = simulate(1, seed=22, p_absent=(-0.5, -1.0), prefix="h")[0]
        self.assertEqual(model.predict(person), again.predict(person))

    def test_a_foreign_schema_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            JointModel.from_dict({"schema": "amber_fusion/v1"})


def stage_of(
    people: Sequence[JointParticipant], channel: str
) -> list[JointParticipant]:
    """The absence flags of ``channel``'s missing reads, as an explicit stage source."""

    return [
        replace(p, absent=tuple(r.read is None for r in p.channels[channel]))
        for p in people
    ]


def reads_everywhere(people: Sequence[JointParticipant]) -> list[JointParticipant]:
    """Same people, but a channel that always reads (missing reads become level 0)."""

    return [
        replace(
            p,
            channels={
                "tr": tuple(
                    ChannelRead(0 if r.read is None else r.read, "range")
                    for r in p.channels["ev"]
                )
            },
        )
        for p in people
    ]


class DegenerateItemTests(unittest.TestCase):
    def test_a_wild_newton_step_is_rejected_not_fatal(self) -> None:
        """Expected counts of a read item that is never 0 (it overflowed exp(u[0]))."""

        from nesyprom.fusion.grm import _maximise, make_grid

        nodes, _ = make_grid(15, -4.0, 4.0)
        counts = [[0.0] * 4 for _ in nodes]
        counts[3] = [0.0, 1e-6, 1.7e-5, 0.0]
        counts[4] = [0.0, 0.000256, 0.005426, 0.000101]
        counts[5] = [0.0, 0.023816, 0.207746, 0.030708]
        counts[6] = [0.0, 0.376549, 0.651711, 0.83108]
        counts[7] = [0.0, 1.077188, 0.133269, 1.792461]
        counts[8] = [0.0, 0.497919, 0.001829, 0.33907]
        counts[9] = [0.0, 0.024152, 2e-06, 0.006565]
        counts[10] = [0.0, 0.00012, 0.0, 1.5e-05]
        u = _maximise([0.0, -4.171318, 1.205834, -0.184191], counts, nodes)
        self.assertTrue(all(math.isfinite(x) and abs(x) < 50 for x in u))


class StageAbsenceTests(unittest.TestCase):
    def test_stage_absence_taken_from_the_read_matches_the_read_path(self) -> None:
        train = simulate(300, seed=31, p_absent=(-0.5, -1.0))
        held = simulate(20, seed=32, p_absent=(-0.5, -1.0), prefix="h")
        a = fit_joint(train, JointConfig(n_grid=21), max_iter=12, tol=1e-6)
        b = fit_joint(
            stage_of(train, "ev"),
            JointConfig(n_grid=21, absence_source="stage"),
            max_iter=12,
            tol=1e-6,
        )
        self.assertEqual(sorted(b.absences), [f"*|{i}" for i in range(4)])
        for x, y in zip(held, stage_of(held, "ev"), strict=True):
            for u, v in zip(
                a.predict(x).total_probs, b.predict(y).total_probs, strict=True
            ):
                self.assertAlmostEqual(u, v, places=6)

    def test_absence_can_come_from_a_stage_the_channel_does_not_share(self) -> None:
        train = simulate(500, seed=33, p_absent=(-0.5, -1.0))
        stage = stage_of(train, "ev")
        full = [
            replace(r, absent=s.absent)
            for r, s in zip(reads_everywhere(train), stage, strict=True)
        ]
        read_mode = fit_joint(
            reads_everywhere(train), JointConfig(n_grid=21), max_iter=8, tol=1e-3
        )
        self.assertEqual(read_mode.absences, {})
        model = fit_joint(
            full, JointConfig(n_grid=21, absence_source="stage"), max_iter=8, tol=1e-3
        )
        self.assertEqual(model.channels, ("tr",))
        self.assertEqual(len(model.absences), 4)
        for ab in model.absences.values():
            self.assertLess(ab.slope, 0.0)
        flagged = JointParticipant("x", full[0].channels, None, None, (True,) * 4)
        clear = JointParticipant("y", full[0].channels, None, None, (False,) * 4)

        def mean_theta(person: JointParticipant) -> float:
            post = model.theta_posterior(person)
            return sum(t * w for t, w in zip(model.grm.nodes, post, strict=True))

        self.assertLess(mean_theta(flagged), mean_theta(clear))

    def test_stage_mode_needs_the_flags_for_every_participant(self) -> None:
        train = stage_of(simulate(60, seed=34, p_absent=(-0.5, -1.0)), "ev")
        cfg = JointConfig(n_grid=15, absence_source="stage")
        with self.assertRaises(ValueError):
            fit_joint([*train[:-1], replace(train[-1], absent=None)], cfg, max_iter=2)
        with self.assertRaises(ValueError):
            fit_joint(
                [*train[:-1], replace(train[-1], absent=(True,))], cfg, max_iter=2
            )
        model = fit_joint(train, cfg, max_iter=2)
        with self.assertRaises(ValueError):
            model.predict(replace(train[0], absent=None))

    def test_artifact_keeps_the_absence_source_and_old_artifacts_default_to_read(
        self,
    ) -> None:
        train = stage_of(simulate(150, seed=35, p_absent=(-0.5, -1.0)), "ev")
        model = fit_joint(
            train, JointConfig(n_grid=15, absence_source="stage"), max_iter=5
        )
        raw = json.loads(json.dumps(model.to_dict()))
        self.assertEqual(raw["config"]["absence_source"], "stage")
        again = JointModel.from_dict(raw)
        self.assertEqual(model.predict(train[0]), again.predict(train[0]))
        del raw["config"]["absence_source"]
        self.assertEqual(JointModel.from_dict(raw).config.absence_source, "read")


if __name__ == "__main__":
    unittest.main()
