"""Offline tests for the graded-response model (synthetic data only)."""

import random
import unittest

from nesyprom.fusion.grm import GRMItem, fit_grm, make_grid

TRUE_ITEMS = (
    GRMItem(1.0, (-1.0, 0.2, 1.3)),
    GRMItem(1.6, (-0.6, 0.4, 1.1)),
    GRMItem(0.8, (-1.4, -0.2, 1.0)),
    GRMItem(1.2, (-0.8, 0.3, 1.5)),
    GRMItem(1.8, (-0.4, 0.5, 1.2)),
)


def simulate(items: tuple[GRMItem, ...], n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        theta = rng.gauss(0.0, 1.0)
        row = []
        for item in items:
            u, acc, y = rng.random(), 0.0, 3
            for k, p in enumerate(item.probs(theta)):
                acc += p
                if u < acc:
                    y = k
                    break
            row.append(y)
        rows.append(row)
    return rows


class GRMTests(unittest.TestCase):
    def test_recovers_known_parameters(self) -> None:
        fitted = fit_grm(simulate(TRUE_ITEMS, 2000, seed=1), n_grid=41)
        for true, got in zip(TRUE_ITEMS, fitted.items, strict=True):
            self.assertAlmostEqual(got.a, true.a, delta=0.2)
            for tb, gb in zip(true.b, got.b, strict=True):
                self.assertAlmostEqual(gb, tb, delta=0.2)

    def test_thresholds_stay_ordered_on_sparse_data(self) -> None:
        rng = random.Random(3)
        rows = [
            [rng.choice([0, 0, 0, 0, 1, 1, 2]) for _ in range(4)] for _ in range(60)
        ]
        fitted = fit_grm(rows, n_grid=31)
        for item in fitted.items:
            self.assertLess(item.b[0], item.b[1])
            self.assertLess(item.b[1], item.b[2])
            self.assertGreater(item.a, 0.0)

    def test_missing_cells_are_skipped(self) -> None:
        rows: list[list[int | None]] = [list(r) for r in simulate(TRUE_ITEMS, 600, 2)]
        for i, row in enumerate(rows):
            if i % 5 == 0:
                row[2] = None
        fitted = fit_grm(rows, n_grid=31)
        self.assertEqual(len(fitted.items), len(TRUE_ITEMS))

    def test_category_probabilities_sum_to_one(self) -> None:
        for theta in (-3.0, 0.0, 2.5):
            self.assertAlmostEqual(sum(TRUE_ITEMS[1].probs(theta)), 1.0)

    def test_grid_weights_are_a_distribution(self) -> None:
        nodes, weights = make_grid(61, -4.0, 4.0)
        self.assertEqual(len(nodes), 61)
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertAlmostEqual(
            sum(n * w for n, w in zip(nodes, weights, strict=True)), 0.0
        )
