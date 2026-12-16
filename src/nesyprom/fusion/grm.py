"""Graded response model (Samejima) fitted by marginal MAP EM on a θ grid.

P(y ≥ k | θ) = σ(a (θ − b_k)), k = 1..3, θ ~ N(0, 1). Weak priors keep sparse
items finite: log a ~ N(0, 0.5²), b_k ~ N(0, 2²). Thresholds are ordered by
construction (b_2 = b_1 + e^u, b_3 = b_2 + e^v).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from nesyprom.stats import _solve

__all__ = ["GRM", "GRMItem", "fit_grm", "make_grid"]

LEVELS = 4
_FLOOR = 1e-12
_LOG_A_SD = 0.5
_B_SD = 2.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, x))))


def make_grid(n: int, lo: float, hi: float) -> tuple[list[float], list[float]]:
    """Equally spaced nodes and the normalised N(0, 1) weights on them."""

    nodes = [lo + (hi - lo) * q / (n - 1) for q in range(n)]
    dens = [math.exp(-0.5 * t * t) for t in nodes]
    total = sum(dens)
    return nodes, [d / total for d in dens]


@dataclass(frozen=True)
class GRMItem:
    a: float
    b: tuple[float, float, float]

    def probs(self, theta: float) -> tuple[float, float, float, float]:
        s = [1.0] + [_sigmoid(self.a * (theta - bk)) for bk in self.b] + [0.0]
        p = [max(s[k] - s[k + 1], _FLOOR) for k in range(LEVELS)]
        z = sum(p)
        return (p[0] / z, p[1] / z, p[2] / z, p[3] / z)


@dataclass(frozen=True)
class GRM:
    items: tuple[GRMItem, ...]
    n_grid: int = 61
    lo: float = -4.0
    hi: float = 4.0

    @cached_property
    def _grid(self) -> tuple[list[float], list[float]]:
        return make_grid(self.n_grid, self.lo, self.hi)

    @property
    def nodes(self) -> list[float]:
        return self._grid[0]

    @property
    def prior(self) -> list[float]:
        return self._grid[1]

    @cached_property
    def table(self) -> list[list[tuple[float, float, float, float]]]:
        """``table[item][node]`` = P(y = 0..3 | θ_node)."""

        return [[item.probs(t) for t in self.nodes] for item in self.items]


def _params(u: Sequence[float]) -> tuple[float, float, float, float]:
    a = math.exp(u[0])
    b1 = u[1]
    b2 = b1 + math.exp(u[2])
    b3 = b2 + math.exp(u[3])
    return a, b1, b2, b3


def _objective(
    u: Sequence[float], counts: list[list[float]], nodes: Sequence[float]
) -> tuple[float, list[float]]:
    """Expected complete-data log posterior of one item and its gradient in u."""

    a, b1, b2, b3 = _params(u)
    val = 0.0
    ga = gb1 = gb2 = gb3 = 0.0
    for th, r in zip(nodes, counts, strict=True):
        s1, s2, s3 = (_sigmoid(a * (th - b)) for b in (b1, b2, b3))
        g1, g2, g3 = s1 * (1 - s1), s2 * (1 - s2), s3 * (1 - s3)
        p = (
            max(1 - s1, _FLOOR),
            max(s1 - s2, _FLOOR),
            max(s2 - s3, _FLOOR),
            max(s3, _FLOOR),
        )
        w = [r[k] / p[k] for k in range(LEVELS)]
        val += sum(r[k] * math.log(p[k]) for k in range(LEVELS))
        da1, da2, da3 = (th - b1) * g1, (th - b2) * g2, (th - b3) * g3
        ga += -w[0] * da1 + w[1] * (da1 - da2) + w[2] * (da2 - da3) + w[3] * da3
        gb1 += (w[0] - w[1]) * a * g1
        gb2 += (w[1] - w[2]) * a * g2
        gb3 += (w[2] - w[3]) * a * g3
    for b in (b1, b2, b3):
        val -= 0.5 * (b / _B_SD) ** 2
    val -= 0.5 * (u[0] / _LOG_A_SD) ** 2
    gb1 -= b1 / _B_SD**2
    gb2 -= b2 / _B_SD**2
    gb3 -= b3 / _B_SD**2
    e2, e3 = math.exp(u[2]), math.exp(u[3])
    grad = [
        ga * a - u[0] / _LOG_A_SD**2,
        gb1 + gb2 + gb3,
        e2 * (gb2 + gb3),
        e3 * gb3,
    ]
    return val, grad


def _maximise(
    u: list[float], counts: list[list[float]], nodes: Sequence[float]
) -> list[float]:
    """Damped Newton ascent (analytic gradient, finite-difference Hessian)."""

    val, grad = _objective(u, counts, nodes)
    lam = 1e-3
    for _ in range(25):
        hess = []
        for j in range(len(u)):
            up, dn = list(u), list(u)
            up[j] += 1e-5
            dn[j] -= 1e-5
            hess.append(
                [
                    (x - y) / 2e-5
                    for x, y in zip(
                        _objective(up, counts, nodes)[1],
                        _objective(dn, counts, nodes)[1],
                        strict=True,
                    )
                ]
            )
        moved = False
        for _try in range(14):
            system = [
                [
                    -(hess[i][j] + hess[j][i]) / 2 + (lam if i == j else 0.0)
                    for j in range(4)
                ]
                for i in range(4)
            ]
            try:
                step = _solve(system, grad)
            except ArithmeticError:
                lam *= 10
                continue
            cand = [x + s for x, s in zip(u, step, strict=True)]
            try:
                new_val, new_grad = _objective(cand, counts, nodes)
            except OverflowError:  # a wild step (sparse item): reject it like any other
                lam *= 10
                continue
            if new_val >= val - 1e-12:
                u, val, grad = cand, new_val, new_grad
                lam = max(lam / 3, 1e-6)
                moved = True
                break
            lam *= 10
        if not moved or max(abs(s) for s in step) < 1e-7:
            break
    return u


def _start(column: Sequence[int | None]) -> list[float]:
    seen = [y for y in column if y is not None]
    n = max(len(seen), 1)
    b: list[float] = []
    for k in (1, 2, 3):
        p = min(max(sum(y >= k for y in seen) / n, 0.03), 0.97)
        t = -1.2 * math.log(p / (1 - p))
        b.append(max(t, b[-1] + 0.1) if b else t)
    return [0.0, b[0], math.log(b[1] - b[0]), math.log(b[2] - b[1])]


def fit_grm(
    responses: Sequence[Sequence[int | None]],
    *,
    n_grid: int = 61,
    lo: float = -4.0,
    hi: float = 4.0,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> GRM:
    """Marginal MAP EM. ``responses[n][i]`` is the 0-3 level of person n on
    item i, or None (skipped; the person still informs the other items)."""

    if not responses:
        raise ValueError("no responses to fit")
    n_items = len(responses[0])
    nodes, prior = make_grid(n_grid, lo, hi)
    patterns = Counter(tuple(r) for r in responses)
    u = [_start([r[i] for r in responses]) for i in range(n_items)]
    for _ in range(max_iter):
        table = [[GRMItem(math.exp(x[0]), _b(x)).probs(t) for t in nodes] for x in u]
        counts = [[[0.0] * LEVELS for _ in nodes] for _ in range(n_items)]
        for pat, c in patterns.items():
            post = list(prior)
            for i, y in enumerate(pat):
                if y is not None:
                    post = [p * row[y] for p, row in zip(post, table[i], strict=True)]
            z = sum(post)
            for i, y in enumerate(pat):
                if y is not None:
                    for q, p in enumerate(post):
                        counts[i][q][y] += c * p / z
        new_u = [_maximise(list(u[i]), counts[i], nodes) for i in range(n_items)]
        delta = max(
            abs(x - y)
            for old, new in zip(u, new_u, strict=True)
            for x, y in zip(old, new, strict=True)
        )
        u = new_u
        if delta < tol:
            break
    return GRM(tuple(GRMItem(math.exp(x[0]), _b(x)) for x in u), n_grid, lo, hi)


def _b(u: Sequence[float]) -> tuple[float, float, float]:
    _, b1, b2, b3 = _params(u)
    return b1, b2, b3
