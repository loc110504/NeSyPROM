"""Predictive summaries shared by the joint model: the ``Fused`` result and the
item / total distributions built from posterior node weights.

The item estimate is the posterior median, the total estimate the median of the
total distribution (a convolution of the item predictives per grid node, mixed
over the latent severity), and the screen ``P(total >= cutoff) >= 0.5`` (fixed,
never tuned).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = ["ABSENT", "LEVELS", "Fused", "median_of", "total_distribution"]

LEVELS = 4
ABSENT = "absent"


@dataclass(frozen=True)
class Fused:
    item_probs: tuple[tuple[float, ...], ...]
    items: tuple[int, ...]
    total_probs: tuple[float, ...]
    total: float
    p_screen: float
    screen: int
    estimated: tuple[bool, ...]


def median_of(probs: Sequence[float]) -> int:
    cum = 0.0
    for k, p in enumerate(probs):
        cum += p
        if cum >= 0.5 - 1e-12:
            return k
    return len(probs) - 1


def _convolve(dists: Sequence[Sequence[float]]) -> list[float]:
    out = [1.0]
    for d in dists:
        new = [0.0] * (len(out) + len(d) - 1)
        for i, p in enumerate(out):
            if p:
                for k, q in enumerate(d):
                    new[i + k] += p * q
        out = new
    return out


def total_distribution(
    weights: Sequence[float], cond: Sequence[Sequence[Sequence[float]]]
) -> list[float]:
    """Σ_q w_q · conv_i(cond[q][i]) for node weights summing to 1."""

    mixed: list[float] | None = None
    for w, per_item in zip(weights, cond, strict=True):
        dist = _convolve(per_item)
        if mixed is None:
            mixed = [w * p for p in dist]
        else:
            mixed = [m + w * p for m, p in zip(mixed, dist, strict=True)]
    return mixed or [1.0]


def _summarise(
    weights: Sequence[float],
    cond: Sequence[Sequence[Sequence[float]]],
    estimated: tuple[bool, ...],
    cutoff: int,
) -> Fused:
    n_items = len(cond[0])
    item_probs = tuple(
        tuple(
            sum(w * cond[q][i][y] for q, w in enumerate(weights)) for y in range(LEVELS)
        )
        for i in range(n_items)
    )
    total_probs = tuple(total_distribution(weights, cond))
    p_screen = sum(total_probs[cutoff:])
    return Fused(
        item_probs,
        tuple(median_of(p) for p in item_probs),
        total_probs,
        float(median_of(total_probs)),
        p_screen,
        int(p_screen >= 0.5),
        estimated,
    )
