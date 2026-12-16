"""Plausible sets over the reader's answer-token distribution.

The set is the *self-reported* one: the levels the draft listed as plausible,
every level holding at least ``self_report_floor`` answer-token mass, and the
argmax. Its normalised size is the ``spread`` that feeds the gate scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

__all__ = ["self_reported_set", "spread"]


def _argmax(probs: Mapping[str, float], order: Sequence[str]) -> str:
    return max(order, key=lambda code: (probs.get(code, 0.0), -order.index(code)))


def self_reported_set(
    probs: Mapping[str, float],
    order: Sequence[str],
    floor: float = 0.15,
    stated: Sequence[str] = (),
) -> tuple[str, ...]:
    """The model's own view: levels it listed as plausible, plus any level
    holding >= ``floor`` answer-token mass, plus the argmax."""

    top = _argmax(probs, order)
    listed = set(stated)
    return tuple(
        c for c in order if probs.get(c, 0.0) >= floor or c == top or c in listed
    )


def spread(members: Sequence[str], order: Sequence[str]) -> float:
    if len(order) <= 1:
        return 0.0
    return (len(members) - 1) / (len(order) - 1)
