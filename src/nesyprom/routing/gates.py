"""Gate scores (M3): equal-weight logistic gates over the draft flags and the
plausible-set spread. Their scores ``p_m`` and ``p_t`` are written to the trace;
under ``routing_mode="direct"`` they never route a criterion anywhere.

Features (the paper's φ^m, φ^t):

    φ^m = [implicit, hedging, conflict, spread]
    φ^t = [unclear_window, unclear_frequency, spread]   (0 when T_i = ∅)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from nesyprom.stats import LogisticModel

__all__ = [
    "MEANING_FEATURES",
    "TEMPORAL_FEATURES",
    "GateSet",
    "equal_weight_gates",
    "meaning_features",
    "temporal_features",
]

MEANING_FEATURES = ("implicit", "hedging", "conflict", "spread")
TEMPORAL_FEATURES = ("unclear_window", "unclear_frequency", "spread")


def meaning_features(flags: Mapping[str, bool], spread: float) -> list[float]:
    return [
        float(flags.get("implicit", False)),
        float(flags.get("hedging", False)),
        float(flags.get("conflict", False)),
        float(spread),
    ]


def temporal_features(
    flags: Mapping[str, bool], spread: float, has_temporal: bool
) -> list[float]:
    if not has_temporal:
        return [0.0, 0.0, 0.0]
    return [
        float(flags.get("unclear_window", False)),
        float(flags.get("unclear_frequency", False)),
        float(spread),
    ]


@dataclass(frozen=True)
class GateSet:
    meaning: LogisticModel
    temporal: LogisticModel
    tau_m: float
    tau_t: float
    method: str  # "learned" | "equal_weight"


def equal_weight_gates(tau: float = 0.5) -> GateSet:
    """Untrained ablation: equal unit weights, bias chosen so that a single
    active flag (or spread ≈ 1) crosses τ = 0.5. Any one flag routes."""

    return GateSet(
        meaning=LogisticModel(MEANING_FEATURES, (1.0, 1.0, 1.0, 1.0), -0.5),
        temporal=LogisticModel(TEMPORAL_FEATURES, (1.0, 1.0, 1.0), -0.5),
        tau_m=tau,
        tau_t=tau,
        method="equal_weight",
    )
