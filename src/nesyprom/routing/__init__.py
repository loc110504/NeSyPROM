"""M3: plausible sets, gate scores, router (direct mode)."""

from nesyprom.routing.conformal import self_reported_set, spread
from nesyprom.routing.gates import GateSet, equal_weight_gates
from nesyprom.routing.router import Route, Router

__all__ = [
    "GateSet",
    "Route",
    "Router",
    "equal_weight_gates",
    "self_reported_set",
    "spread",
]
