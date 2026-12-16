"""M3 router, reduced to the ``direct`` mode this release runs: nothing is
interpreted by a specialist, but the gate scores ``p_m`` and ``p_t`` of every
criterion are still computed and written to the trace.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from nesyprom.modules.identifiability import STRATA
from nesyprom.routing.gates import GateSet, meaning_features, temporal_features

__all__ = ["Route", "Router", "RoutingMode", "validate_triggers"]

RoutingMode = Literal["direct"]
Path = Literal["direct"]

_ROUTES = ("meaning", "temporal", "both")
_TRIGGER_FLAG_TYPES = ("any", "pragmatic", "temporal")
_TRIGGER_KEYS = {"route", "stratum", "flag_type"}


def validate_triggers(rows: object) -> tuple[dict[str, str], ...]:
    """Check a trigger table (``route``, ``stratum``, optional ``flag_type`` per
    row, default ``any``) and return it with the default filled in."""

    if not isinstance(rows, (list, tuple)):
        raise ValueError("stratum_triggers must be a list of rows")
    out: list[dict[str, str]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"stratum_triggers[{i}] must be an object")
        extra = sorted(set(row) - _TRIGGER_KEYS)
        if extra:
            raise ValueError(f"stratum_triggers[{i}]: unknown keys {extra}")
        full = {"flag_type": "any", **row}
        for key, allowed in (
            ("route", _ROUTES),
            ("stratum", STRATA),
            ("flag_type", _TRIGGER_FLAG_TYPES),
        ):
            if full.get(key) not in allowed:
                raise ValueError(
                    f"stratum_triggers[{i}].{key}={full.get(key)!r}: "
                    f"choose from {allowed}"
                )
        out.append(full)
    return tuple(out)


@dataclass(frozen=True)
class Route:
    path: Path
    p_m: float
    p_t: float
    recheck: bool
    trigger: int = -1


class Router:
    def __init__(self, gates: GateSet) -> None:
        self.gates = gates

    def route(
        self,
        flags: dict[str, bool],
        spread: float,
        *,
        has_temporal: bool,
        recheck_allowed: bool,
    ) -> Route:
        p_m = self.gates.meaning.predict(meaning_features(flags, spread))
        p_t = (
            self.gates.temporal.predict(temporal_features(flags, spread, True))
            if has_temporal
            else 0.0
        )
        recheck = recheck_allowed and flags.get("sparse", False)
        return Route(path="direct", p_m=p_m, p_t=p_t, recheck=recheck)
