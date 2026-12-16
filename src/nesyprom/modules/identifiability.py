"""Evidence state -> identifiability state (no LLM).

An *evidence atom* is an informative item; its level constraint L(e) says which
levels the statement alone is compatible with. The compatible set C_i combines
the atoms, and the state says whether the transcript identifies the level,
only constrains it, or says nothing usable. Items in a
criterion's evidence list have already passed the quote verifier.

``level_constraint`` uses a grounded day range D(e) where the quote carries an
explicit count or arithmetic ("three nights a week"; parsed by rule, never by a
model): it returns {y : B_y ∩ D(e) ≠ ∅}.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from nesyprom.modules.temporal_rules import band_levels, parse_day_range
from nesyprom.modules.verifier import normalize
from nesyprom.spec import Criterion
from nesyprom.trace import EvidenceItem

__all__ = [
    "IMPUTE_STATES",
    "RECHECK_STATES",
    "STRATA",
    "Basis",
    "Factors",
    "State",
    "Stratum",
    "basis_of",
    "compatible_set",
    "explicit_day_range",
    "factorize",
    "identifiability_state",
    "informative",
    "level_constraint",
    "stratum_of",
    "upgrade_for_conflict",
]

State = Literal[
    "ABSENT",
    "OUT_OF_WINDOW",
    "CONFLICTING",
    "RELEVANT_INSUFFICIENT",
    "NEGATED",
    "SUPPORTED_SPECIFIC",
    "SUPPORTED_RANGE",
]
Basis = Literal["IDENTIFIED", "INFERRED", "IMPUTED"]
Stratum = Literal["specific", "range", "unresolved", "absent"]
STRATA: tuple[Stratum, ...] = ("specific", "range", "unresolved", "absent")

IMPUTE_STATES: tuple[State, ...] = ("ABSENT", "OUT_OF_WINDOW")
RECHECK_STATES: tuple[State, ...] = (*IMPUTE_STATES, "RELEVANT_INSUFFICIENT")

# A denial carrying one of these is "qualified": it leaves level 1 open.
_HEDGES = (
    "not really",
    "not much",
    "not that",
    "not too",
    "not so",
    "a little",
    "a bit",
    "kind of",
    "sort of",
    "barely",
    "hardly",
)


def informative(item: EvidenceItem) -> bool:
    """Relevance >= medium, not historical, stance not unclear."""

    return (
        item.relevance != "low"
        and item.temporal_scope != "historical"
        and item.stance != "unclear"
    )


def _qualified(quote: str) -> bool:
    padded = f" {normalize(quote)} "
    return any(f" {h} " in padded for h in _HEDGES)


def explicit_day_range(
    item: EvidenceItem, criterion: Criterion
) -> tuple[float, float] | None:
    """D(e): the day range an item's quote states outright, else None."""

    req = criterion.temporal
    if req is None or req.mode != "frequency_bands":
        return None
    return parse_day_range(item.quote, req.window_days)


def level_constraint(item: EvidenceItem, criterion: Criterion) -> frozenset[str]:
    """Level codes one atom is compatible with (support with an explicit day
    range: the levels whose bands meet it; other support: all but the absent
    level; unqualified denial: absent only; qualified denial: absent and the
    next level; otherwise all levels)."""

    low = min(level.score for level in criterion.levels)
    absent = {level.code for level in criterion.levels if level.score == low}
    if item.stance == "supports":
        present = set(criterion.codes) - absent
        days = explicit_day_range(item, criterion)
        if days is not None:
            return frozenset(present & set(band_levels(criterion, *days))) or (
                frozenset(present)
            )
        return frozenset(present)
    if item.stance == "against":
        if not _qualified(item.quote):
            return frozenset(absent)
        nxt = min(level.score for level in criterion.levels if level.score > low)
        return frozenset(
            absent | {level.code for level in criterion.levels if level.score == nxt}
        )
    return frozenset(criterion.codes)


def compatible_set(
    items: Sequence[EvidenceItem], criterion: Criterion
) -> tuple[str, ...]:
    """Intersection of the atoms' constraints if non-empty, their union if
    disjoint, every level when there is no atom."""

    atoms = [level_constraint(e, criterion) for e in items if informative(e)]
    if not atoms:
        return criterion.codes
    keep = frozenset.intersection(*atoms) or frozenset.union(*atoms)
    return tuple(c for c in criterion.codes if c in keep)


def identifiability_state(items: Sequence[EvidenceItem], criterion: Criterion) -> State:
    """First matching state. Support plus denial is CONFLICTING only when the
    atoms' level constraints are disjoint: a hedged denial ("not really") next
    to a reported symptom is compatible with the next-to-lowest level."""

    if not items:
        return "ABSENT"
    if all(e.temporal_scope == "historical" for e in items):
        return "OUT_OF_WINDOW"
    atoms = [e for e in items if informative(e)]
    support = [e for e in atoms if e.stance == "supports"]
    denial = [e for e in atoms if e.stance == "against"]
    if support and denial:
        if not frozenset.intersection(*(level_constraint(e, criterion) for e in atoms)):
            return "CONFLICTING"
        denial = []
    if not atoms:
        return "RELEVANT_INSUFFICIENT"
    if denial:
        return "NEGATED"
    if any(e.frequency_phrase or explicit_day_range(e, criterion) for e in support):
        return "SUPPORTED_SPECIFIC"
    return "SUPPORTED_RANGE"


@dataclass(frozen=True)
class Factors:
    """The three independent facts the v2 state mixes (``identifiability_mode``
    v3). ``presence``: supported / denied / mixed (informative items on both
    sides, kept side by side) / none. ``frequency_info``: how precisely the
    supporting items say how often (specific / range / none). ``score_identifiable``:
    the compatible set holds exactly one level."""

    presence: Literal["supported", "denied", "mixed", "none"]
    frequency_info: Literal["specific", "range", "none"]
    score_identifiable: bool


def factorize(items: Sequence[EvidenceItem], criterion: Criterion) -> Factors:
    atoms = [e for e in items if informative(e)]
    support = [e for e in atoms if e.stance == "supports"]
    denial = [e for e in atoms if e.stance == "against"]
    presence: Literal["supported", "denied", "mixed", "none"] = (
        "mixed"
        if support and denial
        else "supported"
        if support
        else "denied"
        if denial
        else "none"
    )
    frequency: Literal["specific", "range", "none"] = "none"
    if support:
        specific = any(
            e.frequency_phrase or explicit_day_range(e, criterion) for e in support
        )
        frequency = "specific" if specific else "range"
    return Factors(presence, frequency, len(compatible_set(items, criterion)) == 1)


def basis_of(state: State, score_identifiable: bool | None = None) -> Basis:
    """v2 (``score_identifiable`` None): every identifying state is IDENTIFIED.
    v3: it is IDENTIFIED only when the compatible set is one level, else INFERRED."""

    if state in ("NEGATED", "SUPPORTED_SPECIFIC", "SUPPORTED_RANGE"):
        return "INFERRED" if score_identifiable is False else "IDENTIFIED"
    if state in ("CONFLICTING", "RELEVANT_INSUFFICIENT"):
        return "INFERRED"
    return "IMPUTED"


def stratum_of(state: str, presence: str, score_identifiable: bool) -> Stratum:
    """The evidence stratum of a criterion from its v3 trace fields
    (``identifiability``, ``presence``, ``score_identifiable``); the router and the
    analysis use this one definition. ``absent``: no in-window evidence.
    ``unresolved``: CONFLICTING / RELEVANT_INSUFFICIENT, or support and denial
    side by side with no single level left. ``specific``: one level is compatible.
    ``range``: the evidence points one way (supported or denied) but leaves
    several levels. ``presence`` "" is a v2 trace: raises."""

    if presence not in ("supported", "denied", "mixed", "none"):
        raise ValueError("stratum_of needs the v3 factors (identifiability_mode=v3)")
    if state in IMPUTE_STATES:
        return "absent"
    if state in ("CONFLICTING", "RELEVANT_INSUFFICIENT"):
        return "unresolved"
    if score_identifiable:
        return "specific"
    return "range" if presence in ("supported", "denied") else "unresolved"


def upgrade_for_conflict(
    state: State, items: Sequence[EvidenceItem], cited: Iterable[str]
) -> State:
    """A profiler ``conflict`` flag citing two or more informative items turns
    NEGATED / SUPPORTED_* into CONFLICTING. Two, because the deterministic
    conflict flag cites one item from each side and may include a
    non-informative one."""

    if basis_of(state) != "IDENTIFIED":
        return state
    ids = set(cited)
    if sum(1 for e in items if e.id in ids and informative(e)) >= 2:
        return "CONFLICTING"
    return state
