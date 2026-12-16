"""Numeric/categorical view of a trace: the only thing the diagnostics keep.

Text fields (quotes, contexts, rationales) are never copied out of a
:class:`~nesyprom.trace.RecordResult`, so nothing downstream can print them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from nesyprom.fusion.model import ABSENT
from nesyprom.modules.identifiability import informative, stratum_of
from nesyprom.records import Gold
from nesyprom.trace import CriterionTrace, EvidenceItem, RecordResult

__all__ = ["ItemObs", "ParticipantObs", "observe"]

PATHS = ("direct", "meaning", "temporal", "both")

LEVEL_CODES = ("0", "1", "2", "3")


@dataclass(frozen=True)
class ItemObs:
    pid: str
    criterion: str
    gold: int | None
    pred: int  # v2 direct score (read, or the v2 imputation)
    read: int | None  # draft top level; None when no draft was made
    probs: tuple[float, ...] | None  # draft probabilities over levels 0-3
    state: str  # v2 identifiability state
    presence: str  # supported / denied / mixed / none (v3 factor, derived)
    compatible: tuple[int, ...]
    imputed: bool
    n_evidence: int
    flags: dict[str, bool]
    paths: dict[str, int]  # counterfactual path outcomes (levels)
    has_temporal: bool

    @property
    def stratum(self) -> str:
        """The shared evidence stratum (``identifiability.stratum_of``); an item
        without a draft read is ``absent``."""

        if self.read is None:
            return ABSENT
        return stratum_of(self.state, self.presence, len(self.compatible) == 1)


@dataclass(frozen=True)
class ParticipantObs:
    pid: str
    items: tuple[ItemObs, ...]
    gold_total: int | None


def _probs(trace: CriterionTrace) -> tuple[float, ...] | None:
    raw = trace.draft.probs
    if not raw or any(c not in raw for c in LEVEL_CODES):
        return None
    vals = [float(raw[c]) for c in LEVEL_CODES]
    z = sum(vals)
    return tuple(v / z for v in vals) if z > 0 else None


def _presence(evidence: Sequence[EvidenceItem]) -> str:
    """The v3 presence factor (same rule as ``identifiability.factorize``, which
    needs the criterion only for the frequency factor)."""

    atoms = [e for e in evidence if informative(e)]
    support = any(e.stance == "supports" for e in atoms)
    denial = any(e.stance == "against" for e in atoms)
    if support and denial:
        return "mixed"
    return "supported" if support else "denied" if denial else "none"


def _item(
    pid: str, cid: str, trace: CriterionTrace, gold: int | None, path: str
) -> ItemObs:
    assessed = trace.state == "assessed"
    if path == "direct" and assessed and "direct" in trace.path_outcomes:
        pred = int(trace.path_outcomes["direct"])
    else:
        pred = int(trace.final_code)
    return ItemObs(
        pid=pid,
        criterion=cid,
        gold=gold,
        pred=pred,
        read=int(trace.draft.top) if assessed else None,
        probs=_probs(trace) if assessed else None,
        state=trace.identifiability,
        presence=_presence(trace.evidence),
        compatible=tuple(int(c) for c in trace.compatible),
        imputed=trace.imputed or trace.state == "insufficient_evidence",
        n_evidence=len(trace.evidence),
        flags=dict(trace.draft.flags),
        paths={p: int(c) for p, c in trace.path_outcomes.items() if p in PATHS},
        has_temporal=trace.temporal is not None,
    )


def observe(
    result: RecordResult,
    criteria: Sequence[str],
    gold: Gold | None,
    *,
    path: str = "final",
) -> ParticipantObs:
    """``path='final'``: the score the run reported; ``'direct'``: the direct
    route's score (draft top for assessed items), as logged in always-both runs."""

    golds: Sequence[int | None] = gold.items if gold else [None] * len(criteria)
    items = tuple(
        _item(result.record_id, cid, result.criteria[cid], g, path)
        for cid, g in zip(criteria, golds, strict=True)
    )
    return ParticipantObs(result.record_id, items, gold.total if gold else None)
