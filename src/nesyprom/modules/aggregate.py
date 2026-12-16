"""M6: aggregation rule A and safety override (no LLM)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nesyprom.metrics import band_of
from nesyprom.spec import ProtocolSpec
from nesyprom.trace import CriterionTrace, EvidenceItem

__all__ = ["aggregate", "key_symptoms", "safety_check"]


def aggregate(protocol: ProtocolSpec, codes: Mapping[str, str]) -> dict[str, Any]:
    """``codes``: criterion id -> final level code for every scored criterion."""

    rule = protocol.aggregation
    scored = protocol.scored_criteria
    scores = {c.id: c.score(codes[c.id]) for c in scored if c.id in codes}
    out: dict[str, Any] = {
        "item_scores": scores,
        "complete": len(scores) == len(scored),
    }
    if rule.kind == "sum":
        total = sum(scores.values())
        out["total"] = total
        if rule.cutoff is not None:
            out["binary"] = int(total >= rule.cutoff)
        out["bands"] = {
            name: band_of(total, table) for name, table in rule.bands.items()
        }
    else:
        present = [c for c in scored if scores.get(c.id, 0) > 0]
        count = len(present)
        core = any(c.construct in rule.required_any for c in present)
        out["symptom_count"] = count
        out["core_symptom_present"] = core
        # Named deliberately: a symptom-profile rule, never a diagnosis.
        out["criterion_a_profile_met"] = int(count >= (rule.min_count or 0) and core)
    return out


def key_symptoms(
    protocol: ProtocolSpec, traces: Mapping[str, CriterionTrace], k: int = 4
) -> list[str]:
    """Up to ``k`` items with the highest estimated
    scores (ties broken by the draft's probability of a non-zero level)."""

    rows = []
    for c in protocol.scored_criteria:
        trace = traces.get(c.id)
        if trace is None or trace.final_score <= 0:
            continue
        nonzero = sum(p for code, p in trace.draft.probs.items() if c.score(code) > 0)
        rows.append((trace.final_score, nonzero, c.id))
    rows.sort(key=lambda r: (-r[0], -r[1], r[2]))
    return [cid for _, _, cid in rows[:k]]


def safety_check(
    protocol: ProtocolSpec,
    evidence: Mapping[str, Sequence[EvidenceItem]],
    traces: Mapping[str, CriterionTrace],
) -> dict[str, Any]:
    """Forced flag whenever verified evidence on a safety criterion supports
    the symptom (relevance >= medium), regardless of the criterion's final
    score, or whenever that criterion is scored above its lowest level."""

    hits: list[dict[str, str]] = []
    for c in protocol.criteria:
        if not c.safety:
            continue
        for item in evidence.get(c.id, []):
            # Supporting, at least medium-relevance evidence forces the flag;
            # weak or mixed hints alone do not (they stay in the trace).
            if item.stance == "supports" and item.relevance in ("high", "medium"):
                hits.append(
                    {
                        "criterion": c.id,
                        "evidence_id": item.id,
                        "segment_id": item.segment_id,
                    }
                )
        trace = traces.get(c.id)
        if (
            trace is not None
            and trace.final_score > 0
            and trace.state == "assessed"  # never from the insufficient-evidence policy
            and not any(h["criterion"] == c.id for h in hits)
        ):
            hits.append({"criterion": c.id, "evidence_id": "", "segment_id": ""})
    return {
        "flag": bool(hits),
        "hits": hits,
        "statement": (
            "Possible risk content detected: route to a qualified clinician for review."
            if hits
            else ""
        ),
    }
