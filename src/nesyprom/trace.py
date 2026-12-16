"""Per-criterion and per-record traces (the data contract between modules).

A trace keeps every stage output of a criterion (evidence, identifiability
state, draft), so later stages and analyses read it without calling the model
again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

__all__ = [
    "Adjudication",
    "CriterionTrace",
    "Draft",
    "EvidenceItem",
    "MeaningReading",
    "RecordResult",
    "Rejection",
    "TemporalReading",
]

FLAG_TYPES = (
    "implicit",
    "hedging",
    "conflict",
    "unclear_window",
    "unclear_frequency",
    "sparse",
)


@dataclass(frozen=True)
class EvidenceItem:
    id: str
    criterion_id: str
    segment_id: str
    quote: str
    context: str
    relevance: Literal["low", "medium", "high"]
    stance: Literal["supports", "against", "unclear"] = "supports"
    time_expression: str = ""
    origin: Literal["extract", "recheck", "gold"] = "extract"
    # How the verifier matched the quote (exact/elided/relocated/whole_segment);
    # "" when no verifier ran (oracle evidence, ``quote_verifier`` off).
    quote_status: str = ""
    temporal_scope: Literal["in_window", "historical", "unclear"] = "unclear"
    frequency_phrase: str = ""  # verbatim substring of ``quote`` or ""
    # Code-written note ("reply to a question about sleep") on a reply that
    # passed the topicless guard through its question (context_policy
    # ``local_question``); "" otherwise. Never interviewer wording.
    gloss: str = ""


@dataclass(frozen=True)
class Rejection:
    criterion_id: str
    segment_id: str
    quote: str
    reason: str


@dataclass(frozen=True)
class Draft:
    probs: dict[str, float]
    top: str
    prob_method: str
    flags: dict[str, bool]
    flag_evidence: dict[str, list[str]]
    rationale: str
    dropped_flags: list[str] = field(default_factory=list)
    status: Literal["ok", "no_evidence", "failed"] = "ok"
    plausible_options: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MeaningReading:
    literal_reading: str
    implicit_readings: list[dict[str, Any]]
    alternative_reading: str
    leaning: Literal["supports", "against", "mixed", "unclear"]
    uncertainty: Literal["low", "medium", "high"]
    guideline_ids: list[str] = field(default_factory=list)
    filtered: bool = False
    status: Literal["ok", "failed"] = "ok"


@dataclass(frozen=True)
class TemporalReading:
    within_window: Literal["yes", "partly", "no", "unclear"]
    days_lo: float | None
    days_hi: float | None
    duration_note: str
    confidence: Literal["low", "medium", "high"]
    compatible: tuple[str, ...]
    constrained: bool
    guideline_ids: list[str] = field(default_factory=list)
    status: Literal["ok", "failed"] = "ok"
    # Grounded temporal reading. The model labels the anchor
    # and the frequency wording; day numbers come only from rules over the
    # quotes, so ``days_lo``/``days_hi`` are rule-derived (None without an
    # explicit count) and ``anchor_span_days`` is a parsed interview-relative
    # span. ``anchor_limited``: a frequency signal existed but the anchor did
    # not cover the window, so K is every level.
    anchor_type: Literal[
        "interview_relative", "calendar", "event", "habitual", "none"
    ] = "none"
    frequency_phrase: str = ""  # verbatim substring of a cited quote or ""
    frequency_class: Literal["none", "some", "most", "nearly_all", "unknown"] = (
        "unknown"
    )
    window_status: Literal["in_window", "partial", "historical", "unknown"] = "unknown"
    anchor_span_days: float | None = None
    anchor_limited: bool = False


@dataclass(frozen=True)
class Adjudication:
    code: str
    evidence_ids: list[str]
    explanation: str
    final_set: tuple[str, ...]
    outside_k_justification: str = ""
    guideline_ids: list[str] = field(default_factory=list)
    unverified_citations: list[str] = field(default_factory=list)
    status: Literal["ok", "failed"] = "ok"


@dataclass
class CriterionTrace:
    criterion_id: str
    evidence: list[EvidenceItem]
    draft: Draft
    plausible: tuple[str, ...]
    plausible_method: str
    spread: float
    path: str
    p_m: float
    p_t: float
    recheck_done: bool
    meaning: MeaningReading | None
    temporal: TemporalReading | None
    adjudication: Adjudication | None
    final_code: str
    final_score: int
    state: Literal["assessed", "insufficient_evidence", "failed"]
    calls: int = 0
    tokens: int = 0  # prompt + completion over this criterion's calls (cached count)
    path_outcomes: dict[str, str] = field(default_factory=dict)
    guidelines_retrieved: list[str] = field(default_factory=list)
    # Identifiability (empty/False when ``identifiability`` is off or the trace
    # predates it): state, output basis, compatible level codes, and whether the
    # level is a labelled statistical imputation.
    identifiability: str = ""
    basis: str = ""
    compatible: list[str] = field(default_factory=list)
    imputed: bool = False
    # Plausible-set constraint modes: ``clamped`` = soft clamp moved the answer,
    # ``outside_plausible`` = the adjudicator chose outside P_i, ``free_code`` =
    # the unconstrained adjudication of the both-path (counterfactual logs).
    clamped: bool = False
    outside_plausible: bool = False
    free_code: str = ""
    # Evidence funnel (extracted, quote_rejected, topicless, topicless_resolved,
    # rescoped_historical, low_relevance, dedup, truncated_topk, kept); empty for
    # oracle evidence and traces that predate it.
    funnel: dict[str, int] = field(default_factory=dict)
    # Factorized identifiability (``identifiability_mode`` v3; "" / False otherwise):
    # presence supported|denied|mixed|none, frequency_info specific|range|none,
    # and whether the compatible set holds exactly one level.
    presence: str = ""
    frequency_info: str = ""
    score_identifiable: bool = False
    # ``routing_mode`` stratum: index of the trigger-table row that sent this
    # criterion to a specialist (``path`` is what ran), -1 when none did.
    trigger: int = -1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CriterionTrace:
        raw = dict(raw)
        raw["evidence"] = [EvidenceItem(**e) for e in raw["evidence"]]
        raw["draft"] = Draft(**raw["draft"])
        raw["plausible"] = tuple(raw["plausible"])
        if raw.get("meaning") is not None:
            raw["meaning"] = MeaningReading(**raw["meaning"])
        if raw.get("temporal") is not None:
            t = dict(raw["temporal"])
            t["compatible"] = tuple(t["compatible"])
            raw["temporal"] = TemporalReading(**t)
        if raw.get("adjudication") is not None:
            a = dict(raw["adjudication"])
            a["final_set"] = tuple(a["final_set"])
            raw["adjudication"] = Adjudication(**a)
        return cls(**raw)


@dataclass
class RecordResult:
    record_id: str
    protocol_id: str
    source_id: str
    criteria: dict[str, CriterionTrace]
    aggregate: dict[str, Any]
    safety: dict[str, Any]
    cost: dict[str, Any]
    rejections: list[Rejection] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "protocol_id": self.protocol_id,
            "source_id": self.source_id,
            "criteria": {k: v.to_dict() for k, v in self.criteria.items()},
            "aggregate": self.aggregate,
            "safety": self.safety,
            "cost": self.cost,
            "rejections": [asdict(r) for r in self.rejections],
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RecordResult:
        return cls(
            record_id=raw["record_id"],
            protocol_id=raw["protocol_id"],
            source_id=raw["source_id"],
            criteria={
                k: CriterionTrace.from_dict(v) for k, v in raw["criteria"].items()
            },
            aggregate=raw["aggregate"],
            safety=raw["safety"],
            cost=raw["cost"],
            rejections=[Rejection(**r) for r in raw.get("rejections", [])],
            config=raw.get("config", {}),
        )
