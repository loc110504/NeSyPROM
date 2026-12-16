"""M0: Protocol specification and source profile (no LLM).

A protocol specification Π = (C, {Y_i}, {T_i}, anchors, A) turns an
instrument into a set of per-criterion tasks; a source profile Σ says how a
raw record is segmented, whose speech counts as evidence and how strictly the
protocol's temporal requirement can be applied to that source's labels.

Both are loaded from versioned JSON under ``configs`` so a clinician can
audit the anchors and the temporal operationalisation without reading code.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "AggregationRule",
    "Criterion",
    "Level",
    "ProtocolSpec",
    "SeverityBand",
    "SourceProfile",
    "SpecError",
    "TemporalBand",
    "TemporalRequirement",
    "load_protocol",
    "load_source_profile",
]

TemporalMode = Literal["frequency_bands", "persistence", "intensity_window"]
TemporalEnforcement = Literal["scored", "advisory", "off"]
LevelSemantics = Literal["frequency", "presence", "intensity"]


class SpecError(ValueError):
    """A protocol or source configuration is internally inconsistent."""


@dataclass(frozen=True)
class Level:
    """One response option. ``code`` is unique per criterion; ``score`` is
    the numeric value used for totals and absolute error (several codes may
    share one score)."""

    code: str
    score: int
    label: str
    anchor: str


@dataclass(frozen=True)
class TemporalBand:
    """Days (within the protocol window) compatible with one level code.

    This is an explicit *operationalisation* of verbal response options, to
    be validated by a clinician (BGA task 1) and varied in sensitivity runs.
    """

    code: str
    lo_days: float
    hi_days: float


@dataclass(frozen=True)
class TemporalRequirement:
    window_days: int
    mode: TemporalMode
    description: str
    bands: tuple[TemporalBand, ...] = ()
    min_duration_days: int | None = None
    glossary: str = ""


@dataclass(frozen=True)
class Criterion:
    id: str
    construct: str
    name: str
    description: str
    levels: tuple[Level, ...]
    temporal: TemporalRequirement | None
    label_key: str
    safety: bool = False
    scored: bool = True
    notes: str = ""

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(level.code for level in self.levels)

    def level(self, code: str) -> Level:
        for level in self.levels:
            if level.code == code:
                return level
        raise KeyError(f"{self.id}: unknown level code {code!r}")

    def score(self, code: str) -> int:
        return self.level(code).score

    def code_for_score(self, score: int) -> str:
        """First level code carrying ``score`` (used to read numeric labels)."""

        for level in self.levels:
            if level.score == score:
                return level.code
        raise KeyError(f"{self.id}: no level with score {score}")

    @property
    def absent_code(self) -> str:
        return min(self.levels, key=lambda level: level.score).code


@dataclass(frozen=True)
class SeverityBand:
    name: str
    lo: int
    hi: int


@dataclass(frozen=True)
class AggregationRule:
    """``sum``: total of scores (+ optional binary cutoff and bands).
    ``count``: at least ``min_count`` present criteria, at least
    one of which is in ``required_any`` (constructs)."""

    kind: Literal["sum", "count"]
    cutoff: int | None = None
    bands: Mapping[str, tuple[SeverityBand, ...]] = field(default_factory=dict)
    min_count: int | None = None
    required_any: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProtocolSpec:
    id: str
    name: str
    window_text: str
    level_semantics: LevelSemantics
    criteria: tuple[Criterion, ...]
    aggregation: AggregationRule
    output_name: str
    citation: str = ""

    @property
    def scored_criteria(self) -> tuple[Criterion, ...]:
        return tuple(c for c in self.criteria if c.scored)

    def criterion(self, criterion_id: str) -> Criterion:
        for criterion in self.criteria:
            if criterion.id == criterion_id:
                return criterion
        raise KeyError(f"{self.id}: unknown criterion {criterion_id!r}")


@dataclass(frozen=True)
class SourceProfile:
    """Σ: segmentation, speaker filter and what time information exists.

    ``temporal_enforcement`` records how the protocol's temporal requirement
    relates to this source's *labels*: ``scored`` (the label itself is a
    frequency, e.g. PHQ-8 self-report), ``advisory`` (time is informative but
    the label does not require it), ``off``.

    ``context_policy`` says where interviewer wording goes: ``none`` (segments
    carry none), ``local_question`` (only the evidence extractor sees the
    preceding question, as referent-only context) or ``full_qa`` (every prompt
    shows it; ``question_context``). Left out, it follows ``question_context``.
    """

    id: str
    segment_unit: Literal["turn", "sentence"]
    evidence_speakers: tuple[str, ...]
    question_context: bool
    time_info: Literal["none", "post_timestamps"]
    temporal_enforcement: TemporalEnforcement
    source_kind: Literal["clinical_interview", "social_media", "synthetic_interview"]
    chunk_tokens: int
    rating_guidance: str = ""
    description: str = ""
    context_policy: str = ""

    def __post_init__(self) -> None:
        policy = self.context_policy or ("full_qa" if self.question_context else "none")
        if policy not in ("none", "local_question", "full_qa"):
            raise SpecError(f"{self.id}: unknown context_policy {policy!r}")
        if (policy == "full_qa") != self.question_context:
            raise SpecError(
                f"{self.id}: context_policy {policy!r} contradicts "
                f"question_context={self.question_context} (full_qa <=> true)"
            )
        object.__setattr__(self, "context_policy", policy)


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise SpecError(f"{where}: missing required key {key!r}")
    return mapping[key]


def _parse_temporal(
    raw: Mapping[str, Any] | None, where: str
) -> TemporalRequirement | None:
    if raw is None:
        return None
    bands = tuple(
        TemporalBand(
            code=str(b["code"]), lo_days=float(b["lo"]), hi_days=float(b["hi"])
        )
        for b in raw.get("bands", [])
    )
    mode = _require(raw, "mode", where)
    if mode not in ("frequency_bands", "persistence", "intensity_window"):
        raise SpecError(f"{where}: bad temporal mode {mode!r}")
    requirement = TemporalRequirement(
        window_days=int(_require(raw, "window_days", where)),
        mode=mode,
        description=str(raw.get("description", "")),
        glossary=str(raw.get("glossary", "")),
        bands=bands,
        min_duration_days=(
            int(raw["min_duration_days"])
            if raw.get("min_duration_days") is not None
            else None
        ),
    )
    if mode == "frequency_bands" and not bands:
        raise SpecError(f"{where}: frequency_bands mode needs bands")
    for band in bands:
        if band.lo_days > band.hi_days or band.hi_days > requirement.window_days:
            raise SpecError(f"{where}: band {band} outside window")
    return requirement


def _parse_criterion(
    raw: Mapping[str, Any],
    shared_levels: Sequence[Mapping[str, Any]] | None,
    shared_temporal: Mapping[str, Any] | None,
    where: str,
) -> Criterion:
    cid = str(_require(raw, "id", where))
    where = f"{where}.{cid}"
    level_rows = raw.get("levels", shared_levels)
    if not level_rows:
        raise SpecError(f"{where}: no levels")
    levels = tuple(
        Level(
            code=str(row["code"]),
            score=int(row["score"]),
            label=str(row["label"]),
            anchor=str(row.get("anchor", row["label"])),
        )
        for row in level_rows
    )
    codes = [level.code for level in levels]
    if len(set(codes)) != len(codes):
        raise SpecError(f"{where}: duplicate level codes")
    temporal_raw = raw.get("temporal", shared_temporal)
    temporal = _parse_temporal(temporal_raw, where)
    if temporal is not None:
        unknown = {b.code for b in temporal.bands} - set(codes)
        if unknown:
            raise SpecError(f"{where}: temporal bands for unknown codes {unknown}")
    return Criterion(
        id=cid,
        construct=str(_require(raw, "construct", where)),
        name=str(_require(raw, "name", where)),
        description=str(_require(raw, "description", where)),
        levels=levels,
        temporal=temporal,
        label_key=str(raw.get("label_key", cid)),
        safety=bool(raw.get("safety", False)),
        scored=bool(raw.get("scored", True)),
        notes=str(raw.get("notes", "")),
    )


def protocol_from_dict(raw: Mapping[str, Any]) -> ProtocolSpec:
    pid = str(_require(raw, "id", "protocol"))
    shared_levels = raw.get("levels")
    shared_temporal = raw.get("temporal")
    criteria = tuple(
        _parse_criterion(c, shared_levels, shared_temporal, pid)
        for c in _require(raw, "criteria", pid)
    )
    ids = [c.id for c in criteria]
    if len(set(ids)) != len(ids):
        raise SpecError(f"{pid}: duplicate criterion ids")
    agg_raw = _require(raw, "aggregation", pid)
    bands = {
        name: tuple(
            SeverityBand(str(b["name"]), int(b["lo"]), int(b["hi"])) for b in rows
        )
        for name, rows in agg_raw.get("bands", {}).items()
    }
    aggregation = AggregationRule(
        kind=agg_raw["kind"],
        cutoff=agg_raw.get("cutoff"),
        bands=bands,
        min_count=agg_raw.get("min_count"),
        required_any=tuple(agg_raw.get("required_any", ())),
    )
    if aggregation.kind == "count" and aggregation.min_count is None:
        raise SpecError(f"{pid}: count aggregation needs min_count")
    constructs = {c.construct for c in criteria}
    missing = set(aggregation.required_any) - constructs
    if missing:
        raise SpecError(f"{pid}: required_any constructs not in protocol: {missing}")
    return ProtocolSpec(
        id=pid,
        name=str(_require(raw, "name", pid)),
        window_text=str(_require(raw, "window_text", pid)),
        level_semantics=raw["level_semantics"],
        criteria=criteria,
        aggregation=aggregation,
        output_name=str(raw.get("output_name", "criterion-level screening estimate")),
        citation=str(raw.get("citation", "")),
    )


def source_from_dict(raw: Mapping[str, Any]) -> SourceProfile:
    sid = str(_require(raw, "id", "source"))
    return SourceProfile(
        id=sid,
        segment_unit=raw["segment_unit"],
        evidence_speakers=tuple(raw.get("evidence_speakers", ())),
        question_context=bool(raw.get("question_context", False)),
        time_info=raw.get("time_info", "none"),
        temporal_enforcement=raw["temporal_enforcement"],
        source_kind=raw["source_kind"],
        chunk_tokens=int(raw.get("chunk_tokens", 7000)),
        rating_guidance=str(raw.get("rating_guidance", "")),
        description=str(raw.get("description", "")),
        context_policy=str(raw.get("context_policy", "")),
    )


def _config_root() -> Path:
    return Path(__file__).resolve().parents[2] / "configs"


def load_protocol(name_or_path: str | Path) -> ProtocolSpec:
    path = Path(name_or_path)
    if not path.suffix:
        path = _config_root() / "protocols" / f"{name_or_path}.json"
    return protocol_from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_source_profile(name_or_path: str | Path) -> SourceProfile:
    path = Path(name_or_path)
    if not path.suffix:
        path = _config_root() / "sources" / f"{name_or_path}.json"
    return source_from_dict(json.loads(path.read_text(encoding="utf-8")))
