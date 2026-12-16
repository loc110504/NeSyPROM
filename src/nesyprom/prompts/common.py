"""Shared prompt fragments.

Design rules:

- zero-shot, one short reasoning field *before* the answer field;
- flat JSON schemas with enums; options addressed by a single-digit index so
  the answer token's logprobs give a level distribution;
- per-criterion "counts / weak evidence" notes instead of hard rules;
- soft reading defaults (hedged = present at a low level; present but
  frequency unknown != absent) rather than strict prohibitions;
"""

from __future__ import annotations

from collections.abc import Sequence

from nesyprom.spec import Criterion, ProtocolSpec, SourceProfile
from nesyprom.trace import EvidenceItem

__all__ = [
    "SAFETY_AND_STYLE",
    "criterion_block",
    "evidence_block",
    "options_block",
    "speaker_word",
]

SAFETY_AND_STYLE = (
    "This is research screening support, not diagnosis. Be fair and literal: "
    "never claim the person is lying or hiding something, and never add symptoms "
    "that the evidence does not mention."
)


def speaker_word(source: SourceProfile) -> str:
    return {
        "clinical_interview": "participant",
        "synthetic_interview": "person",
        "social_media": "writer",
    }[source.source_kind]


def criterion_block(protocol: ProtocolSpec, criterion: Criterion) -> str:
    lines = [
        f"Instrument: {protocol.name} ({protocol.window_text}).",
        f"Criterion: {criterion.name}",
        f"Meaning: {criterion.description}",
    ]
    if criterion.notes:
        lines.append(f"Notes: {criterion.notes}")
    return "\n".join(lines)


def options_block(criterion: Criterion, allowed: Sequence[str] | None = None) -> str:
    """Options by index. ``allowed`` restricts (and keeps original indices)."""

    rows = []
    for index, level in enumerate(criterion.levels):
        if allowed is not None and level.code not in allowed:
            continue
        name = level.label if level.label != level.code else f"option {level.code}"
        rows.append(f"[{index}] {name}: {level.anchor}")
    return "\n".join(rows)


def evidence_block(items: Sequence[EvidenceItem], *, show_context: bool) -> str:
    if not items:
        return "(no evidence found)"
    rows = []
    for item in items:
        parts = [f"[{item.id}]"]
        if show_context and item.context:
            parts.append(f'(asked: "{item.context}")')
        if item.gloss:
            parts.append(f"({item.gloss})")
        parts.append(f'"{item.quote}"')
        if item.stance == "against":
            parts.append("(speaks against the symptom)")
        if item.time_expression:
            parts.append(f"(time: {item.time_expression})")
        rows.append(" ".join(parts))
    return "\n".join(rows)
