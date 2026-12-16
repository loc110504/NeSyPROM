"""M2 prompt: blind draft assessor and ambiguity profiler."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from nesyprom.prompts.common import (
    SAFETY_AND_STYLE,
    criterion_block,
    evidence_block,
    options_block,
    speaker_word,
)
from nesyprom.records import Segment
from nesyprom.spec import Criterion, ProtocolSpec, SourceProfile
from nesyprom.trace import EvidenceItem

__all__ = ["FLAG_HELP", "draft_prompt", "draft_schema", "reading_defaults"]

FLAG_HELP = {
    "implicit": "the symptom is only implied or described indirectly, not stated",
    "hedging": "the report is hedged, minimised or understated (e.g. 'I guess', 'a bit', 'not that bad', 'just stress')",
    "conflict": "some evidence points toward the symptom and some away from it",
    "unclear_window": "it is unclear whether this happened within the time window",
    "unclear_frequency": "it is unclear how often or how much it happens",
}


def reading_defaults(protocol: ProtocolSpec) -> str:
    common = [
        "Hedged or minimised reports still count as the symptom being there, usually at a milder option; they are not denials.",
        "An explicit denial counts against the symptom unless other evidence describes it.",
        "Do not raise the rating for dramatic wording alone.",
        "A frequency stated in the quotes outweighs speculative readings of tone or cause.",
        "Rate this criterion only from evidence about it: another symptom is not evidence for it (poor sleep alone does not show tiredness; low mood alone does not show guilt or poor focus).",
    ]
    if protocol.level_semantics == "frequency":
        common.insert(
            1,
            "If the symptom is clearly present but how often is not said, do not choose the lowest option just because frequency is missing.",
        )
    elif protocol.level_semantics == "intensity":
        common.insert(
            1,
            "Match the intensity described to the closest option; if the symptom is mentioned but its intensity is unclear, a mild option fits better than none.",
        )
    else:
        common.insert(
            1,
            "A brief or indirect mention counts as present when it is clearly about the writer's own experience.",
        )
    return "\n".join(f"- {line}" for line in common)


def active_flag_types(has_temporal: bool) -> tuple[str, ...]:
    base = ("implicit", "hedging", "conflict")
    return base + (("unclear_window", "unclear_frequency") if has_temporal else ())


def draft_schema(criterion: Criterion, flag_types: Sequence[str]) -> dict[str, Any]:
    indices = list(range(len(criterion.levels)))
    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "option": {"type": "integer", "enum": indices},
            "plausible_options": {
                "type": "array",
                "items": {"type": "integer", "enum": indices},
                "maxItems": len(indices),
            },
            "flags": {
                "type": "array",
                "maxItems": 6,
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": list(flag_types)},
                        "evidence": {"type": "string"},
                    },
                    "required": ["type", "evidence"],
                },
            },
        },
        "required": ["reasoning", "option", "plausible_options", "flags"],
    }


def draft_prompt(
    protocol: ProtocolSpec,
    source: SourceProfile,
    criterion: Criterion,
    evidence: Sequence[EvidenceItem],
    *,
    has_temporal: bool,
    draft_input: str = "evidence",
    segments: Sequence[Segment] = (),
    interviewer_turns: Sequence[str] = (),
) -> tuple[str, str]:
    """``draft_input`` picks what the scorer reads: ``evidence``
    (v2: the verified quotes), ``transcript_index`` (every ``segments`` turn plus
    the segment ids of this criterion's evidence) or ``questions_only`` (the
    ``interviewer_turns``; negative control, no participant text, no evidence)."""

    who = speaker_word(source)
    flag_types = active_flag_types(has_temporal)
    flag_lines = "\n".join(f"- {t}: {FLAG_HELP[t]}" for t in flag_types)
    basis = {
        "evidence": f"verified quotes of the {who}",
        "transcript_index": f"the {who}'s interview turns",
        "questions_only": (
            f"the interviewer's questions alone (the {who}'s own answers are not "
            "shown, so give your best estimate)"
        ),
    }[draft_input]
    system = (
        "You are an experienced clinician rating one item of a depression screening "
        f"instrument from {basis}. " + SAFETY_AND_STYLE
    )
    if draft_input == "transcript_index":
        turns = "\n".join(f'[{s.id}] "{s.text}"' for s in segments)
        index = ", ".join(f"{e.id} = {e.segment_id}" for e in evidence) or "(none)"
        shown = (
            f"Interview turns of the {who} (id in brackets):\n{turns}\n\n"
            f"Turns the evidence step linked to this criterion: {index}"
        )
    elif draft_input == "questions_only":
        rows = "\n".join(
            f'[q{i:03d}] "{t}"' for i, t in enumerate(interviewer_turns, 1)
        )
        shown = f"Interviewer questions (the {who}'s answers are not shown):\n{rows}"
    else:
        shown = (
            "Evidence (verified quotes):\n"
            f"{evidence_block(evidence, show_context=source.question_context)}"
        )
    user = f"""{criterion_block(protocol, criterion)}

Options:
{options_block(criterion)}

How to rate: {source.rating_guidance}

{shown}

Reading defaults:
{reading_defaults(protocol)}

Return JSON:
- "reasoning": at most 40 words on what the evidence shows.
- "option": the index of the single best option.
- "plausible_options": every option index a careful clinician could still defend (include "option").
- "flags": the ambiguity types that apply, each with the evidence id that shows it (use [] if none):
{flag_lines}"""
    return system, user
