"""M1 prompts: criterion evidence constructor and targeted recheck."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from nesyprom.prompts.common import SAFETY_AND_STYLE, speaker_word
from nesyprom.records import Segment
from nesyprom.spec import Criterion, ProtocolSpec, SourceProfile

__all__ = ["evidence_prompt", "evidence_schema", "format_segments"]


def format_segments(segments: Sequence[Segment], source: SourceProfile) -> str:
    rows = []
    for seg in segments:
        if source.question_context and seg.context:
            rows.append(f'[{seg.id}] Q: "{seg.context}" | A: "{seg.text}"')
        elif source.context_policy == "local_question" and seg.context:
            rows.append(
                f'[{seg.id}] Question (context only): "{seg.context}" | Reply: "{seg.text}"'
            )
        else:
            rows.append(f'[{seg.id}] "{seg.text}"')
    return "\n".join(rows)


def _criteria_list(criteria: Sequence[Criterion]) -> str:
    rows = []
    for c in criteria:
        look = c.description
        if c.notes:
            look += " " + c.notes
        rows.append(f"- {c.id}: {c.name}. {look}")
    return "\n".join(rows)


def evidence_schema(criteria: Sequence[Criterion], max_items: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {
                        "criterion": {
                            "type": "string",
                            "enum": [c.id for c in criteria],
                        },
                        "segment": {"type": "string"},
                        "quote": {"type": "string"},
                        "stance": {
                            "type": "string",
                            "enum": ["supports", "against", "unclear"],
                        },
                        "relevance": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                        "time_expression": {"type": "string"},
                        "temporal_scope": {
                            "type": "string",
                            "enum": ["in_window", "historical", "unclear"],
                        },
                        "frequency_phrase": {"type": "string"},
                    },
                    "required": [
                        "criterion",
                        "segment",
                        "quote",
                        "stance",
                        "relevance",
                    ],
                },
            }
        },
        "required": ["items"],
    }


def evidence_prompt(
    protocol: ProtocolSpec,
    source: SourceProfile,
    criteria: Sequence[Criterion],
    segments: Sequence[Segment],
    *,
    per_criterion: int,
    recheck: bool = False,
) -> tuple[str, str]:
    who = speaker_word(source)
    system = (
        f"You are a careful clinical research assistant. You find where the {who} "
        f"talks about their own experience related to depression screening criteria "
        f"({protocol.name}). You copy exact words; you do not rate anything. "
        + SAFETY_AND_STYLE
    )
    if source.question_context:
        quote_rule = (
            f'Quote only from the {who}\'s answer (after "A:"). The question after "Q:" '
            'is context that helps you understand short answers such as "yeah" or '
            '"not really" — never quote it.'
        )
    elif source.context_policy == "local_question":
        quote_rule = (
            f'Quote only the {who}\'s reply (after "Reply:"). The question is context '
            "only: use it to decide which criterion a short reply answers "
            '("yeah", "not really", "a lot", "fine"), and list such a reply under a '
            "criterion only if its question is about that criterion's topic. Never "
            "quote the question and never treat it as evidence."
        )
    else:
        quote_rule = (
            f"Quote only the {who}'s own words. The questions are not shown, so a "
            'short reply that does not name a topic ("yeah", "not really", "a lot", '
            '"fine", "no, I think that\'s it") cannot be linked to any criterion: '
            "skip it."
        )
    task = (
        "Look again carefully at the whole text for this one criterion, including "
        "indirect or brief mentions and statements that deny it."
        if recheck
        else "For each criterion, find the segments that are relevant to it."
    )
    days = next((c.temporal.window_days for c in criteria if c.temporal), None)
    window = f"the last {days} days" if days else "the present period"
    user = f"""Criteria:
{_criteria_list(criteria)}

Text segments (id in brackets):
{format_segments(segments, source)}

Task: {task}
- Include evidence FOR the symptom and evidence AGAINST it (for example "I sleep fine" or "no, not really").
- {quote_rule}
- "quote": copy 3 to 30 words exactly as written in that segment. Do not paraphrase or fix spelling.
- "stance": supports = suggests the symptom is there; against = suggests it is not; unclear = related but mixed.
- "relevance": high = directly about the criterion; medium = clearly related; low = a weak hint.
- "time_expression": copy any words about when or how often (e.g. "every night", "lately", "for months"); otherwise "".
- "temporal_scope": in_window = about now or {window} (present tense, "lately"), including something that started earlier and still goes on ("since college", "for months", "on and off for years"); historical = explicitly in the past and over ("used to", "back in March", "that's over now"); unclear = cannot tell.
- "frequency_phrase": the exact words inside your quote that say how often or how much (e.g. "most nights", "every day"); "" if the quote has none. It must be copied from your quote.
- Only the {who}'s own experience counts, not other people's. Skip criteria with nothing relevant.
- List a quote under a criterion only if it is about that criterion itself, not about a different symptom: the words (or, when shown, the question) must be about that criterion's topic.
- If one segment talks about both the past and now, quote the past part and the present part as separate items.
- At most {per_criterion} items per criterion; prefer the most informative ones.

Return JSON: {{"items": [{{"criterion": ..., "segment": ..., "quote": ..., "stance": ..., "relevance": ..., "time_expression": ..., "temporal_scope": ..., "frequency_phrase": ...}}]}}"""
    return system, user
