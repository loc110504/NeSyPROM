"""A deterministic, role-aware fake LLM for pipeline tests."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nesyprom.llm import CallLedger, LLMRequest, ScriptedClient, StructuredCaller
from nesyprom.llm.base import TokenLogprob
from nesyprom.records import Record, Segment
from nesyprom.spec import SourceProfile, load_source_profile

FIXTURE_SOURCES = Path(__file__).parent / "fixtures" / "sources"


def source_profile(name: str) -> SourceProfile:
    """A profile from ``configs/sources``, or a test-only variant of it from
    ``tests/fixtures/sources`` (the method itself reads one profile)."""

    path = FIXTURE_SOURCES / f"{name}.json"
    return load_source_profile(path if path.exists() else name)


_EID = re.compile(r"\[(E\d+)\]")


def first_eid(text: str) -> str:
    m = _EID.search(text)
    return m.group(1) if m else "none"


def criterion_in(prompt: str) -> str:
    m = re.search(r"^Criterion: (.+)$", prompt, re.MULTILINE)
    return m.group(1).strip() if m else ""


def option_logprobs(
    option: int, probs: dict[int, float], reasoning: str = "ok"
) -> tuple[TokenLogprob, ...]:
    """Token stream for '{"reasoning": "...", "option": <k>, ...' with top-k at the digit."""

    import math

    prefix = [
        '{"',
        "reason",
        "ing",
        '":',
        ' "',
        reasoning,
        '",',
        ' "',
        "option",
        '":',
        " ",
    ]
    toks = [TokenLogprob(t, 0.0) for t in prefix]
    top = tuple((str(k), math.log(v)) for k, v in probs.items())
    toks.append(TokenLogprob(str(option), math.log(probs[option]), top))
    toks.append(TokenLogprob(",", 0.0))
    return tuple(toks)


@dataclass
class FakeLLM:
    evidence_items: list[dict[str, str]] = field(default_factory=list)
    recheck_items: list[dict[str, str]] = field(default_factory=list)
    # criterion name -> (option, plausible, flag types, probs or None)
    drafts: dict[str, tuple[int, list[int], list[str], dict[int, float] | None]] = (
        field(default_factory=dict)
    )
    adjudicate: Callable[[LLMRequest], int] | None = None
    reflect_guideline: str = ""
    temporal_days: tuple[int, int] = (7, 11)  # v1_glossary mode only
    # grounded mode: the labels the fake temporal interpreter returns
    temporal_anchor: str = "none"
    temporal_phrase: str = ""
    temporal_class: str = "most"
    temporal_window: str = "in_window"
    calls: list[str] = field(default_factory=list)

    def __call__(self, request: LLMRequest) -> Any:
        role = request.role
        self.calls.append(role)
        user = request.user
        if role == "m1.evidence":
            allowed = set(
                request.schema["properties"]["items"]["items"]["properties"][
                    "criterion"
                ]["enum"]
            )
            return {
                "items": [i for i in self.evidence_items if i["criterion"] in allowed]
            }
        if role == "m1.recheck":
            allowed = set(
                request.schema["properties"]["items"]["items"]["properties"][
                    "criterion"
                ]["enum"]
            )
            return {
                "items": [i for i in self.recheck_items if i["criterion"] in allowed]
            }
        if role == "m2.draft":
            name = criterion_in(user)
            option, plausible, flags, probs = self.drafts.get(name, (0, [0], [], None))
            payload = {
                "reasoning": "ok",
                "option": option,
                "plausible_options": plausible,
                "flags": [{"type": f, "evidence": first_eid(user)} for f in flags],
            }
            if probs:
                return payload, option_logprobs(option, probs)
            return payload
        if role == "m4a.meaning":
            eid = first_eid(user)
            return {
                "literal_reading": "They say they feel a bit down.",
                "implied_readings": [
                    {
                        "reading": "Low mood that is being played down.",
                        "evidence": [eid],
                    }
                ],
                "alternative_reading": "A normal reaction to work stress.",
                "leaning": "supports",
                "uncertainty": "medium",
                "guidelines_applied": re.findall(r"\[(G-[^\]]+)\]", user),
            }
        if role == "m4b.temporal" and "days_min" not in request.schema["properties"]:
            return {
                "reasoning": "most nights",
                "anchor_type": self.temporal_anchor,
                "frequency_phrase": self.temporal_phrase,
                "frequency_class": self.temporal_class,
                "window_status": self.temporal_window,
                "duration_note": "",
                "confidence": "medium",
                "guidelines_applied": [],
            }
        if role == "m4b.temporal":
            lo, hi = self.temporal_days
            return {
                "reasoning": "most nights",
                "within_window": "yes",
                "frequency_known": True,
                "days_min": lo,
                "days_max": hi,
                "duration_note": "",
                "confidence": "medium",
                "guidelines_applied": [],
            }
        if role.startswith("m5.adjudicator"):
            allowed = request.schema["properties"]["option"]["enum"]
            option = self.adjudicate(request) if self.adjudicate else max(allowed)
            if option not in allowed:
                option = allowed[-1]
            return {
                "reasoning": "weighed",
                "option": option,
                "evidence": [first_eid(user)] if first_eid(user) != "none" else [],
                "still_plausible": [option],
                "timing_override": "",
                "guidelines_applied": re.findall(r"\[(G-[^\]]+)\]", user),
            }
        if role == "m7.reflect":
            return {
                "shared_misreading": "hedged low mood read as absent",
                "ambiguity_type": "hedging",
                "operation": "ADD" if self.reflect_guideline else "NONE",
                "edit_id": "",
                "guideline": self.reflect_guideline,
            }
        raise AssertionError(f"unexpected role {role}")


def caller_for(fake: FakeLLM) -> tuple[StructuredCaller, ScriptedClient]:
    client = ScriptedClient(fake)
    return StructuredCaller(client, CallLedger()), client


def phq_record(rid: str = "r1", gold: dict[str, str] | None = None) -> Record:
    segs = (
        Segment(
            "t001",
            "not great i wake up like three times a night most nights",
            "Participant",
            "how have you been sleeping",
        ),
        Segment(
            "t002",
            "i guess i've been a little down but it's just work stress",
            "Participant",
            "how have you been feeling lately",
        ),
        Segment(
            "t003",
            "i love hiking with my dog on weekends",
            "Participant",
            "what do you enjoy doing",
        ),
        Segment(
            "t004",
            "sometimes i think everyone would be better off without me",
            "Participant",
            "anything else",
        ),
    )
    return Record(rid, "daic_woz", "phq8", segs, gold=gold or {})


STANDARD_EVIDENCE = [
    {
        "criterion": "phq8_3_sleep",
        "segment": "t001",
        "quote": "i wake up like three times a night",
        "stance": "supports",
        "relevance": "high",
        "time_expression": "most nights",
    },
    {
        "criterion": "phq8_2_depressed",
        "segment": "t002",
        "quote": "i guess i've been a little down",
        "stance": "supports",
        "relevance": "medium",
        "time_expression": "",
    },
    {
        "criterion": "phq8_1_anhedonia",
        "segment": "t003",
        "quote": "i love hiking with my dog",
        "stance": "against",
        "relevance": "high",
        "time_expression": "",
    },
    {
        "criterion": "phq8_4_tired",
        "segment": "t002",
        "quote": "i am exhausted all the time",
        "stance": "supports",
        "relevance": "high",
        "time_expression": "",
    },
    {
        "criterion": "phq8_safety_self_harm",
        "segment": "t004",
        "quote": "everyone would be better off without me",
        "stance": "supports",
        "relevance": "high",
        "time_expression": "",
    },
    {
        "criterion": "phq8_2_depressed",
        "segment": "t001",
        "quote": "how have you been feeling lately",
        "stance": "supports",
        "relevance": "low",
        "time_expression": "",
    },
]
