"""Helper for test_v3_evidence: run the pipeline on a synthetic interview with a
deterministic scripted LLM and return the cache key of every request."""

from __future__ import annotations

from typing import Any

from nesyprom import records
from nesyprom.llm import LLMRequest
from nesyprom.pipeline import MindPipeline, PipelineConfig
from nesyprom.records import Record
from nesyprom.spec import load_protocol

from .fakes import FakeLLM, caller_for, source_profile
from .golden_common import load_interviews

PHQ = load_protocol("phq8")
_CRITERIA = [c.id for c in PHQ.criteria]
_STANCE = ("supports", "against", "supports", "unclear")
_RELEVANCE = ("high", "medium", "high", "low")


def probe_record(index: int = 0) -> Record:
    return load_interviews(records, "phq8")[index]


def scripted_evidence(record: Record) -> list[dict[str, str]]:
    """Deterministic proposals taken from the record's own segments, so every
    quote verifies; criteria and stances rotate to reach every module."""

    items = []
    for i, seg in enumerate(record.segments):
        words = seg.text.split()
        items.append(
            {
                "criterion": _CRITERIA[i % len(_CRITERIA)],
                "segment": seg.id,
                "quote": " ".join(words[:6]),
                "stance": _STANCE[i % len(_STANCE)],
                "relevance": _RELEVANCE[i % len(_RELEVANCE)],
                "time_expression": "",
            }
        )
    return items


def capture(
    source: str, record: Record | None = None, **options: Any
) -> tuple[list[LLMRequest], FakeLLM]:
    record = record or probe_record()
    fake = FakeLLM(evidence_items=scripted_evidence(record))
    fake.recheck_items = scripted_evidence(record)[-3:]
    caller, client = caller_for(fake)
    config = PipelineConfig(routing_mode="direct", **options)
    MindPipeline(caller, PHQ, source_profile(source), config).run(record)
    return list(client.requests), fake  # type: ignore[attr-defined]


def keys(requests: list[LLMRequest]) -> list[str]:
    return [r.cache_key("v3-capture") for r in requests]
