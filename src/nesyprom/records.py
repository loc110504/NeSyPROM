"""Segmented records: the only input the pipeline sees."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Gold", "Record", "Segment"]


@dataclass(frozen=True)
class Gold:
    items: tuple[int | None, ...]  # protocol order; None = no label for the cell
    total: int | None


@dataclass(frozen=True)
class Segment:
    """One evidence unit. ``text`` is the only quotable string; ``context``
    (e.g. the interviewer question) is shown for reading but never quoted."""

    id: str
    text: str
    speaker: str = ""
    context: str = ""
    timestamp: str | None = None


@dataclass(frozen=True)
class Record:
    """A participant/user record under one protocol.

    ``gold`` maps criterion id -> level code (train/dev only; may be empty).
    ``gold_total`` is kept separately because some splits (the DAIC-WOZ test
    split) only release totals. ``gold_evidence`` maps criterion id -> segment
    ids and feeds the evidence-oracle option only.
    """

    id: str
    source_id: str
    protocol_id: str
    segments: tuple[Segment, ...]
    gold: Mapping[str, str] = field(default_factory=dict)
    gold_total: int | None = None
    gold_evidence: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def segment(self, segment_id: str) -> Segment:
        for segment in self.segments:
            if segment.id == segment_id:
                return segment
        raise KeyError(f"{self.id}: unknown segment {segment_id!r}")

    def segment_map(self) -> dict[str, Segment]:
        return {segment.id: segment for segment in self.segments}
