"""Deterministic quote verifier (part of M1). It never edits a quote.

A proposed evidence item is accepted only if its quote occurs verbatim —
after case/whitespace/punctuation normalisation — in the *evidence text* of
a segment spoken by an evidence speaker. Interviewer context is never
quotable. Allowed repairs, all logged:

- the quote is found in a different evidence segment than claimed → the
  segment id is corrected (the quote itself is untouched);
- ``...`` elisions: every piece must occur, in order, in one segment;
- empty quote on a short segment (<= ``whole_segment_max_words``) → the
  whole segment becomes the quote.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from nesyprom.records import Segment

__all__ = ["QuoteCheck", "normalize", "verify_quote"]

_PUNCT = re.compile(r"[^\w\s']+", re.UNICODE)
_SPACE = re.compile(r"\s+")
_ELISION = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\])\s*")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = re.sub(r"<[^>]{1,30}>", " ", text)  # DAIC-WOZ tags like <laughter>
    text = _PUNCT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


@dataclass(frozen=True)
class QuoteCheck:
    ok: bool
    segment_id: str
    quote: str
    reason: str  # "exact" | "relocated" | "elided" | "whole_segment" | failure


def _contains_in_order(haystack: str, pieces: Sequence[str]) -> bool:
    pos = 0
    padded = f" {haystack} "
    for piece in pieces:
        idx = padded.find(f" {piece} ", pos)
        if idx < 0:
            return False
        pos = idx + len(piece) + 1
    return True


def _pieces(quote: str) -> list[str]:
    return [p for p in (normalize(x) for x in _ELISION.split(quote)) if p]


def verify_quote(
    quote: str,
    claimed_segment_id: str,
    segments: Sequence[Segment],
    *,
    whole_segment_max_words: int = 30,
) -> QuoteCheck:
    by_id = {s.id: s for s in segments}
    pieces = _pieces(quote)
    if not pieces:
        seg = by_id.get(claimed_segment_id)
        if (
            seg is not None
            and 0 < len(normalize(seg.text).split()) <= whole_segment_max_words
        ):
            return QuoteCheck(True, seg.id, seg.text, "whole_segment")
        return QuoteCheck(False, claimed_segment_id, quote, "empty_quote")
    elided = len(pieces) > 1
    claimed = by_id.get(claimed_segment_id)
    if claimed is not None and _contains_in_order(normalize(claimed.text), pieces):
        return QuoteCheck(True, claimed.id, quote, "elided" if elided else "exact")
    hits = [s for s in segments if _contains_in_order(normalize(s.text), pieces)]
    if len(hits) == 1:
        return QuoteCheck(True, hits[0].id, quote, "relocated")
    if len(hits) > 1:
        # Ambiguous relocation: keep the occurrence nearest the claimed id.
        order = [s.id for s in segments]
        anchor = order.index(claimed_segment_id) if claimed_segment_id in order else 0
        best = min(hits, key=lambda s: abs(order.index(s.id) - anchor))
        return QuoteCheck(True, best.id, quote, "relocated")
    return QuoteCheck(False, claimed_segment_id, quote, "not_verbatim")
