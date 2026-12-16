"""Grounded temporal rules (no LLM).

Day numbers enter the pipeline only through a rule parser over text the
participant actually said:

- :func:`parse_day_range`: an explicit count or arithmetic ("three nights a
  week", "five workdays a week", "every night except one or two") as a range of
  days within the protocol window, only where the wording is unambiguous.

:func:`band_levels` maps such a range to the levels whose frequency band it
meets; :func:`grounded_phrase` keeps a phrase only when a quote contains it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from nesyprom.modules.verifier import normalize
from nesyprom.spec import Criterion

__all__ = ["band_levels", "grounded_phrase", "parse_day_range"]

_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fourteen": 14,
}
_NUM = r"(?:\d+|" + "|".join(_WORDS) + r")"
# Quantity before a time unit; "couple"/"few"/"several" are fixed readings
# (2, 3, 3), a bare "a"/"an" is one.
_QTY = (
    r"(?:\d+(?:\.\d+)?|"
    + "|".join(_WORDS)
    + r"|a couple of|couple of|a couple|a few|few|several|an?)"
)


_RANGE_DASH = re.compile(rf"\b({_NUM})\s*[-–—]\s*({_NUM})\b")


def _norm(text: str) -> str:
    # The verifier's normalisation drops hyphens, which would turn "2-3 nights"
    # into "2 3 nights"; make numeric ranges explicit first.
    return normalize(_RANGE_DASH.sub(r"\1 to \2", text))


def _quantity(raw: str) -> float:
    raw = raw.strip()
    if raw in _WORDS:
        return float(_WORDS[raw])
    if raw in ("a", "an"):
        return 1.0
    if "couple" in raw:
        return 2.0
    if raw in ("few", "a few", "several"):
        return 3.0
    return float(raw)


_COUNT_UNIT = (
    r"(?:times?|nights?|days?|mornings?|afternoons?|evenings?|workdays?|"
    r"work\s+days?|weekdays?|weeknights?|occasions?|episodes?)"
)
_SMALL = rf"(?:once|twice|{_NUM})"
_WEEKLY = re.compile(
    rf"\b(?P<a>{_SMALL})(?:\s+(?:or|to)\s+(?P<b>{_SMALL}))?"
    rf"(?:\s+{_COUNT_UNIT})?\s+(?:a|per|each|every)\s+week\b"
)
_OUT_OF = re.compile(
    rf"\b(?P<n>{_NUM})(?:\s+{_COUNT_UNIT})?\s+out\s+of\s+(?:the\s+)?"
    rf"(?:(?:last|past)\s+)?(?P<m>7|14|seven|fourteen)\b"
)
_EXCEPT = re.compile(
    rf"\bevery\s+(?:single\s+)?(?:night|day|morning|afternoon|evening)\s+except\s+"
    rf"(?:for\s+)?(?:the\s+)?(?:odd\s+)?(?P<a>{_NUM})(?:\s+or\s+(?P<b>{_NUM}))?"
    rf"(?:\s+{_COUNT_UNIT})?(?P<wk>\s+(?:a|per|each)\s+week)?\b"
)


def _count(raw: str) -> float:
    return {"once": 1.0, "twice": 2.0}.get(raw) or _quantity(raw)


def parse_day_range(text: str, window_days: int = 14) -> tuple[float, float] | None:
    """Explicit count or arithmetic in ``text`` as (lo, hi) days of the window.

    Recognised: "N <unit> a week" (also "once or twice a week", "two or three
    nights a week": N weekly occasions of 1-7, scaled to the window),
    "N out of 7|14 <unit>", and "every <unit> except N [or M] [a week]". Counts
    in a stretch shorter than the window ("three nights last week") and vague
    quantifiers are left to the interpreter's frequency class, never guessed."""

    norm = _norm(text)
    scale = window_days / 7.0
    if m := _OUT_OF.search(norm):
        n, total = _count(m["n"]), _count(m["m"])
        if 0 < n <= total:
            days = n * window_days / total
            return days, days
    if m := _EXCEPT.search(norm):
        lo = _count(m["a"])
        hi = _count(m["b"]) if m["b"] else lo
        step = scale if m["wk"] else 1.0
        if 0 <= lo <= hi and hi * step < window_days:
            return window_days - hi * step, window_days - lo * step
    if m := _WEEKLY.search(norm):
        lo = _count(m["a"])
        hi = _count(m["b"]) if m["b"] else lo
        if 1 <= lo <= hi <= 7:
            return lo * scale, hi * scale
    return None


def grounded_phrase(phrase: str, quotes: Sequence[str]) -> str:
    """``phrase`` if it occurs (whole words, verifier normalisation) in one of
    ``quotes``, else "" -- an ungrounded phrase is dropped, never repaired."""

    norm = normalize(phrase)
    if norm and any(f" {norm} " in f" {normalize(q)} " for q in quotes):
        return phrase.strip()
    return ""


def band_levels(criterion: Criterion, lo: float, hi: float) -> tuple[str, ...]:
    """Level codes whose day band meets the closed range [lo, hi]; every code
    when the criterion has no frequency bands or the range meets none."""

    req = criterion.temporal
    if req is None or not req.bands:
        return criterion.codes
    lo, hi = sorted((max(0.0, lo), min(float(req.window_days), hi)))
    hit = {b.code for b in req.bands if b.lo_days <= hi and b.hi_days >= lo}
    if not hit:
        return criterion.codes
    uncovered = {c for c in criterion.codes if c not in {b.code for b in req.bands}}
    return tuple(c for c in criterion.codes if c in hit or c in uncovered)
