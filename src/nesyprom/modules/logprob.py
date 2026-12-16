"""Level distributions from the answer token's logprobs.

The draft's JSON has ``"option": <index>`` after a short reasoning field.
Options are single digits, which Llama-3 tokenises as single tokens, so the
top-k alternatives at that token position give q(y) directly — better
calibrated than verbalised percentages. When logprobs are missing (provider
without support) a verbal fallback builds q from ``plausible_options``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from nesyprom.llm.base import TokenLogprob

__all__ = ["option_distribution", "verbal_distribution"]

_KEY = re.compile(r'"option"\s*:\s*')


def option_distribution(
    logprobs: Sequence[TokenLogprob] | None, n_options: int
) -> dict[int, float] | None:
    if not logprobs:
        return None
    text = ""
    starts: list[int] = []
    for tok in logprobs:
        starts.append(len(text))
        text += tok.token
    matches = list(_KEY.finditer(text))
    if not matches:
        return None
    value_at = matches[-1].end()
    for i, tok in enumerate(logprobs):
        if starts[i] + len(tok.token) <= value_at:
            continue
        if not tok.token.strip():
            continue
        candidates = dict(tok.top)
        candidates.setdefault(tok.token, tok.logprob)
        mass: dict[int, float] = {}
        for token, lp in candidates.items():
            stripped = token.strip()
            if stripped.isdigit() and int(stripped) < n_options:
                idx = int(stripped)
                mass[idx] = mass.get(idx, 0.0) + math.exp(lp)
        total = sum(mass.values())
        if total <= 0:
            return None
        return {k: v / total for k, v in mass.items()}
    return None


def verbal_distribution(
    chosen: int, plausible: Sequence[int], n_options: int, *, chosen_mass: float = 0.6
) -> dict[int, float]:
    others = sorted({p for p in plausible if p != chosen and 0 <= p < n_options})
    if not others:
        return {chosen: 1.0}
    share = (1.0 - chosen_mass) / len(others)
    dist = {chosen: chosen_mass}
    dist.update({o: share for o in others})
    return dist
