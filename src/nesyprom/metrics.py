"""Severity-band lookup used by the aggregator."""

from __future__ import annotations

from collections.abc import Sequence

from nesyprom.spec import SeverityBand

__all__ = ["band_of"]


def band_of(total: int, bands: Sequence[SeverityBand]) -> str:
    for band in bands:
        if band.lo <= total <= band.hi:
            return band.name
    raise ValueError(f"total {total} outside bands")
