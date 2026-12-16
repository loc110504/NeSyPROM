"""Read channels for the joint model: the LLM's read of each criterion from one
source (here the evidence-stage draft read, channel ``L``), joined
across sources by participant id and criterion id.

A channel is ``{participant id: {criterion id: ChannelRead}}``. Adding one is a
single call, e.g. ``channels["L"] = trace_channel(observations)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from nesyprom.analysis.obs import ParticipantObs
from nesyprom.fusion.joint import ChannelRead, JointParticipant
from nesyprom.records import Gold

__all__ = [
    "ChannelSource",
    "join_channels",
    "trace_channel",
]

ChannelSource = Mapping[str, Mapping[str, ChannelRead]]


def trace_channel(parts: Sequence[ParticipantObs]) -> dict[str, dict[str, ChannelRead]]:
    """Draft reads of a traced run (``None`` where the draft was skipped), with
    each item's evidence stratum and compatible levels."""

    return {
        p.pid: {
            i.criterion: ChannelRead(i.read, i.stratum, i.compatible or None)
            for i in p.items
        }
        for p in parts
    }


def join_channels(
    criteria: Sequence[str],
    golds: Mapping[str, Gold],
    channels: Mapping[str, ChannelSource],
    *,
    absence: Mapping[str, Sequence[bool]] | None = None,
) -> tuple[list[JointParticipant], list[str]]:
    """Inner join on participant id; criteria are matched by id and ordered as
    ``criteria``. A criterion a channel never read is an absent read. ``absence``
    (participant id -> one flag per criterion) is one more source: the evidence
    stage's absence flags, attached to every joined participant. Returns the
    joined participants (sorted by id) and the ids dropped because some source
    lacks them."""

    if not channels:
        raise ValueError("no channels to join")
    known = set(criteria)
    for name, source in channels.items():
        for pid, reads in source.items():
            stray = set(reads) - known
            if stray:
                raise ValueError(f"{name}/{pid}: unknown criteria {sorted(stray)}")
    everyone = [set(source) for source in channels.values()]
    if absence is not None:
        for pid, flags in absence.items():
            if len(flags) != len(criteria):
                raise ValueError(f"absence/{pid}: {len(flags)} flags")
        everyone.append(set(absence))
    common = set.intersection(*everyone)
    dropped = sorted(set.union(*everyone) - common)
    out = []
    for pid in sorted(common):
        gold = golds.get(pid)
        out.append(
            JointParticipant(
                pid,
                {
                    name: tuple(source[pid].get(c, ChannelRead(None)) for c in criteria)
                    for name, source in channels.items()
                },
                gold.items if gold else None,
                gold.total if gold else None,
                tuple(absence[pid]) if absence is not None else None,
            )
        )
    return out, dropped
