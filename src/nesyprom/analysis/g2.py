"""The fitted NeSyPROM estimator: building the joint-model inputs from traces and
the final artifact that stores the fitted joint model (JPI).

A *candidate set* is one evidence context plus a non-empty set of read channels
(``L``: the draft reads of the ``local_question`` evidence context, the set
NeSyPROM uses).
Absence flags always come from the evidence stage of the context (state ABSENT
or OUT_OF_WINDOW), so a channel that reads every item still sees which items the
evidence stage found nothing for. Everything here works on numbers and category
names only.

Artifact ``amber_v3_final/v1`` (:func:`final_artifact`)::

    {"schema": "amber_v3_final/v1",
     "estimator": "joint",
     "set": {"name", "context", "channels", "evidence_channel", "absence_source",
             "channel_sources": {channel: run it is read from}},
     "needs": [traces the estimator reads: the channels and the evidence channel
               of the context (absence flags)],
     "items": "joint",
     "criteria": [criterion ids, protocol order],
     "model": amber_joint/v1,
     "verdict": {...}, "fit": {...}}
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nesyprom.analysis.channels import join_channels, trace_channel
from nesyprom.analysis.obs import ParticipantObs
from nesyprom.fusion.joint import JointModel, JointParticipant
from nesyprom.fusion.model import Fused
from nesyprom.modules.identifiability import IMPUTE_STATES
from nesyprom.records import Gold

__all__ = [
    "EVIDENCE_CHANNEL",
    "CandidateSet",
    "FinalEstimator",
    "build_people",
    "final_artifact",
    "stage_absence",
]

EVIDENCE_CHANNEL = {"local_question": "L"}
CONTEXT_RUN = {"local_question": "v3_localq_evidence"}
CHANNEL_SOURCE = {"L": "v3_localq_evidence draft reads"}
FINAL_SCHEMA = "amber_v3_final/v1"
ESTIMATORS = ("joint",)


@dataclass(frozen=True)
class CandidateSet:
    """An evidence context and the read channels of one candidate set."""

    context: str
    channels: tuple[str, ...]

    @property
    def name(self) -> str:
        return "+".join(self.channels)

    @property
    def evidence_channel(self) -> str:
        return EVIDENCE_CHANNEL[self.context]


# ------------------------------------------------------------------ inputs


def stage_absence(parts: Sequence[ParticipantObs]) -> dict[str, tuple[bool, ...]]:
    """Per participant and criterion: the evidence stage found nothing (state
    ABSENT or OUT_OF_WINDOW)."""

    return {p.pid: tuple(i.state in IMPUTE_STATES for i in p.items) for p in parts}


def build_people(
    criteria: Sequence[str],
    golds: Mapping[str, Gold],
    cset: CandidateSet,
    obs: Mapping[str, Sequence[ParticipantObs]],
) -> tuple[list[JointParticipant], list[str]]:
    """Join the channels of ``cset`` by participant and criterion id, with the
    absence flags of the context's evidence stage. An imputed item is a missing
    read, never a read of 0. Returns the people and the ids some source lacks."""

    for name in dict.fromkeys((*cset.channels, cset.evidence_channel)):
        if name not in obs:
            raise ValueError(f"no observations for channel {name!r}")
    return join_channels(
        criteria,
        golds,
        {c: trace_channel(obs[c]) for c in cset.channels},
        absence=stage_absence(obs[cset.evidence_channel]),
    )


# --------------------------------------------------------------- artifacts


def _needs(cset: CandidateSet, estimator: str) -> tuple[str, ...]:
    return tuple(sorted({*cset.channels, cset.evidence_channel}))


def final_artifact(
    estimator: str,
    cset: CandidateSet,
    criteria: Sequence[str],
    model: Mapping[str, Any],
    verdict: Mapping[str, Any],
    fit: Mapping[str, Any],
) -> dict[str, Any]:
    if estimator not in ESTIMATORS:
        raise ValueError(f"unknown estimator {estimator!r}")
    return {
        "schema": FINAL_SCHEMA,
        "estimator": estimator,
        "set": {
            "name": cset.name,
            "context": cset.context,
            "channels": list(cset.channels),
            "evidence_channel": cset.evidence_channel,
            "absence_source": (
                f"evidence stage of {CONTEXT_RUN[cset.context]} (identifiability state "
                "ABSENT or OUT_OF_WINDOW); a draft skipped there is a missing read, "
                "not a read of 0"
            ),
            "channel_sources": {c: CHANNEL_SOURCE[c] for c in cset.channels},
        },
        "needs": list(_needs(cset, estimator)),
        "items": "joint",
        "criteria": list(criteria),
        "model": dict(model),
        "verdict": dict(verdict),
        "fit": dict(fit),
    }


@dataclass(frozen=True)
class FinalEstimator:
    """The frozen v3 estimator loaded from ``amber_v3_final/v1``."""

    estimator: str
    cset: CandidateSet
    criteria: tuple[str, ...]
    model: JointModel

    @property
    def channels(self) -> tuple[str, ...]:
        return self.cset.channels

    @property
    def items(self) -> str:
        return "joint"

    @property
    def needs(self) -> tuple[str, ...]:
        return _needs(self.cset, self.estimator)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> FinalEstimator:
        if raw.get("schema") != FINAL_SCHEMA:
            raise ValueError(f"not a {FINAL_SCHEMA} artifact")
        kind = raw["estimator"]
        s = raw["set"]
        if kind != "joint":
            raise ValueError(f"unknown estimator {kind!r}")
        return cls(
            kind,
            CandidateSet(s["context"], tuple(s["channels"])),
            tuple(raw["criteria"]),
            JointModel.from_dict(raw["model"]),
        )

    def predict(self, person: JointParticipant) -> Fused:
        """Items, total and screen probability of one participant."""

        return self.model.predict(person)
