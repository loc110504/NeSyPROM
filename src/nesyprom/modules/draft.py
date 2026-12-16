"""M2: blind draft assessor and ambiguity profiler (one call per criterion).

Produces the draft distribution q_i(y) and ambiguity flags. Every flag must
cite a verified evidence id or it is dropped. Two flags are also derived
deterministically from the evidence set, so they do not depend on the model
noticing them: ``sparse`` (no high/medium evidence -> triggers the recheck)
and ``conflict`` (medium+ evidence on both sides).
"""

from __future__ import annotations

from collections.abc import Sequence

from nesyprom.llm import LLMRequest, StructuredCaller, StructuredCallError
from nesyprom.llm.clients import estimate_tokens
from nesyprom.modules.evidence import evidence_segments, parse_ids
from nesyprom.modules.limits import DEFAULT_TOKEN_LIMITS
from nesyprom.modules.logprob import option_distribution, verbal_distribution
from nesyprom.prompts.draft import active_flag_types, draft_prompt, draft_schema
from nesyprom.records import Record
from nesyprom.spec import Criterion, ProtocolSpec, SourceProfile
from nesyprom.trace import FLAG_TYPES, Draft, EvidenceItem

__all__ = [
    "DRAFT_INPUTS",
    "DraftAssessor",
    "PromptTooLongError",
    "deterministic_flags",
    "interviewer_turns_of",
    "no_evidence_draft",
]

DRAFT_INPUTS = ("evidence", "transcript_index", "questions_only")


class PromptTooLongError(ValueError):
    """A scorer-input variant would not fit the model's context window."""


def interviewer_turns_of(record: Record) -> tuple[str, ...]:
    """The record's interviewer turns: ``metadata["interviewer_turns"]`` (the
    DAIC-WOZ loader sets it under every context policy), else the distinct
    consecutive questions kept on its segments (records not built by the
    DAIC-WOZ loader)."""

    turns = tuple(record.metadata.get("interviewer_turns") or ())
    if not turns:
        turns = tuple(
            c
            for i, c in enumerate(s.context for s in record.segments)
            if c and (i == 0 or c != record.segments[i - 1].context)
        )
    if not turns:
        raise ValueError(
            f"{record.id}: draft_input='questions_only' needs interviewer turns "
            "(metadata['interviewer_turns'] or segment contexts); this record has none"
        )
    return turns


def deterministic_flags(evidence: Sequence[EvidenceItem]) -> dict[str, list[str]]:
    strong = [e for e in evidence if e.relevance in ("high", "medium")]
    out: dict[str, list[str]] = {}
    if not strong:
        out["sparse"] = [e.id for e in evidence[:1]]
    pro = [e.id for e in strong if e.stance == "supports"]
    con = [e.id for e in strong if e.stance == "against"]
    if pro and con:
        out["conflict"] = [pro[0], con[0]]
    return out


def no_evidence_draft(criterion: Criterion) -> Draft:
    """The placeholder draft of a criterion that is imputed, not assessed."""

    return Draft(
        probs={},
        top=criterion.absent_code,
        prob_method="none",
        flags={"sparse": True},
        flag_evidence={"sparse": []},
        rationale="",
        status="no_evidence",
    )


class DraftAssessor:
    def __init__(
        self,
        caller: StructuredCaller,
        protocol: ProtocolSpec,
        source: SourceProfile,
        *,
        use_logprobs: bool = True,
        seed: int = 0,
        max_tokens: int = DEFAULT_TOKEN_LIMITS["m2.draft"],
        draft_input: str = "evidence",
        max_model_len: int = 32768,
    ) -> None:
        if draft_input not in DRAFT_INPUTS:
            raise ValueError(f"unknown draft_input {draft_input!r}")
        self.caller = caller
        self.protocol = protocol
        self.source = source
        self.use_logprobs = use_logprobs
        self.seed = seed
        self.max_tokens = max_tokens
        self.draft_input = draft_input
        self.max_model_len = max_model_len

    def has_temporal(self, criterion: Criterion) -> bool:
        return (
            criterion.temporal is not None and self.source.temporal_enforcement != "off"
        )

    def assess(
        self,
        record_id: str,
        criterion: Criterion,
        evidence: Sequence[EvidenceItem],
        *,
        record: Record | None = None,
    ) -> Draft:
        """``record`` is needed by the ``transcript_index`` and ``questions_only``
        inputs, which read the transcript instead of (only) the evidence."""

        codes = criterion.codes
        variant = self.draft_input != "evidence"
        if not evidence and not variant:
            return no_evidence_draft(criterion)
        has_temporal = self.has_temporal(criterion)
        if variant and record is None:
            raise ValueError(f"draft_input={self.draft_input!r} needs the record")
        system, user = draft_prompt(
            self.protocol,
            self.source,
            criterion,
            evidence,
            has_temporal=has_temporal,
            draft_input=self.draft_input,
            segments=evidence_segments(record, self.source)
            if record and variant
            else (),
            interviewer_turns=(
                interviewer_turns_of(record)
                if record and self.draft_input == "questions_only"
                else ()
            ),
        )
        if variant:
            need = estimate_tokens(system) + estimate_tokens(user) + self.max_tokens
            if need > self.max_model_len:
                raise PromptTooLongError(
                    f"{record_id}/{criterion.id}: draft_input={self.draft_input!r} "
                    f"needs about {need} tokens (prompt + max_tokens) but "
                    f"max_model_len is {self.max_model_len}"
                )
        request = LLMRequest(
            system=system,
            user=user,
            schema=draft_schema(criterion, active_flag_types(has_temporal)),
            max_tokens=self.max_tokens,
            seed=self.seed,
            role="m2.draft",
            logprobs=self.use_logprobs,
        )
        det = deterministic_flags(evidence)
        try:
            payload, response = self.caller.call_full(
                request, record_id=record_id, criterion_id=criterion.id
            )
        except StructuredCallError:
            flags = {t: t in det for t in FLAG_TYPES}
            return Draft(
                probs={c: 1.0 / len(codes) for c in codes},
                top=criterion.absent_code,
                prob_method="failed_uniform",
                flags=flags,
                flag_evidence=det,
                rationale="",
                status="failed",
            )
        chosen = int(payload["option"])
        dist = (
            option_distribution(response.logprobs, len(codes))
            if self.use_logprobs
            else None
        )
        method = "logprob"
        if dist is None:
            dist = verbal_distribution(
                chosen, payload.get("plausible_options", []), len(codes)
            )
            method = "verbal"
        probs = {codes[i]: float(dist.get(i, 0.0)) for i in range(len(codes))}
        # The sampled option is the draft answer (greedy decoding makes it the
        # logprob argmax unless the grammar intervened).
        top = codes[chosen]

        valid_ids = {e.id for e in evidence}
        flag_evidence: dict[str, list[str]] = {}
        dropped: list[str] = []
        for flag in payload.get("flags", []):
            ids = [
                i for i in parse_ids(str(flag.get("evidence", ""))) if i in valid_ids
            ]
            ftype = str(flag["type"])
            if ids:
                flag_evidence.setdefault(ftype, []).extend(ids)
            else:
                dropped.append(ftype)
        for ftype, ids in det.items():
            flag_evidence.setdefault(ftype, []).extend(ids)
        flags = {t: t in flag_evidence for t in FLAG_TYPES}
        return Draft(
            probs=probs,
            top=top,
            prob_method=method,
            flags=flags,
            flag_evidence={k: sorted(set(v)) for k, v in flag_evidence.items()},
            rationale=str(payload.get("reasoning", "")),
            dropped_flags=dropped,
            plausible_options=sorted(
                {codes[int(i)] for i in payload.get("plausible_options", [])} | {top},
                key=codes.index,
            ),
        )
