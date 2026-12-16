"""Reader pipeline orchestration: M1 (evidence) -> M2 (reader draft) -> M3 (gate
scores, plausible set) -> M6 (aggregation, safety check).

This release reads every criterion directly (``routing_mode="direct"``): the
meaning and temporal interpreters and the adjudicator (M4a, M4b, M5) are not
part of this release, and ``PipelineConfig`` keeps their fields only so that
traces carry the same ``config`` record.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

from nesyprom.llm import StructuredCaller
from nesyprom.modules.aggregate import aggregate, key_symptoms, safety_check
from nesyprom.modules.draft import DRAFT_INPUTS, DraftAssessor, no_evidence_draft
from nesyprom.modules.evidence import EvidenceConstructor, assign_ids
from nesyprom.modules.identifiability import (
    IMPUTE_STATES,
    RECHECK_STATES,
    State,
    basis_of,
    compatible_set,
    factorize,
    identifiability_state,
    upgrade_for_conflict,
)
from nesyprom.modules.limits import DEFAULT_TOKEN_LIMITS, merge_token_limits
from nesyprom.records import Record
from nesyprom.routing.conformal import self_reported_set, spread
from nesyprom.routing.gates import equal_weight_gates
from nesyprom.routing.router import Route, Router, RoutingMode, validate_triggers
from nesyprom.spec import Criterion, ProtocolSpec, SourceProfile
from nesyprom.trace import (
    CriterionTrace,
    Draft,
    EvidenceItem,
    RecordResult,
    Rejection,
)

__all__ = [
    "MindPipeline",
    "PipelineConfig",
]


@dataclass(frozen=True)
class PipelineConfig:
    routing_mode: RoutingMode = "direct"
    counterfactual_paths: bool = False
    plausible: Literal["conformal", "self_report", "none"] = "conformal"
    self_report_floor: float = 0.15
    recheck: bool = True
    quote_verifier: bool = True
    temporal_mapper: bool = True
    adjudicator_sees_draft: bool = False
    safety_override: bool = True
    evidence_oracle: bool = False
    per_criterion: int = 4
    max_per_criterion: int = 6
    criteria_per_call: int = 0
    k_mem: int = 3
    use_logprobs: bool = True
    random_rate: float = 0.3
    key_symptoms_k: int = 4
    seed: int = 0
    # Identifiability states drive recheck/imputation; off = v1 behaviour.
    identifiability: bool = True
    imputation: Literal["state_median", "train_median", "zero"] = "state_median"
    # NeSyPROM. ``identifiability_mode`` v3 adds presence / frequency_info /
    # score_identifiable to each trace and maps the basis to IDENTIFIED only when
    # one level is compatible (needs ``identifiability``). ``draft_input`` is what
    # the M2 scorer reads: the evidence (v2), the participant transcript plus the
    # evidence's segment ids, or the interviewer's questions alone (negative
    # control); ``draft_absent`` drafts ABSENT / OUT_OF_WINDOW items too instead of
    # imputing them. ``max_model_len`` guards those two prompts before the call.
    identifiability_mode: Literal["v2", "v3"] = "v2"
    draft_input: Literal["evidence", "transcript_index", "questions_only"] = "evidence"
    draft_absent: bool = False
    max_model_len: int = 32768
    # ``routing_mode`` stratum (needs identifiability_mode v3): rows of ``route``
    # (meaning|temporal|both), ``stratum`` (specific|range|unresolved|absent) and
    # optional ``flag_type`` (any|pragmatic|temporal); the first row matching a
    # criterion decides, no match is direct. Other modes ignore the table.
    stratum_triggers: Sequence[Mapping[str, str]] = ()
    # Plausible-set constraint on the adjudicator.
    bypass_singleton: bool = False
    plausible_constraint: Literal["hard", "soft", "advisory"] = "soft"
    soft_margin: int = 1
    log_free_adjudication: bool = False
    # Temporal reading: ``grounded`` = the model labels the
    # anchor and frequency wording and code derives days; ``v1_glossary`` = the
    # v1 model-estimated days (ablation). ``temporal_table`` off drops the
    # class-to-levels table; ``temporal_shift`` moves its levels by ±1.
    temporal_mode: Literal["grounded", "v1_glossary"] = "grounded"
    temporal_table: bool = True
    temporal_shift: int = 0
    # max_tokens per LLM role (modules/limits.py); a partial mapping overrides
    # the defaults.
    token_limits: Mapping[str, int] = field(
        default_factory=lambda: dict(DEFAULT_TOKEN_LIMITS)
    )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PipelineConfig:
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown pipeline options: {sorted(unknown)}")
        return cls(**dict(raw))

    def __post_init__(self) -> None:
        if self.routing_mode != "direct":
            raise ValueError(
                f"routing_mode {self.routing_mode!r}: this release reads every "
                "criterion directly (routing_mode='direct')"
            )
        if self.counterfactual_paths:
            raise ValueError("counterfactual_paths needs the specialist routes")
        if self.plausible_constraint not in ("hard", "soft", "advisory"):
            raise ValueError(
                f"unknown plausible_constraint {self.plausible_constraint!r}"
            )
        if self.plausible_constraint == "hard" and not self.bypass_singleton:
            raise ValueError(
                "plausible_constraint='hard' requires bypass_singleton=True "
                "(a one-level allowed set decides nothing and reveals the draft)"
            )
        if self.imputation not in ("state_median", "train_median", "zero"):
            raise ValueError(f"unknown imputation {self.imputation!r}")
        if self.soft_margin < 0:
            raise ValueError("soft_margin must be >= 0")
        if self.log_free_adjudication and not self.counterfactual_paths:
            raise ValueError("log_free_adjudication requires counterfactual_paths")
        if self.temporal_mode not in ("grounded", "v1_glossary"):
            raise ValueError(f"unknown temporal_mode {self.temporal_mode!r}")
        if self.temporal_shift not in (-1, 0, 1):
            raise ValueError("temporal_shift must be -1, 0 or 1")
        if self.identifiability_mode not in ("v2", "v3"):
            raise ValueError(
                f"unknown identifiability_mode {self.identifiability_mode!r}"
            )
        if self.identifiability_mode == "v3" and not self.identifiability:
            raise ValueError("identifiability_mode='v3' requires identifiability=True")
        if self.draft_input not in DRAFT_INPUTS:
            raise ValueError(f"unknown draft_input {self.draft_input!r}")
        if self.max_model_len <= 0:
            raise ValueError("max_model_len must be positive")
        object.__setattr__(
            self, "stratum_triggers", validate_triggers(self.stratum_triggers)
        )
        object.__setattr__(self, "token_limits", merge_token_limits(self.token_limits))


class MindPipeline:
    def __init__(
        self,
        caller: StructuredCaller,
        protocol: ProtocolSpec,
        source: SourceProfile,
        config: PipelineConfig | None = None,
        *,
        insufficient_policy: Mapping[str, str] | None = None,
        train_medians: Mapping[str, str] | None = None,
    ) -> None:
        self.caller = caller
        self.protocol = protocol
        self.source = source
        self.config = config or PipelineConfig()
        cfg = self.config
        self.gates = equal_weight_gates()
        self.insufficient_policy = dict(insufficient_policy or {})
        self.train_medians = dict(train_medians or {})
        if cfg.imputation == "train_median" and not self.train_medians:
            raise ValueError("imputation='train_median' needs train_medians")
        limits = cfg.token_limits
        self.router = Router(self.gates)
        self.evidence = EvidenceConstructor(
            caller,
            protocol,
            source,
            per_criterion=cfg.per_criterion,
            max_per_criterion=cfg.max_per_criterion,
            criteria_per_call=cfg.criteria_per_call,
            verify=cfg.quote_verifier,
            seed=cfg.seed,
            max_tokens=limits["m1.evidence"],
            recheck_max_tokens=limits["m1.recheck"],
        )
        self.drafter = DraftAssessor(
            caller,
            protocol,
            source,
            use_logprobs=cfg.use_logprobs,
            seed=cfg.seed,
            max_tokens=limits["m2.draft"],
            draft_input=cfg.draft_input,
            max_model_len=cfg.max_model_len,
        )

    # ------------------------------------------------------------------
    def has_temporal(self, criterion: Criterion) -> bool:
        return self.drafter.has_temporal(criterion)

    def plausible_for(
        self, criterion: Criterion, draft: Draft
    ) -> tuple[tuple[str, ...], str]:
        codes = criterion.codes
        mode = self.config.plausible
        if mode == "none" or not draft.probs:
            return codes, "none"
        members = self_reported_set(
            draft.probs, codes, self.config.self_report_floor, draft.plausible_options
        )
        return members, "self_report"

    # ------------------------------------------------------------------
    def _route(
        self,
        criterion: Criterion,
        draft: Draft,
        plausible: tuple[str, ...],
        recheck_allowed: bool,
    ) -> tuple[float, Route]:
        s = spread(plausible, criterion.codes)
        route = self.router.route(
            draft.flags,
            s,
            has_temporal=self.has_temporal(criterion),
            recheck_allowed=recheck_allowed,
        )
        return s, route

    def assess_criterion(
        self,
        record: Record,
        criterion: Criterion,
        evidence: list[EvidenceItem],
        next_id: list[int],
        rejections: list[Rejection],
        funnel: Mapping[str, int] | None = None,
    ) -> CriterionTrace:
        cfg = self.config
        funnel = dict(funnel or {})
        calls_before = len(self.caller.ledger.for_record(record.id))
        recheck_done = False
        can_recheck = cfg.recheck and not cfg.evidence_oracle
        ident: State | None = None
        if cfg.identifiability:
            # One targeted recheck when the evidence cannot identify anything
            # (replaces the v1 no-evidence / ``sparse`` triggers), then re-derive.
            ident = identifiability_state(evidence, criterion)
            if can_recheck and ident in RECHECK_STATES:
                evidence = self._recheck(
                    record, criterion, evidence, next_id, rejections, funnel
                )
                recheck_done = True
                ident = identifiability_state(evidence, criterion)
        elif not evidence and can_recheck:
            evidence = self._recheck(
                record, criterion, evidence, next_id, rejections, funnel
            )
            recheck_done = True
        if ident in IMPUTE_STATES and not cfg.draft_absent:
            draft = no_evidence_draft(criterion)  # nothing to assess: no draft call
        else:
            draft = self.drafter.assess(record.id, criterion, evidence, record=record)
        if draft.status == "no_evidence":
            return self._trace(
                record,
                criterion,
                evidence,
                draft,
                criterion.codes,
                "none",
                0.0,
                "insufficient",
                Route("direct", 0.0, 0.0, False),
                recheck_done,
                self.impute(criterion),
                "insufficient_evidence",
                calls_before,
                ident,
                funnel,
            )
        if ident is not None:
            ident = upgrade_for_conflict(
                ident, evidence, draft.flag_evidence.get("conflict", ())
            )
        plausible, method = self.plausible_for(criterion, draft)
        s, route = self._route(
            criterion,
            draft,
            plausible,
            recheck_allowed=can_recheck
            and not recheck_done
            and not cfg.identifiability,
        )
        if route.recheck:
            before = len(evidence)
            evidence = self._recheck(
                record, criterion, evidence, next_id, rejections, funnel
            )
            recheck_done = True
            if len(evidence) > before:
                draft = self.drafter.assess(
                    record.id, criterion, evidence, record=record
                )
                plausible, method = self.plausible_for(criterion, draft)
            s, route = self._route(criterion, draft, plausible, recheck_allowed=False)

        return self._trace(
            record,
            criterion,
            evidence,
            draft,
            plausible,
            method,
            s,
            "direct",
            route,
            recheck_done,
            draft.top,
            "assessed",
            calls_before,
            ident,
            funnel,
        )

    def impute(self, criterion: Criterion) -> str:
        """Labelled statistical imputation (not clinical evidence) for a
        criterion with no usable evidence."""

        table = {
            "state_median": self.insufficient_policy,
            "train_median": self.train_medians,
            "zero": {},
        }[self.config.imputation]
        return table.get(criterion.id, criterion.absent_code)

    def _recheck(
        self,
        record: Record,
        criterion: Criterion,
        evidence: list[EvidenceItem],
        next_id: list[int],
        rejections: list[Rejection],
        funnel: dict[str, int],
    ) -> list[EvidenceItem]:
        result = self.evidence.recheck(record, criterion, evidence)
        rejections += result.rejections
        if funnel:  # the recheck's share of the funnel (not kept for oracle evidence)
            for key, n in result.funnel.get(criterion.id, {}).items():
                funnel[key] = funnel.get(key, 0) + n
        out = []
        for item in result.by_criterion.get(criterion.id, []):
            if not item.id:
                next_id[0] += 1
                item = replace(item, id=f"E{next_id[0]}")
            out.append(item)
        return out

    def _trace(
        self,
        record: Record,
        criterion: Criterion,
        evidence: list[EvidenceItem],
        draft: Draft,
        plausible: tuple[str, ...],
        method: str,
        s: float,
        path: str,
        route: Route,
        recheck_done: bool,
        code: str,
        state: Literal["assessed", "insufficient_evidence", "failed"],
        calls_before: int,
        ident: State | None = None,
        funnel: Mapping[str, int] | None = None,
    ) -> CriterionTrace:
        rows = self.caller.ledger.for_record(record.id)[calls_before:]
        if draft.status == "failed":
            state = "failed"
        v3 = self.config.identifiability_mode == "v3" and ident is not None
        factors = factorize(evidence, criterion) if v3 else None
        imputed = state == "insufficient_evidence"
        basis = (
            basis_of(ident, factors.score_identifiable if factors else None)
            if ident
            else ""
        )
        if basis == "IMPUTED" and not imputed:
            basis = (
                "INFERRED"  # drafted from the transcript (draft_absent), not imputed
            )
        return CriterionTrace(
            criterion_id=criterion.id,
            evidence=evidence,
            draft=draft,
            plausible=plausible,
            plausible_method=method,
            spread=s,
            path=path,
            p_m=route.p_m,
            p_t=route.p_t,
            recheck_done=recheck_done,
            meaning=None,
            temporal=None,
            adjudication=None,
            final_code=code,
            final_score=criterion.score(code),
            state=state,
            calls=len(rows),
            tokens=sum(r.prompt_tokens + r.completion_tokens for r in rows),
            identifiability=ident or "",
            basis=basis,
            compatible=list(compatible_set(evidence, criterion)) if ident else [],
            imputed=imputed,
            funnel=dict(funnel or {}),
            presence=factors.presence if factors else "",
            frequency_info=factors.frequency_info if factors else "",
            score_identifiable=factors.score_identifiable if factors else False,
            trigger=route.trigger,
        )

    # ------------------------------------------------------------------
    def run(self, record: Record) -> RecordResult:
        if record.protocol_id != self.protocol.id:
            raise ValueError(
                f"{record.id}: protocol {record.protocol_id} != {self.protocol.id}"
            )
        if self.config.evidence_oracle:
            ev = self.evidence.from_gold(record)
        else:
            ev = self.evidence.extract(record)
        order = [c.id for c in self.protocol.criteria]
        by_criterion = assign_ids(ev.by_criterion, order)
        next_id = [sum(len(v) for v in by_criterion.values())]
        rejections = list(ev.rejections)
        traces: dict[str, CriterionTrace] = {}
        for criterion in self.protocol.scored_criteria:
            traces[criterion.id] = self.assess_criterion(
                record,
                criterion,
                list(by_criterion.get(criterion.id, [])),
                next_id,
                rejections,
                ev.funnel.get(criterion.id),
            )
        codes = {cid: t.final_code for cid, t in traces.items()}
        agg = aggregate(self.protocol, codes)
        if self.config.key_symptoms_k and self.protocol.aggregation.kind == "sum":
            agg["key_symptoms"] = key_symptoms(
                self.protocol, traces, self.config.key_symptoms_k
            )
        all_evidence = {
            **by_criterion,
            **{cid: t.evidence for cid, t in traces.items()},
        }
        safety = (
            safety_check(self.protocol, all_evidence, traces)
            if self.config.safety_override
            else {"flag": False, "hits": [], "statement": "", "disabled": True}
        )
        safety["unscored_evidence"] = {
            c.id: [asdict(e) for e in by_criterion.get(c.id, [])]
            for c in self.protocol.criteria
            if not c.scored
        }
        return RecordResult(
            record_id=record.id,
            protocol_id=self.protocol.id,
            source_id=self.source.id,
            criteria=traces,
            aggregate=agg,
            safety=safety,
            cost={
                **self.caller.ledger.summary(record.id),
                "evidence_proposals": ev.proposals,
                "evidence_verified": ev.verified,
            },
            rejections=rejections,
            config={
                **asdict(self.config),
                "model": self.caller.model_id,
                "gates": self.gates.method,
            },
        )
