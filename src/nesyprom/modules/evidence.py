"""M1: criterion evidence constructor + deterministic quote verification."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from nesyprom.llm import LLMRequest, StructuredCaller, StructuredCallError
from nesyprom.llm.clients import estimate_tokens
from nesyprom.modules.limits import DEFAULT_TOKEN_LIMITS
from nesyprom.modules.temporal_rules import _QTY, _quantity, grounded_phrase
from nesyprom.modules.verifier import normalize, verify_quote
from nesyprom.prompts.evidence import evidence_prompt, evidence_schema, format_segments
from nesyprom.records import Record, Segment
from nesyprom.spec import Criterion, ProtocolSpec, SourceProfile
from nesyprom.trace import EvidenceItem, Rejection

__all__ = [
    "FUNNEL_KEYS",
    "EvidenceConstructor",
    "EvidenceResult",
    "evidence_segments",
    "reply_gloss",
    "rescope_historical",
    "topicless_reply",
]

# Per (record, criterion) evidence funnel. extracted = kept + quote_rejected +
# topicless + dedup + truncated_topk; topicless_resolved, rescoped_historical and
# low_relevance annotate items as they pass a stage and remove none.
FUNNEL_KEYS = (
    "extracted",
    "quote_rejected",
    "topicless",
    "topicless_resolved",
    "rescoped_historical",
    "low_relevance",
    "dedup",
    "truncated_topk",
    "kept",
)

_RELEVANCE_RANK = {"high": 0, "medium": 1, "low": 2}
# Explicit present-time markers: a quote labelled "historical" that contains one
# mixes past and present, and the present part must not be lost as out-of-window.
_CURRENT = re.compile(
    r"\b(?:now|nowadays|these days|currently|right now|lately|recently|this week|"
    r"(?:the\s+)?(?:past|last)\s+(?:few|couple of|two|2|several)?\s*(?:days|weeks?))\b"
)
# ...unless the quote says the past state has ended ("that's over now").
_ENDED = re.compile(
    r"\b(?:over(?!\s+the\s+week)|"
    r"anymore|any more|no longer|went away|gone|came back|"
    r"better now|fine now)\b"
)
# Recent anchors that lie inside the PHQ-8 window: a "historical" quote that
# carries one is a recent event, not a past episode.
_WEEKDAY = r"(?:mon|tues|wednes|thurs|fri|satur|sun)day"
_RECENT_DAY = re.compile(r"\b(?:yesterday|the other day|last night)\b")
_RECENT_WEEK = re.compile(
    rf"\b(?:this (?:past )?week|(?:this|last) weekend|over the weekend|"
    rf"last {_WEEKDAY}|on {_WEEKDAY})\b"
)
_DAYS_AGO = re.compile(rf"\b(?P<q>{_QTY})\s+days?\s+ago\b")


# Words that cannot tie a reply to a symptom without the interviewer's question.
_GENERIC = frozenset(
    [
        "yeah",
        "yes",
        "yep",
        "yup",
        "no",
        "nope",
        "nah",
        "not",
        "really",
        "a",
        "an",
        "the",
        "lot",
        "lots",
        "fine",
        "okay",
        "ok",
        "alright",
        "sure",
        "good",
        "bad",
        "great",
        "well",
        "so",
        "um",
        "uh",
        "mm",
        "hmm",
        "i",
        "im",
        "i'm",
        "me",
        "my",
        "it",
        "its",
        "it's",
        "is",
        "was",
        "be",
        "been",
        "that",
        "thats",
        "that's",
        "this",
        "just",
        "kind",
        "sort",
        "of",
        "maybe",
        "guess",
        "think",
        "thought",
        "pretty",
        "much",
        "very",
        "quite",
        "little",
        "bit",
        "too",
        "and",
        "but",
        "or",
        "now",
        "today",
        "doing",
        "do",
        "don't",
        "dont",
        "sometimes",
        "often",
        "always",
        "never",
        "usually",
        "all",
        "about",
        "low",
        "high",
        "some",
        "more",
        "less",
        "same",
        "thing",
        "things",
        "much",
        "there",
        "here",
        "what",
        "yeah,",
        "oh",
        "like",
        "you",
        "know",
    ]
)


def topicless_reply(quote: str) -> bool:
    """True when every word of the reply is generic ("yeah, a lot", "not
    really", "low. really low"), so without the question it names no topic."""

    words = re.findall(r"[a-z']+", normalize(quote))
    return not [w for w in words if w not in _GENERIC]


def reply_gloss(criterion: Criterion) -> str:
    """Code-written stand-in for the question a short reply answered, so later
    prompts can read the reply without any interviewer wording."""

    return f"reply to a question about {criterion.construct.replace('_', ' ')}"


def _recent_anchor(norm: str, window_days: int) -> bool:
    if _RECENT_DAY.search(norm):
        return True
    if window_days >= 7 and _RECENT_WEEK.search(norm):
        return True
    return any(_quantity(m["q"]) <= window_days for m in _DAYS_AGO.finditer(norm))


def rescope_historical(scope: str, quote: str, window_days: int = 14) -> str:
    """A quote labelled ``historical`` that also speaks about now ("last year was
    bad ... now just a couple of bad days in the past two weeks") or carries a
    recent anchor inside the window ("last tuesday", "two days ago") is
    in-window, unless it says the past state has ended."""

    norm = normalize(quote)
    if (
        scope == "historical"
        and (_CURRENT.search(norm) or _recent_anchor(norm, window_days))
        and not _ENDED.search(norm)
    ):
        return "in_window"
    return scope


def evidence_segments(record: Record, source: SourceProfile) -> list[Segment]:
    """Segments whose text may be quoted (the source's evidence speakers)."""

    if not source.evidence_speakers:
        return list(record.segments)
    allowed = set(source.evidence_speakers)
    return [s for s in record.segments if s.speaker in allowed]


@dataclass
class EvidenceResult:
    by_criterion: dict[str, list[EvidenceItem]]
    rejections: list[Rejection]
    calls: int
    proposals: int = 0  # quotations proposed by the model
    verified: int = 0  # of which the verifier accepted (before dedup/caps)
    # criterion id -> FUNNEL_KEYS counts. ``extract``: the whole funnel;
    # ``recheck``: the change the recheck makes to the funnel it follows.
    funnel: dict[str, dict[str, int]] = field(default_factory=dict)


def _clean_segment_id(raw: str) -> str:
    return raw.strip().strip("[]").strip()


class EvidenceConstructor:
    def __init__(
        self,
        caller: StructuredCaller,
        protocol: ProtocolSpec,
        source: SourceProfile,
        *,
        per_criterion: int = 4,
        max_per_criterion: int = 6,
        criteria_per_call: int = 0,
        verify: bool = True,
        seed: int = 0,
        max_tokens: int = DEFAULT_TOKEN_LIMITS["m1.evidence"],
        recheck_max_tokens: int = DEFAULT_TOKEN_LIMITS["m1.recheck"],
    ) -> None:
        self.caller = caller
        self.protocol = protocol
        self._window_days = {
            c.id: c.temporal.window_days for c in protocol.criteria if c.temporal
        }
        self.source = source
        self.per_criterion = per_criterion
        self.max_per_criterion = max_per_criterion
        self.criteria_per_call = criteria_per_call
        self.verify = verify
        self.seed = seed
        self.max_tokens = max_tokens
        self.recheck_max_tokens = recheck_max_tokens
        self._last_proposals = 0
        self._last_verified = 0
        self._criteria = {c.id: c for c in protocol.criteria}

    # -- chunking ---------------------------------------------------------
    def chunks(self, segments: Sequence[Segment]) -> list[list[Segment]]:
        """Greedy chunks under the source's token budget (segments whole)."""

        out: list[list[Segment]] = []
        current: list[Segment] = []
        used = 0
        for seg in segments:
            cost = estimate_tokens(format_segments([seg], self.source))
            if current and used + cost > self.source.chunk_tokens:
                out.append(current)
                current, used = [], 0
            current.append(seg)
            used += cost
        if current:
            out.append(current)
        return out

    def _criterion_batches(self) -> list[list[Criterion]]:
        criteria = list(self.protocol.criteria)
        size = self.criteria_per_call or len(criteria)
        return [criteria[i : i + size] for i in range(0, len(criteria), size)]

    # -- public API -------------------------------------------------------
    def extract(self, record: Record) -> EvidenceResult:
        segments = evidence_segments(record, self.source)
        proposals: list[tuple[str, dict[str, str]]] = []
        rejections: list[Rejection] = []
        calls = 0
        for chunk in self.chunks(segments):
            for batch in self._criterion_batches():
                calls += 1
                proposals += self._propose(
                    record.id, batch, chunk, recheck=False, rej=rejections
                )
        by, funnel = self._finalise(proposals, segments, rejections)
        return EvidenceResult(
            by,
            rejections,
            calls,
            self._last_proposals,
            self._last_verified,
            {c.id: funnel.get(c.id, _zero_funnel()) for c in self.protocol.criteria},
        )

    def recheck(
        self, record: Record, criterion: Criterion, existing: Sequence[EvidenceItem]
    ) -> EvidenceResult:
        segments = evidence_segments(record, self.source)
        proposals: list[tuple[str, dict[str, str]]] = []
        rejections: list[Rejection] = []
        calls = 0
        for chunk in self.chunks(segments):
            calls += 1
            proposals += self._propose(
                record.id, [criterion], chunk, recheck=True, rej=rejections
            )
        found, funnel = self._finalise(
            proposals, segments, rejections, origin="recheck"
        )
        merged = list(existing)
        seen = {(e.segment_id, normalize(e.quote)) for e in existing}
        again = found.get(criterion.id, [])
        for item in again:
            if (item.segment_id, normalize(item.quote)) not in seen:
                merged.append(item)
        final = merged[: self.max_per_criterion]
        delta = funnel.get(criterion.id, _zero_funnel())
        delta["dedup"] += len(again) - (len(merged) - len(existing))
        delta["truncated_topk"] += len(merged) - len(final)
        delta["kept"] = len(final) - len(existing)
        return EvidenceResult(
            {criterion.id: final}, rejections, calls, funnel={criterion.id: delta}
        )

    def from_gold(self, record: Record) -> EvidenceResult:
        """Gold-evidence oracle: every criterion receives the SAME
        label-free pool of psychologist-annotated sentences (any symptom,
        either status), so the reading step must still decide presence.
        Giving each criterion only its positive sentences would leak the
        label through "has evidence / has none"."""

        seg_map = record.segment_map()
        pool = [s for s in record.metadata.get("oracle_pool", []) if s in seg_map]
        by: dict[str, list[EvidenceItem]] = {}
        for c in self.protocol.scored_criteria:
            by[c.id] = [
                EvidenceItem(
                    id="",
                    criterion_id=c.id,
                    segment_id=sid,
                    quote=seg_map[sid].text,
                    context=seg_map[sid].context,
                    relevance="medium",
                    stance="unclear",
                    origin="gold",
                )
                for sid in pool
            ]
        return EvidenceResult(by, [], 0)

    # -- internals --------------------------------------------------------
    def _propose(
        self,
        record_id: str,
        criteria: Sequence[Criterion],
        chunk: Sequence[Segment],
        *,
        recheck: bool,
        rej: list[Rejection],
    ) -> list[tuple[str, dict[str, str]]]:
        system, user = evidence_prompt(
            self.protocol,
            self.source,
            criteria,
            chunk,
            per_criterion=self.per_criterion,
            recheck=recheck,
        )
        schema = evidence_schema(criteria, max_items=self.per_criterion * len(criteria))
        request = LLMRequest(
            system=system,
            user=user,
            schema=schema,
            max_tokens=self.recheck_max_tokens if recheck else self.max_tokens,
            seed=self.seed,
            role="m1.recheck" if recheck else "m1.evidence",
        )
        try:
            payload = self.caller.call(
                request,
                record_id=record_id,
                criterion_id=criteria[0].id if recheck else "",
            )
        except StructuredCallError as exc:
            rej.append(Rejection("*", "", "", f"call_failed: {exc.reason}"))
            return []
        return [(str(item["criterion"]), item) for item in payload.get("items", [])]

    def _finalise(
        self,
        proposals: Sequence[tuple[str, Mapping[str, str]]],
        segments: Sequence[Segment],
        rejections: list[Rejection],
        *,
        origin: str = "extract",
    ) -> tuple[dict[str, list[EvidenceItem]], dict[str, dict[str, int]]]:
        seg_map = {s.id: s for s in segments}
        funnel: dict[str, dict[str, int]] = {}
        local_q = self.source.context_policy == "local_question"
        order = {s.id: i for i, s in enumerate(segments)}
        kept: dict[str, list[EvidenceItem]] = {}
        seen: set[tuple[str, str, str]] = set()
        self._last_proposals = len(proposals)
        self._last_verified = 0
        for cid, item in proposals:
            f = funnel.setdefault(cid, _zero_funnel())
            f["extracted"] += 1
            claimed = _clean_segment_id(str(item.get("segment", "")))
            quote = str(item.get("quote", "")).strip().strip('"')
            quote_status = ""
            if self.verify:
                check = verify_quote(quote, claimed, segments)
                if not check.ok:
                    rejections.append(Rejection(cid, claimed, quote, check.reason))
                    f["quote_rejected"] += 1
                    continue
                seg_id, quote = check.segment_id, check.quote
                quote_status = check.reason
                self._last_verified += 1
            else:
                if claimed not in seg_map:
                    rejections.append(Rejection(cid, claimed, quote, "unknown_segment"))
                    f["quote_rejected"] += 1
                    continue
                seg_id = claimed
            key = (cid, seg_id, normalize(quote))
            if key in seen:
                f["dedup"] += 1
                continue
            seen.add(key)
            gloss = ""
            if not self.source.question_context and topicless_reply(quote):
                if local_q and seg_map[seg_id].context:
                    # The extractor tied this reply to the criterion through its
                    # question; later prompts get a gloss, never the question.
                    f["topicless_resolved"] += 1
                    crit = self._criteria.get(cid)
                    gloss = reply_gloss(crit) if crit else ""
                else:
                    rejections.append(Rejection(cid, seg_id, quote, "topicless_reply"))
                    f["topicless"] += 1
                    continue
            relevance = str(item.get("relevance", "low"))
            stance = str(item.get("stance", "supports"))
            declared = str(item.get("temporal_scope", "unclear"))
            scope = rescope_historical(declared, quote, self._window_days.get(cid, 14))
            f["rescoped_historical"] += scope != declared
            f["low_relevance"] += relevance not in ("high", "medium")
            kept.setdefault(cid, []).append(
                EvidenceItem(
                    id="",
                    criterion_id=cid,
                    segment_id=seg_id,
                    quote=quote,
                    context="" if local_q else seg_map[seg_id].context,
                    relevance=relevance if relevance in _RELEVANCE_RANK else "low",  # type: ignore[arg-type]
                    stance=stance
                    if stance in ("supports", "against", "unclear")
                    else "unclear",  # type: ignore[arg-type]
                    time_expression=str(item.get("time_expression", "")).strip(),
                    origin=origin,  # type: ignore[arg-type]
                    quote_status=quote_status,
                    temporal_scope=scope
                    if scope in ("in_window", "historical", "unclear")
                    else "unclear",  # type: ignore[arg-type]
                    frequency_phrase=grounded_phrase(
                        str(item.get("frequency_phrase", "")), [quote]
                    ),
                    gloss=gloss,
                )
            )
        for cid, items in kept.items():
            f = funnel[cid]
            distinct = _drop_contained(items)
            f["dedup"] += len(items) - len(distinct)
            distinct.sort(
                key=lambda e: (_RELEVANCE_RANK[e.relevance], order.get(e.segment_id, 0))
            )
            items = distinct[: self.max_per_criterion]
            f["truncated_topk"] += len(distinct) - len(items)
            f["kept"] = len(items)
            items.sort(key=lambda e: order.get(e.segment_id, 0))
            kept[cid] = items
        return kept, funnel


def _zero_funnel() -> dict[str, int]:
    return dict.fromkeys(FUNNEL_KEYS, 0)


def _drop_contained(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """Drop a quote contained in a longer quote from the same segment."""

    out: list[EvidenceItem] = []
    for item in items:
        norm = normalize(item.quote)
        dominated = any(
            other is not item
            and other.segment_id == item.segment_id
            and norm != normalize(other.quote)
            and norm in normalize(other.quote)
            for other in items
        )
        if not dominated:
            out.append(item)
    return out


_ID = re.compile(r"E\d+")


def assign_ids(
    by_criterion: Mapping[str, list[EvidenceItem]], criteria_order: Sequence[str]
) -> dict[str, list[EvidenceItem]]:
    """Record-global ids E1..En in criterion order (stable, readable)."""

    from dataclasses import replace

    counter = 0
    out: dict[str, list[EvidenceItem]] = {}
    for cid in criteria_order:
        items = []
        for item in by_criterion.get(cid, []):
            counter += 1
            items.append(replace(item, id=f"E{counter}"))
        out[cid] = items
    return out


def parse_ids(text: str) -> list[str]:
    return _ID.findall(text or "")
