"""Backend-neutral structured calls, with a per-call ledger for cost reporting."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from nesyprom.llm.schema import SchemaError, coerce, extract_json_object

__all__ = [
    "CallLedger",
    "CallRecord",
    "ChatClient",
    "LLMRequest",
    "LLMResponse",
    "StructuredCallError",
    "StructuredCaller",
    "TokenLogprob",
]


@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    schema: Mapping[str, Any]
    max_tokens: int = 700
    temperature: float = 0.0
    seed: int = 0
    role: str = ""
    logprobs: bool = False

    def cache_key(self, model_id: str) -> str:
        blob = json.dumps(
            {
                "model": model_id,
                "system": self.system,
                "user": self.user,
                "schema": self.schema,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "seed": self.seed,
                "logprobs": self.logprobs,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float
    top: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: bool = False
    cached: bool = False
    latency_s: float = 0.0
    logprobs: tuple[TokenLogprob, ...] | None = None


class ChatClient(Protocol):
    """One raw completion. Implementations must honour ``request.schema`` as
    a decoding constraint when the provider supports it."""

    @property
    def model_id(self) -> str: ...

    def complete(self, request: LLMRequest) -> LLMResponse: ...


@dataclass(frozen=True)
class CallRecord:
    role: str
    record_id: str
    criterion_id: str
    prompt_tokens: int
    completion_tokens: int
    cached: bool
    latency_s: float
    retried: bool
    ok: bool
    # Decoding parameters actually sent (first attempt; retry_seed if corrected).
    model_id: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    seed: int = 0
    retry_seed: int | None = None


def _tokens(row: CallRecord) -> int:
    return row.prompt_tokens + row.completion_tokens


@dataclass
class CallLedger:
    """Thread-safe log of every structured call (one row per attempt group)."""

    rows: list[CallRecord] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, row: CallRecord) -> None:
        with self._lock:
            self.rows.append(row)

    def for_record(self, record_id: str) -> list[CallRecord]:
        with self._lock:
            return [r for r in self.rows if r.record_id == record_id]

    def summary(self, record_id: str | None = None) -> dict[str, Any]:
        rows = self.for_record(record_id) if record_id is not None else list(self.rows)
        by_role: dict[str, int] = {}
        by_role_tokens: dict[str, int] = {}
        for row in rows:
            by_role[row.role] = by_role.get(row.role, 0) + 1
            by_role_tokens[row.role] = by_role_tokens.get(row.role, 0) + _tokens(row)
        # Cached rows keep the tokens of the original call, so they count in
        # ``total_tokens`` (cost of the method) but not in ``uncached_tokens``.
        return {
            "calls": len(rows),
            "uncached_calls": sum(1 for r in rows if not r.cached),
            "prompt_tokens": sum(r.prompt_tokens for r in rows),
            "completion_tokens": sum(r.completion_tokens for r in rows),
            "total_tokens": sum(_tokens(r) for r in rows),
            "uncached_tokens": sum(_tokens(r) for r in rows if not r.cached),
            "failed_calls": sum(1 for r in rows if not r.ok),
            "by_role": by_role,
            "by_role_tokens": by_role_tokens,
        }


class StructuredCallError(RuntimeError):
    def __init__(self, role: str, reason: str, raw_text: str) -> None:
        super().__init__(f"{role}: {reason}")
        self.role = role
        self.reason = reason
        self.raw_text = raw_text


_RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON for the required format "
    "({reason}). Reply again with ONLY the JSON object."
)


class StructuredCaller:
    """Schema-validated call with exactly one corrective retry.

    Callers decide what a failed call means (every module has an explicit,
    logged fallback); this class never invents a value.
    """

    def __init__(self, client: ChatClient, ledger: CallLedger | None = None) -> None:
        self.client = client
        self.ledger = ledger if ledger is not None else CallLedger()

    @property
    def model_id(self) -> str:
        return self.client.model_id

    def call(
        self,
        request: LLMRequest,
        *,
        record_id: str = "",
        criterion_id: str = "",
    ) -> dict[str, Any]:
        payload, _ = self.call_full(
            request, record_id=record_id, criterion_id=criterion_id
        )
        return payload

    def call_full(
        self,
        request: LLMRequest,
        *,
        record_id: str = "",
        criterion_id: str = "",
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Like :meth:`call` but also returns the (final) raw response, e.g.
        for token logprobs."""

        started = time.monotonic()
        model_id = self.model_id
        response = self.client.complete(request)
        prompt_tokens = response.prompt_tokens
        completion_tokens = response.completion_tokens
        cached = response.cached
        retried = False
        retry_seed: int | None = None
        payload, reason = self._parse(response, request.schema)
        if payload is None:
            retried = True
            retry_seed = request.seed + 1
            retry = LLMRequest(
                system=request.system,
                user=request.user + _RETRY_SUFFIX.format(reason=reason),
                schema=request.schema,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                seed=request.seed + 1,
                role=request.role,
                logprobs=request.logprobs,
            )
            response = self.client.complete(retry)
            prompt_tokens += response.prompt_tokens
            completion_tokens += response.completion_tokens
            cached = cached and response.cached
            payload, reason = self._parse(response, request.schema)
        self.ledger.add(
            CallRecord(
                role=request.role,
                record_id=record_id,
                criterion_id=criterion_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached=cached,
                latency_s=round(time.monotonic() - started, 3),
                retried=retried,
                ok=payload is not None,
                model_id=model_id,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                seed=request.seed,
                retry_seed=retry_seed,
            )
        )
        if payload is None:
            raise StructuredCallError(request.role, reason, response.text)
        return payload, response

    @staticmethod
    def _parse(
        response: LLMResponse, schema: Mapping[str, Any]
    ) -> tuple[dict[str, Any] | None, str]:
        raw = extract_json_object(response.text)
        if raw is None:
            why = "truncated output" if response.truncated else "no JSON object"
            return None, why
        try:
            return coerce(raw, schema), ""
        except SchemaError as exc:
            return None, str(exc)
