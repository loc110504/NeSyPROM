"""Concrete chat clients (stdlib HTTP only) plus a disk cache and a scripted
client for offline tests.

- :class:`OllamaClient` uses ``/api/chat`` with ``format`` = JSON schema
  (grammar-constrained decoding) and sets ``num_ctx`` explicitly: Ollama's
  default context is small and it silently drops the *start* of an
  over-long prompt, which would delete the instructions.
- :class:`OpenAICompatibleClient` targets Together AI or a self-hosted
  OpenAI-style server (vLLM, llama.cpp) with ``response_format`` JSON schema.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import random
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from nesyprom.llm.base import ChatClient, LLMRequest, LLMResponse, TokenLogprob

__all__ = [
    "CachedClient",
    "ContextOverflowError",
    "OllamaClient",
    "OpenAICompatibleClient",
    "ScriptedClient",
    "estimate_tokens",
    "is_local_base_url",
]


class ContextOverflowError(RuntimeError):
    pass


def estimate_tokens(text: str) -> int:
    """Conservative token estimate for Llama-3 tokenisation of English."""

    return int(len(text) / 3.2) + 16


def _post_json(
    url: str, body: Mapping[str, Any], headers: Mapping[str, str], timeout: float
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    # An explicit User-Agent: Cloudflare-fronted APIs (Together) reject
    # urllib's default one with "error code: 1010".
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "nesyprom/0.1",
            **headers,
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        loaded: dict[str, Any] = json.loads(reply.read().decode("utf-8"))
        return loaded


def _parse_logprobs(raw: Any) -> tuple[TokenLogprob, ...] | None:
    """Accept Ollama (list of {token, logprob, top_logprobs}) and OpenAI
    (``{"content": [...]}``) shapes; Together's legacy parallel-array shape
    (``tokens``/``token_logprobs``/``top_logprobs`` dicts) too."""

    if not raw:
        return None
    if isinstance(raw, dict) and "content" in raw:
        raw = raw["content"]
    if isinstance(raw, dict) and "tokens" in raw:
        tops = raw.get("top_logprobs") or [None] * len(raw["tokens"])
        return tuple(
            TokenLogprob(
                str(tok),
                float(lp if lp is not None else 0.0),
                tuple(
                    (str(k), float(v)) for k, v in (top or {}).items() if v is not None
                ),
            )
            for tok, lp, top in zip(
                raw["tokens"], raw["token_logprobs"], tops, strict=False
            )
        )
    out: list[TokenLogprob] = []
    for row in raw:
        top = tuple(
            (str(t.get("token", "")), float(t["logprob"]))
            for t in row.get("top_logprobs") or []
            if t.get("logprob") is not None
        )
        lp = row.get("logprob")
        out.append(
            TokenLogprob(
                str(row.get("token", "")), float(lp) if lp is not None else 0.0, top
            )
        )
    return tuple(out)


def _dump_logprobs(lps: tuple[TokenLogprob, ...] | None) -> str | None:
    if lps is None:
        return None
    return json.dumps([[t.token, t.logprob, [list(x) for x in t.top]] for t in lps])


def _load_logprobs(blob: str | None) -> tuple[TokenLogprob, ...] | None:
    if not blob:
        return None
    return tuple(
        TokenLogprob(tok, lp, tuple((a, b) for a, b in top))
        for tok, lp, top in json.loads(blob)
    )


def _post_stream(
    url: str, body: Mapping[str, Any], headers: Mapping[str, str], timeout: float
) -> dict[str, Any]:
    """Stream an OpenAI-style completion and re-assemble one non-streamed reply
    (content, finish_reason, usage, per-token logprobs)."""

    payload = {**body, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "nesyprom/0.1",
            **headers,
        },
    )
    parts: list[str] = []
    reasoning: list[str] = []
    tokens: list[Any] = []
    finish: str | None = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        for raw in reply:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                parts.append(delta.get("content") or "")
                reasoning.append(
                    delta.get("reasoning_content") or delta.get("reasoning") or ""
                )
                finish = choice.get("finish_reason") or finish
                lp = choice.get("logprobs") or {}
                tokens.extend(lp.get("content") or [])
    message = {"content": "".join(parts), "reasoning_content": "".join(reasoning)}
    choice_out: dict[str, Any] = {"message": message, "finish_reason": finish}
    if tokens:
        choice_out["logprobs"] = {"content": tokens}
    return {"choices": [choice_out], "usage": usage}


RETRYABLE_HTTP = frozenset({429, 500, 502, 503, 504})


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    """Numeric ``Retry-After`` seconds; HTTP-date form falls back to backoff."""
    raw = exc.headers.get("Retry-After") if exc.headers is not None else None
    try:
        return max(0.0, float(raw)) if raw is not None else None
    except ValueError:
        return None


def _with_retries(
    fn: Callable[[], dict[str, Any]],
    attempts: int = 4,
    *,
    base_delay: float = 2.0,
    cap: float = 60.0,
) -> dict[str, Any]:
    """At most ``attempts`` tries. Retries HTTP 429/5xx and timeouts or
    connection errors; any other 4xx fails at once. Waits use exponential
    backoff with jitter, capped at ``cap``; ``Retry-After`` replaces the wait."""

    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(attempts):
        try:
            return fn()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP or attempt == attempts - 1:
                detail = exc.read().decode("utf-8", "replace")[:500]
                raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
            server_wait = _retry_after(exc)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
            server_wait = None
        if server_wait is not None:
            wait = min(cap, server_wait)
        else:
            wait = min(cap, base_delay * 2**attempt) * random.uniform(0.5, 1.0)
        time.sleep(wait)
    raise AssertionError("unreachable")


_LOCAL_NETS = tuple(
    ipaddress.ip_network(n)
    for n in ("127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def is_local_base_url(base_url: str, extra_hosts: Iterable[str] = ()) -> bool:
    """True when the endpoint host is localhost, loopback, RFC1918, or listed in
    ``extra_hosts``. DNS names that resolve privately must be listed explicitly."""

    host = (urlsplit(base_url).hostname or "").lower()
    if not host:
        return False
    if host == "localhost" or host in {h.lower() for h in extra_hosts}:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _LOCAL_NETS)


class OllamaClient:
    def __init__(
        self,
        model: str = "llama3.1:8b-instruct-q8_0",
        *,
        host: str | None = None,
        num_ctx: int = 16384,
        timeout: float = 600.0,
        keep_alive: str = "30m",
    ) -> None:
        self.model = model
        self.host = (
            host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        ).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.keep_alive = keep_alive

    @property
    def model_id(self) -> str:
        return f"ollama:{self.model}:ctx{self.num_ctx}"

    def complete(self, request: LLMRequest) -> LLMResponse:
        needed = estimate_tokens(request.system + request.user) + request.max_tokens
        if needed > self.num_ctx:
            raise ContextOverflowError(
                f"{request.role}: ~{needed} tokens > num_ctx={self.num_ctx}; "
                "lower chunk size or raise num_ctx"
            )
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "stream": False,
            "format": request.schema,
            "keep_alive": self.keep_alive,
            **({"logprobs": True, "top_logprobs": 10} if request.logprobs else {}),
            "options": {
                "temperature": request.temperature,
                "seed": request.seed,
                "num_ctx": self.num_ctx,
                "num_predict": request.max_tokens,
            },
        }
        started = time.monotonic()
        reply = _with_retries(
            lambda: _post_json(f"{self.host}/api/chat", body, {}, self.timeout)
        )
        evaluated = int(reply.get("prompt_eval_count", 0))
        # prompt_eval_count excludes a KV-cache-reused prefix: report the larger
        # of it and the estimate so cost numbers are not undercounted.
        prompt_tokens = max(evaluated, estimate_tokens(request.system + request.user))
        if evaluated >= self.num_ctx - 8:
            raise ContextOverflowError(
                f"{request.role}: prompt filled num_ctx; truncated"
            )
        return LLMResponse(
            text=str(reply.get("message", {}).get("content", "")),
            prompt_tokens=prompt_tokens,
            completion_tokens=int(reply.get("eval_count", 0)),
            truncated=reply.get("done_reason") == "length",
            latency_s=time.monotonic() - started,
            logprobs=_parse_logprobs(reply.get("logprobs"))
            if request.logprobs
            else None,
        )


class OpenAICompatibleClient:
    """Together AI, or a self-hosted OpenAI-style server (vLLM, llama.cpp)
    where the API key is optional (``require_key=False``)."""

    def __init__(
        self,
        model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        *,
        base_url: str = "https://api.together.xyz/v1",
        api_key: str | None = None,
        api_key_env: str | None = "TOGETHER_API_KEY",
        require_key: bool = True,
        timeout: float = 180.0,
        stream: bool = False,
        extra_body: Mapping[str, Any] | None = None,
        max_retries: int = 5,
        max_concurrency: int = 2,
    ) -> None:
        self.model = model
        # Some Together models (e.g. Qwen/Qwen3.8-Flash) reject non-streaming
        # requests with 400 "streaming_required"; we then switch to streaming.
        self.stream = stream
        # e.g. {"chat_template_kwargs": {"enable_thinking": false}} (Qwen3-style).
        self.extra_body = dict(extra_body or {})
        self.base_url = base_url.rstrip("/")
        key = api_key or (os.environ.get(api_key_env) if api_key_env else None)
        if require_key and not key:
            raise RuntimeError(f"missing API key: set {api_key_env}")
        self._key = key
        self.timeout = timeout
        self.max_retries = max_retries
        # One slot per HTTP attempt, shared by all worker threads.
        self._slots = threading.BoundedSemaphore(max_concurrency)

    @property
    def model_id(self) -> str:
        base = f"openai-compat:{self.base_url}:{self.model}"
        if not self.extra_body:
            return base
        # extra_body changes the reply, so it must reach the cache key. A digest
        # keeps the key short and never carries a secret.
        blob = json.dumps(self.extra_body, sort_keys=True)
        return f"{base}:xb{hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]}"

    def _send(self, send: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        with self._slots:
            return send()

    def complete(self, request: LLMRequest) -> LLMResponse:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "seed": request.seed,
            **({"logprobs": True, "top_logprobs": 5} if request.logprobs else {}),
            **self.extra_body,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": (request.role or "output").replace(".", "_"),
                    "schema": request.schema,
                },
            },
        }
        started = time.monotonic()
        url = f"{self.base_url}/chat/completions"
        auth = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        if not self.stream:
            try:
                reply = _with_retries(
                    lambda: self._send(
                        lambda: _post_json(url, body, auth, self.timeout)
                    ),
                    self.max_retries,
                )
            except RuntimeError as exc:
                if "streaming_required" not in str(
                    exc
                ) and "only supports streaming" not in str(exc):
                    raise
                self.stream = True
        if self.stream:
            reply = _with_retries(
                lambda: self._send(lambda: _post_stream(url, body, auth, self.timeout)),
                self.max_retries,
            )
        choice = reply["choices"][0]
        message = choice["message"]
        text = str(message.get("content") or "")
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if not text.strip() and reasoning:
            # Reasoning text is never parsed as the answer; reasoning models
            # often spend the whole max_tokens budget on thinking.
            raise RuntimeError(
                f"{request.role or 'llm'}: empty content but "
                f"{len(str(reasoning))} chars of reasoning_content; the model "
                "spent max_tokens on thinking. Set extra_body to "
                '{"chat_template_kwargs": {"enable_thinking": false}} '
                "(or raise max_tokens)"
            )
        usage = reply.get("usage") or {}
        return LLMResponse(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            truncated=choice.get("finish_reason") == "length",
            latency_s=time.monotonic() - started,
            logprobs=_parse_logprobs(choice.get("logprobs"))
            if request.logprobs
            else None,
        )


class CachedClient:
    """SQLite cache keyed on (model, prompt, schema, decoding params).

    Makes counterfactual replay cheap: re-running a module with an unchanged
    prompt costs nothing, so only prompts that a guideline actually changes
    are paid for. Truncated replies are never cached.
    """

    def __init__(self, inner: ChatClient, path: str | Path) -> None:
        self.inner = inner
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, text TEXT, "
            "prompt_tokens INTEGER, completion_tokens INTEGER, logprobs TEXT)"
        )
        self._db.commit()

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    def complete(self, request: LLMRequest) -> LLMResponse:
        key = request.cache_key(self.inner.model_id)
        with self._lock:
            row = self._db.execute(
                "SELECT text, prompt_tokens, completion_tokens, logprobs "
                "FROM calls WHERE key=?",
                (key,),
            ).fetchone()
        if row is not None:
            return LLMResponse(
                text=row[0],
                prompt_tokens=row[1],
                completion_tokens=row[2],
                cached=True,
                logprobs=_load_logprobs(row[3]),
            )
        response = self.inner.complete(request)
        if not response.truncated:
            with self._lock:
                self._db.execute(
                    "INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?)",
                    (
                        key,
                        response.text,
                        response.prompt_tokens,
                        response.completion_tokens,
                        _dump_logprobs(response.logprobs),
                    ),
                )
                self._db.commit()
        return response

    def close(self) -> None:
        with self._lock:
            self._db.close()


Responder = Callable[[LLMRequest], Any]


class ScriptedClient:
    """Offline client: ``responder(request)`` returns a dict or raw text.

    Tests route on ``request.role`` and prompt content, so no network or
    model is ever touched.
    """

    def __init__(self, responder: Responder, model: str = "scripted") -> None:
        self.responder = responder
        self.model = model
        self.requests: list[LLMRequest] = []
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return f"scripted:{self.model}"

    def complete(self, request: LLMRequest) -> LLMResponse:
        with self._lock:
            self.requests.append(request)
        out = self.responder(request)
        logprobs = None
        if isinstance(out, tuple):
            out, logprobs = out
        text = out if isinstance(out, str) else json.dumps(out)
        return LLMResponse(
            text=text,
            prompt_tokens=estimate_tokens(request.user),
            completion_tokens=10,
            logprobs=logprobs,
        )
