"""Offline tests for the OpenAI-compatible backends: licence guard, retries,
concurrency cap, extra_body merge, cache key, logging, reasoning-only replies."""

from __future__ import annotations

import io
import os
import tempfile
import threading
import time
import unittest
import urllib.error
from collections.abc import Mapping
from typing import Any
from unittest import mock

from nesyprom.llm import (
    CachedClient,
    CallLedger,
    LLMRequest,
    OpenAICompatibleClient,
    ScriptedClient,
    StructuredCaller,
    build_client,
)
from nesyprom.llm import clients as clients_mod
from nesyprom.llm.clients import _with_retries, is_local_base_url
from nesyprom.runner import build_caller

SCHEMA: Mapping[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}
FAKE_KEY = "sk-test-not-a-secret"
KEY_ENV = "MIND_TEST_FAKE_KEY"
OK_REPLY = {
    "choices": [{"message": {"content": '{"answer": "4"}'}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
}


def _http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return urllib.error.HTTPError(
        "https://x",
        code,
        "err",
        headers,
        io.BytesIO(b"detail"),  # type: ignore[arg-type]
    )


def _request(seed: int = 0, role: str = "t.role") -> LLMRequest:
    return LLMRequest(system="sys", user="2+2?", schema=SCHEMA, seed=seed, role=role)


def _licensed_config(llm: dict[str, Any]) -> dict[str, Any]:
    return {"dataset": {"name": "daic_woz"}, "llm": llm}


class LicenceGuardTests(unittest.TestCase):
    def _local(self, base_url: str, **extra: Any) -> dict[str, Any]:
        return {"provider": "local_openai", "model": "m", "base_url": base_url, **extra}

    def test_allows_ollama_for_licensed_data(self) -> None:
        caller = build_caller(_licensed_config({"provider": "ollama", "model": "m"}))
        self.assertIsInstance(caller, StructuredCaller)

    def test_allows_local_openai_on_localhost(self) -> None:
        caller = build_caller(_licensed_config(self._local("http://localhost:8000/v1")))
        self.assertIn("localhost", caller.model_id)

    def test_allows_local_openai_on_rfc1918_and_loopback_addresses(self) -> None:
        for url in (
            "http://10.1.2.3:8000/v1",
            "http://172.20.0.5:8000/v1",
            "http://192.168.1.9:8000/v1",
            "http://127.0.0.2:8000/v1",
            "http://[::1]:8000/v1",
        ):
            with self.subTest(url=url):
                build_caller(_licensed_config(self._local(url)))

    def test_allows_local_openai_on_allow_listed_host(self) -> None:
        cfg = _licensed_config(
            self._local(
                "http://reader-host.example/v1", local_hosts=["reader-host.example"]
            )
        )
        build_caller(cfg)

    def test_refuses_local_openai_on_public_host(self) -> None:
        cfg = _licensed_config(self._local("https://api.together.xyz/v1"))
        with self.assertRaisesRegex(RuntimeError, "EULA"):
            build_caller(cfg)

    def test_refuses_lookalike_and_public_addresses(self) -> None:
        self.assertFalse(is_local_base_url("http://localhost.example.com/v1"))
        self.assertFalse(is_local_base_url("http://8.8.8.8/v1"))
        self.assertFalse(is_local_base_url("http://172.32.0.1/v1"))
        self.assertFalse(is_local_base_url("http://reader-host.example/v1"))

    def test_refuses_together_for_licensed_data(self) -> None:
        cfg = _licensed_config({"provider": "together", "model": "m"})
        with self.assertRaisesRegex(RuntimeError, "EULA"):
            build_caller(cfg)

    def test_allows_together_when_hosted_flag_is_set(self) -> None:
        cfg = _licensed_config(
            {
                "provider": "together",
                "model": "m",
                "api_key_env": KEY_ENV,
                "allow_hosted_for_licensed_data": True,
            }
        )
        with mock.patch.dict(os.environ, {KEY_ENV: FAKE_KEY}):
            caller = build_caller(cfg)
        self.assertIn("together", caller.model_id)


class RetryTests(unittest.TestCase):
    def test_retries_429_and_honours_retry_after(self) -> None:
        replies: list[Any] = [_http_error(429, "7"), OK_REPLY]
        sleeps: list[float] = []

        def fake_post(*_: Any) -> dict[str, Any]:
            item = replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return dict(item)

        with mock.patch("nesyprom.llm.clients.time.sleep", sleeps.append):
            out = _with_retries(lambda: fake_post(), attempts=5)
        self.assertEqual(out["choices"][0]["message"]["content"], '{"answer": "4"}')
        self.assertEqual(sleeps, [7.0])

    def test_retries_timeouts_until_attempts_exhausted(self) -> None:
        calls: list[int] = []

        def always_timeout() -> dict[str, Any]:
            calls.append(1)
            raise TimeoutError("timed out")

        with (
            mock.patch("nesyprom.llm.clients.time.sleep"),
            self.assertRaises(TimeoutError),
        ):
            _with_retries(always_timeout, attempts=3)
        self.assertEqual(len(calls), 3)

    def test_does_not_retry_other_4xx(self) -> None:
        calls: list[int] = []

        def bad_request() -> dict[str, Any]:
            calls.append(1)
            raise _http_error(400)

        with (
            mock.patch("nesyprom.llm.clients.time.sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "HTTP 400"),
        ):
            _with_retries(bad_request, attempts=5)
        self.assertEqual(len(calls), 1)
        sleep.assert_not_called()

    def test_backoff_is_exponential_jittered_and_capped(self) -> None:
        sleeps: list[float] = []

        def fail() -> dict[str, Any]:
            raise _http_error(503)

        with (
            mock.patch("nesyprom.llm.clients.time.sleep", sleeps.append),
            self.assertRaises(RuntimeError),
        ):
            _with_retries(fail, attempts=6, base_delay=2.0, cap=5.0)
        self.assertEqual(len(sleeps), 5)
        for attempt, wait in enumerate(sleeps):
            bound = min(5.0, 2.0 * 2**attempt)
            self.assertGreaterEqual(wait, bound * 0.5)
            self.assertLessEqual(wait, bound)


class ConcurrencyTests(unittest.TestCase):
    def _client(self, max_concurrency: int) -> OpenAICompatibleClient:
        return OpenAICompatibleClient(
            "m", api_key=FAKE_KEY, max_concurrency=max_concurrency
        )

    def test_caps_in_flight_requests_across_threads(self) -> None:
        lock = threading.Lock()
        state = {"now": 0, "peak": 0}

        def slow_post(*_: Any) -> dict[str, Any]:
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.02)
            with lock:
                state["now"] -= 1
            return dict(OK_REPLY)

        client = self._client(max_concurrency=2)
        with mock.patch.object(clients_mod, "_post_json", slow_post):
            threads = [
                threading.Thread(target=client.complete, args=(_request(seed=i),))
                for i in range(8)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
        self.assertEqual(state["peak"], 2)

    def test_cache_hit_does_not_take_a_slot(self) -> None:
        client = self._client(max_concurrency=1)
        with tempfile.TemporaryDirectory() as tmp:
            cached = CachedClient(client, os.path.join(tmp, "c.sqlite"))
            with mock.patch.object(
                clients_mod, "_post_json", lambda *_: dict(OK_REPLY)
            ):
                cached.complete(_request())
            client._slots.acquire()  # simulate the only slot being busy
            try:
                outcome: list[bool] = []
                worker = threading.Thread(
                    target=lambda: outcome.append(cached.complete(_request()).cached)
                )
                worker.start()
                worker.join(timeout=5)
                self.assertFalse(worker.is_alive(), "cache hit blocked on the slot")
                self.assertEqual(outcome, [True])
            finally:
                client._slots.release()
            cached.close()


class RequestBodyTests(unittest.TestCase):
    def _capture(self, provider_cfg: dict[str, Any]) -> dict[str, Any]:
        seen: dict[str, Any] = {}

        def fake_post(url: str, body: Mapping[str, Any], *_: Any) -> dict[str, Any]:
            seen.update(body)
            seen["_url"] = url
            return dict(OK_REPLY)

        client = build_client(provider_cfg)
        with mock.patch.object(clients_mod, "_post_json", fake_post):
            client.complete(_request(seed=5))
        return seen

    def test_extra_body_is_merged_for_together_and_local_openai(self) -> None:
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
        with mock.patch.dict(os.environ, {KEY_ENV: FAKE_KEY}):
            together = self._capture(
                {
                    "provider": "together",
                    "model": "m",
                    "api_key_env": KEY_ENV,
                    "extra_body": extra,
                }
            )
        local = self._capture(
            {
                "provider": "local_openai",
                "model": "m",
                "base_url": "http://localhost:8000/v1",
                "extra_body": extra,
            }
        )
        for body in (together, local):
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(
                (body["temperature"], body["max_tokens"], body["seed"]), (0.0, 700, 5)
            )

    def test_local_openai_needs_no_key_and_sends_no_auth(self) -> None:
        seen: dict[str, Any] = {}

        def fake_post(
            url: str,
            body: Mapping[str, Any],
            headers: Mapping[str, str],
            timeout: float,
        ) -> dict[str, Any]:
            seen["headers"] = dict(headers)
            return dict(OK_REPLY)

        client = build_client(
            {
                "provider": "local_openai",
                "model": "m",
                "base_url": "http://localhost:8000/v1",
            }
        )
        with mock.patch.object(clients_mod, "_post_json", fake_post):
            client.complete(_request())
        self.assertEqual(seen["headers"], {})

    def test_local_openai_requires_base_url(self) -> None:
        with self.assertRaisesRegex(ValueError, "base_url"):
            build_client({"provider": "local_openai", "model": "m"})

    def test_cache_key_includes_extra_body_and_omits_secret(self) -> None:
        plain = OpenAICompatibleClient("m", api_key=FAKE_KEY)
        thinking_off = OpenAICompatibleClient(
            "m",
            api_key=FAKE_KEY,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertNotEqual(plain.model_id, thinking_off.model_id)
        self.assertNotEqual(
            _request().cache_key(plain.model_id),
            _request().cache_key(thinking_off.model_id),
        )
        self.assertNotIn(FAKE_KEY, plain.model_id + thinking_off.model_id)


class ReplyTests(unittest.TestCase):
    def test_reasoning_only_reply_fails_with_enable_thinking_hint(self) -> None:
        reply = {
            "choices": [
                {
                    "message": {"content": "", "reasoning_content": "SECRET THOUGHTS"},
                    "finish_reason": "length",
                }
            ]
        }
        client = OpenAICompatibleClient("m", api_key=FAKE_KEY)
        with (
            mock.patch.object(clients_mod, "_post_json", lambda *_: reply),
            self.assertRaises(RuntimeError) as ctx,
        ):
            client.complete(_request())
        self.assertIn("enable_thinking", str(ctx.exception))
        self.assertNotIn("SECRET", str(ctx.exception))


class LedgerTests(unittest.TestCase):
    def test_ledger_records_model_and_decoding_params_sent(self) -> None:
        scripted = ScriptedClient(lambda req: {"answer": "4"}, model="fake")
        ledger = CallLedger()
        caller = StructuredCaller(scripted, ledger)
        caller.call(_request(seed=3), record_id="r1", criterion_id="c1")
        (row,) = ledger.rows
        self.assertEqual(row.model_id, "scripted:fake")
        self.assertEqual((row.temperature, row.max_tokens, row.seed), (0.0, 700, 3))
        self.assertIsNone(row.retry_seed)

    def test_ledger_records_corrective_retry_seed(self) -> None:
        replies = iter(["not json", '{"answer": "4"}'])
        scripted = ScriptedClient(lambda req: next(replies), model="fake")
        ledger = CallLedger()
        StructuredCaller(scripted, ledger).call(_request(seed=3), record_id="r1")
        (row,) = ledger.rows
        self.assertTrue(row.retried)
        self.assertEqual(row.retry_seed, 4)


if __name__ == "__main__":
    unittest.main()
