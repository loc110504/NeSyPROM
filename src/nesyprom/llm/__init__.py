"""LLM access layer: structured calls, clients, cache."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from nesyprom.llm.base import (
    CallLedger,
    ChatClient,
    LLMRequest,
    LLMResponse,
    StructuredCaller,
    StructuredCallError,
)
from nesyprom.llm.clients import (
    CachedClient,
    ContextOverflowError,
    OllamaClient,
    OpenAICompatibleClient,
    ScriptedClient,
)

__all__ = [
    "CachedClient",
    "CallLedger",
    "ChatClient",
    "ContextOverflowError",
    "LLMRequest",
    "LLMResponse",
    "OllamaClient",
    "OpenAICompatibleClient",
    "ScriptedClient",
    "StructuredCallError",
    "StructuredCaller",
    "build_client",
]


def build_client(config: Mapping[str, Any]) -> ChatClient:
    """``{"provider": "ollama"|"together"|"local_openai", "model": ..., ...}``

    ``together`` needs ``api_key_env`` (default TOGETHER_API_KEY). ``local_openai``
    needs ``base_url``; its key is optional (``api_key_env`` unset = no auth).
    Both accept ``extra_body``, ``max_retries`` (total attempts, default 5) and
    ``max_concurrency`` (in-flight HTTP requests, default 2).
    """

    provider = config.get("provider", "ollama")
    client: ChatClient
    if provider == "ollama":
        client = OllamaClient(
            model=str(config.get("model", "llama3.1:8b-instruct-q8_0")),
            host=config.get("host"),
            num_ctx=int(config.get("num_ctx", 16384)),
            timeout=float(config.get("timeout", 600.0)),
        )
    elif provider in ("together", "local_openai"):
        local = provider == "local_openai"
        if local and not (config.get("base_url") and config.get("model")):
            raise ValueError("provider 'local_openai' needs llm.base_url and llm.model")
        key_env = (
            config.get("api_key_env")
            if local
            else config.get("api_key_env", "TOGETHER_API_KEY")
        )
        client = OpenAICompatibleClient(
            model=str(
                config.get("model", "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")
            ),
            base_url=str(config.get("base_url", "https://api.together.xyz/v1")),
            api_key_env=None if key_env is None else str(key_env),
            require_key=not local,
            stream=bool(config.get("stream", False)),
            extra_body=config.get("extra_body"),
            max_retries=int(config.get("max_retries", 5)),
            max_concurrency=int(config.get("max_concurrency", 2)),
        )
    else:
        raise ValueError(f"unknown provider {provider!r}")
    cache = config.get("cache")
    if cache:
        client = CachedClient(client, str(cache))
    return client
