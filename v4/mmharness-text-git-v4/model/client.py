"""Central model client used by benchmark and future harness runners.

All provider URLs, model names, and API-key locations live in config.toml.
The exported client is a single callable interface: llm(prompt: str) -> str.
"""

from __future__ import annotations

import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Any

try:
    from openai_harmony import HarmonyEncodingName, Role, load_harmony_encoding
except ImportError:  # pragma: no cover
    HarmonyEncodingName = None
    Role = None
    load_harmony_encoding = None

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


CONFIG_PATH = Path(__file__).with_name("config.toml")
RETRY_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_PROMPT_CHARS = 224_000
MODEL_CLIENT_VERSION = "official-text-gpt-oss-v1"
_HARMONY_ENC = None


def _get_harmony_enc():
    global _HARMONY_ENC
    if load_harmony_encoding is None or HarmonyEncodingName is None:
        return None
    if _HARMONY_ENC is None:
        _HARMONY_ENC = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    return _HARMONY_ENC


def parse_harmony_response(raw_content: str) -> str:
    """Match official text_classification GPT-OSS final-channel extraction."""
    enc = _get_harmony_enc()
    if enc is None or Role is None:
        return raw_content
    try:
        tokens = enc.encode(raw_content, allowed_special="all")
        parsed = enc.parse_messages_from_completion_tokens(
            tokens, role=Role.ASSISTANT, strict=False
        )
        for msg in parsed:
            if msg.channel == "final":
                return "".join(c.text for c in msg.content if hasattr(c, "text"))
        if parsed:
            return "".join(c.text for c in parsed[-1].content if hasattr(c, "text"))
    except Exception:
        pass
    return raw_content


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    api_base: str
    api_key: str
    models: tuple[str, ...]
    weight: int = 1


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def _resolve_api_key(provider: dict[str, Any]) -> str:
    if provider.get("api_key"):
        return str(provider["api_key"])
    env_name = provider.get("api_key_env")
    if env_name:
        value = os.environ.get(str(env_name))
        if value:
            return value
        raise RuntimeError(f"API key environment variable is not set: {env_name}")
    raise RuntimeError(f"Provider {provider.get('name', '<unnamed>')} has no api_key or api_key_env")


def _provider_from_dict(provider: dict[str, Any]) -> ProviderConfig:
    models = tuple(str(model) for model in provider.get("models", []) if str(model))
    if not models:
        raise RuntimeError(f"Provider {provider.get('name', '<unnamed>')} has no models")
    return ProviderConfig(
        name=str(provider.get("name", provider.get("api_base", "provider"))),
        api_base=str(provider["api_base"]).rstrip("/"),
        api_key=_resolve_api_key(provider),
        models=models,
        weight=max(1, int(provider.get("weight", 1))),
    )


class MockLLM:
    """Deterministic LLM for smoke tests."""

    def __init__(
        self,
        answer: str,
        event_logger: Callable[[str], None] | None = None,
    ):
        self.answer = answer
        self.event_logger = event_logger
        self._lock = threading.Lock()
        self._calls = 0

    def __call__(self, prompt: str) -> str:
        with self._lock:
            self._calls += 1
        return json.dumps({"reasoning": "mock", "final_answer": self.answer})

    def get_usage(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self._calls,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "retries": 0,
            }


class RoutedLLM:
    """Thread-safe round-robin router over OpenAI-compatible providers."""

    def __init__(
        self,
        providers: list[ProviderConfig],
        default_model: str,
        temperature: float = 0.0,
        timeout: int = 600,
        max_tokens: int = 16384,
        max_concurrent_requests: int = 24,
        max_retries: int = 5,
        event_logger: Callable[[str], None] | None = None,
    ):
        if not providers:
            raise RuntimeError("No model providers configured")
        self.providers = [
            provider
            for provider in providers
            for _ in range(provider.weight)
        ]
        self.default_model = default_model
        self.temperature = temperature
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.is_gpt_oss = "gpt-oss" in default_model.lower()
        self.max_retries = max(1, max_retries)
        self.event_logger = event_logger
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrent_requests))
        self._lock = threading.Lock()
        self._next_index = 0
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._retries = 0

    def _next_provider(self) -> ProviderConfig:
        with self._lock:
            provider = self.providers[self._next_index % len(self.providers)]
            self._next_index += 1
            return provider

    def _record_success(self, body: dict[str, Any]) -> None:
        usage = body.get("usage") or {}
        input_tokens = int(
            usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        )
        output_tokens = int(
            usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        )
        total_tokens = int(usage.get("total_tokens", 0) or 0)
        if not total_tokens:
            total_tokens = input_tokens + output_tokens
        with self._lock:
            self._calls += 1
            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._total_tokens += total_tokens

    def _record_retry(self, provider: str, attempt: int, error: BaseException) -> None:
        with self._lock:
            self._retries += 1
        if self.event_logger:
            self.event_logger(
                f"provider={provider} attempt={attempt} retrying after {type(error).__name__}: {error}"
            )

    def _record_terminal_error(
        self, provider: str, attempt: int, error: BaseException
    ) -> None:
        if self.event_logger:
            self.event_logger(
                f"provider={provider} attempt={attempt} terminal {type(error).__name__}: {error}"
            )

    def get_usage(self) -> dict[str, int]:
        with self._lock:
            return {
                "calls": self._calls,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "total_tokens": self._total_tokens,
                "retries": self._retries,
            }

    def __call__(self, prompt: str) -> str:
        with self._semaphore:
            provider = self._next_provider()
            model = self.default_model if self.default_model in provider.models else provider.models[0]
            messages = []
            if self.is_gpt_oss:
                messages.append({"role": "system", "content": "Reasoning: medium"})
            messages.append({"role": "user", "content": self._truncate(prompt)})
            payload = {
                "model": model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            data = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                f"{provider.api_base}/chat/completions",
                data=data,
                headers={
                    "Authorization": f"Bearer {provider.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            last_error: BaseException | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        body = json.loads(response.read().decode("utf-8"))
                    self._record_success(body)
                    content = body["choices"][0]["message"].get("content") or ""
                    if self.is_gpt_oss:
                        content = parse_harmony_response(content)
                    return content
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode("utf-8", errors="replace")
                    last_error = RuntimeError(
                        f"LLM request failed via provider={provider.name}: HTTP {exc.code}: {detail}"
                    )
                    retrying = (
                        exc.code in RETRY_HTTP_STATUS_CODES
                        and attempt < self.max_retries
                    )
                    if not retrying:
                        self._record_terminal_error(provider.name, attempt, last_error)
                        raise last_error from exc
                    self._record_retry(provider.name, attempt, last_error)
                except (urllib.error.URLError, TimeoutError, ssl.SSLError, ConnectionError) as exc:
                    last_error = RuntimeError(
                        f"LLM request failed via provider={provider.name}: {type(exc).__name__}: {exc}"
                    )
                    if attempt == self.max_retries:
                        self._record_terminal_error(provider.name, attempt, last_error)
                        raise last_error from exc
                    self._record_retry(provider.name, attempt, last_error)
                time.sleep(2 ** (attempt - 1))
            raise RuntimeError(f"LLM request failed via provider={provider.name}") from last_error

    def _truncate(self, prompt: str) -> str:
        if len(prompt) <= MAX_PROMPT_CHARS:
            return prompt
        half = MAX_PROMPT_CHARS // 2
        return prompt[:half] + "\n\n... [TRUNCATED] ...\n\n" + prompt[-half:]


def build_llm(
    *,
    smoke: bool = False,
    mock_answer: str = "diabetes",
    config_path: str | Path = CONFIG_PATH,
    event_logger: Callable[[str], None] | None = None,
) -> MockLLM | RoutedLLM:
    if smoke:
        return MockLLM(mock_answer, event_logger=event_logger)

    config = load_config(config_path)
    model_cfg = config.get("solver") or config.get("model", {})
    providers = [_provider_from_dict(provider) for provider in config.get("providers", [])]
    return RoutedLLM(
        providers=providers,
        default_model=str(model_cfg.get("model", model_cfg.get("default", "gpt-4o-mini"))),
        temperature=float(model_cfg.get("temperature", 0.0)),
        timeout=int(model_cfg.get("timeout", 600)),
        max_tokens=int(model_cfg.get("max_tokens", 16384)),
        max_concurrent_requests=int(model_cfg.get("max_concurrent_requests", model_cfg.get("max_workers", 24))),
        max_retries=int(model_cfg.get("max_retries", 5)),
        event_logger=event_logger,
    )
