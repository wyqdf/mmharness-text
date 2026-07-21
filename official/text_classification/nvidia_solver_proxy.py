"""Local OpenAI-compatible gateway for a rotating NVIDIA API-key pool.

The solver keeps talking to one /v1/chat/completions endpoint.  This gateway
owns key selection, cross-process concurrency, cooldowns, and key failover.
Secrets are never included in logs or health responses.
"""

from __future__ import annotations

import argparse
import http.client
import json
import logging
import math
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable


LOGGER = logging.getLogger("nvidia-solver-proxy")
RETRYABLE_HTTP_STATUSES = {408, 409, 429, 500, 502, 503, 504}
AUTH_HTTP_STATUSES = {401, 403}
MAX_REQUEST_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class KeyLease:
    slot: int
    key: str


@dataclass
class _KeyState:
    key: str
    inflight: int = 0
    cooldown_until: float = 0.0
    disabled: bool = False
    failures: int = 0


class SlidingWindowKeyPool:
    """Thread-safe sliding window over keys with per-key concurrency limits."""

    def __init__(
        self,
        keys: list[str],
        *,
        active_count: int = 5,
        rotation_seconds: float = 60.0,
        total_concurrency: int = 30,
        default_rate_limit_cooldown: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not keys:
            raise ValueError("at least one NVIDIA key is required")
        if len(set(keys)) != len(keys):
            raise ValueError("NVIDIA keys must be unique")
        if active_count < 1 or active_count > len(keys):
            raise ValueError("active_count must be between 1 and the key count")
        if rotation_seconds <= 0:
            raise ValueError("rotation_seconds must be positive")
        if total_concurrency < 1:
            raise ValueError("total_concurrency must be positive")

        self._states = [_KeyState(key=key) for key in keys]
        self.active_count = active_count
        self.rotation_seconds = float(rotation_seconds)
        self.total_concurrency = total_concurrency
        self.per_key_concurrency = math.ceil(total_concurrency / active_count)
        self.default_rate_limit_cooldown = default_rate_limit_cooldown
        self._clock = clock
        self._started = clock()
        self._cursor = 0
        self._condition = threading.Condition()

    def _window_number_unlocked(self, now: float) -> int:
        return int((now - self._started) // self.rotation_seconds)

    def _active_indices_unlocked(self, now: float) -> list[int]:
        start = self._window_number_unlocked(now) % len(self._states)
        return [
            (start + offset) % len(self._states)
            for offset in range(self.active_count)
        ]

    def active_slots(self) -> list[int]:
        with self._condition:
            return [
                index + 1
                for index in self._active_indices_unlocked(self._clock())
            ]

    def acquire(
        self,
        *,
        exclude_slots: set[int] | None = None,
        timeout: float | None = 30.0,
    ) -> KeyLease | None:
        excluded = exclude_slots or set()
        deadline = None if timeout is None else self._clock() + max(0.0, timeout)

        with self._condition:
            while True:
                now = self._clock()
                active = self._active_indices_unlocked(now)
                for offset in range(len(active)):
                    position = (self._cursor + offset) % len(active)
                    index = active[position]
                    state = self._states[index]
                    slot = index + 1
                    if slot in excluded:
                        continue
                    if state.disabled or state.cooldown_until > now:
                        continue
                    if state.inflight >= self.per_key_concurrency:
                        continue
                    state.inflight += 1
                    self._cursor = (position + 1) % len(active)
                    return KeyLease(slot=slot, key=state.key)

                if deadline is not None and now >= deadline:
                    return None

                wait_for = 0.25
                future_cooldowns = [
                    self._states[index].cooldown_until - now
                    for index in active
                    if not self._states[index].disabled
                    and self._states[index].cooldown_until > now
                ]
                if future_cooldowns:
                    wait_for = min(wait_for, max(0.01, min(future_cooldowns)))
                if deadline is not None:
                    wait_for = min(wait_for, max(0.01, deadline - now))
                self._condition.wait(wait_for)

    def release(
        self,
        lease: KeyLease,
        *,
        outcome: str,
        retry_after: float | None = None,
    ) -> None:
        with self._condition:
            state = self._states[lease.slot - 1]
            state.inflight = max(0, state.inflight - 1)
            now = self._clock()

            if outcome == "success":
                state.failures = 0
            elif outcome == "rate_limit":
                state.failures += 1
                cooldown = max(
                    self.default_rate_limit_cooldown,
                    float(retry_after or 0.0),
                )
                state.cooldown_until = max(state.cooldown_until, now + cooldown)
            elif outcome == "auth":
                state.failures += 1
                state.disabled = True
            elif outcome == "transient":
                state.failures += 1
                cooldown = min(30.0, float(2 ** min(state.failures, 5)))
                state.cooldown_until = max(state.cooldown_until, now + cooldown)

            self._condition.notify_all()

    def snapshot(self) -> dict:
        with self._condition:
            now = self._clock()
            active = self._active_indices_unlocked(now)
            return {
                "key_count": len(self._states),
                "active_slots": [index + 1 for index in active],
                "window_number": self._window_number_unlocked(now),
                "rotation_seconds": self.rotation_seconds,
                "total_concurrency": self.total_concurrency,
                "per_key_concurrency": self.per_key_concurrency,
                "inflight": sum(state.inflight for state in self._states),
                "disabled_slots": [
                    index + 1
                    for index, state in enumerate(self._states)
                    if state.disabled
                ],
                "cooldown_slots": [
                    index + 1
                    for index, state in enumerate(self._states)
                    if state.cooldown_until > now
                ],
            }


@dataclass(frozen=True)
class ProxyResponse:
    status: int
    headers: dict[str, str]
    body: bytes


class NvidiaSolverGateway:
    def __init__(
        self,
        pool: SlidingWindowKeyPool,
        *,
        upstream_base: str = "https://integrate.api.nvidia.com/v1",
        upstream_model: str = "openai/gpt-oss-120b",
        timeout: float = 180.0,
        max_attempts: int = 3,
        queue_timeout: float = 180.0,
    ) -> None:
        self.pool = pool
        self.upstream_url = upstream_base.rstrip("/") + "/chat/completions"
        self.upstream_model = upstream_model
        self.timeout = timeout
        self.max_attempts = max(1, min(max_attempts, pool.active_count))
        self.queue_timeout = queue_timeout
        self._global_slots = threading.BoundedSemaphore(pool.total_concurrency)
        self._metrics_lock = threading.Lock()
        self._metrics: Counter[str] = Counter()
        self._request_id = 0

    def _next_request_id(self) -> int:
        with self._metrics_lock:
            self._request_id += 1
            return self._request_id

    def _record(self, name: str) -> None:
        with self._metrics_lock:
            self._metrics[name] += 1

    @staticmethod
    def _json_response(status: int, message: str) -> ProxyResponse:
        body = json.dumps(
            {"error": {"message": message, "type": "proxy_error"}}
        ).encode("utf-8")
        return ProxyResponse(
            status=status,
            headers={"Content-Type": "application/json", "Retry-After": "2"},
            body=body,
        )

    @staticmethod
    def _retry_after(headers) -> float | None:
        value = headers.get("Retry-After") if headers is not None else None
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _validate_success(body: bytes) -> None:
        payload = json.loads(body.decode("utf-8"))
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("response has no choices")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ValueError("response has no message")

    def forward(self, raw_body: bytes) -> ProxyResponse:
        request_id = self._next_request_id()
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return self._json_response(400, "request body must be valid JSON")
        if not isinstance(payload, dict):
            return self._json_response(400, "request body must be a JSON object")
        if payload.get("stream"):
            return self._json_response(400, "streaming is not supported by this gateway")

        payload["model"] = self.upstream_model
        upstream_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        if not self._global_slots.acquire(timeout=self.queue_timeout):
            self._record("queue_timeout")
            return self._json_response(429, "solver concurrency queue timed out")

        tried_slots: set[int] = set()
        last_kind = "unavailable"
        try:
            for attempt in range(1, self.max_attempts + 1):
                lease = self.pool.acquire(
                    exclude_slots=tried_slots,
                    timeout=self.queue_timeout,
                )
                if lease is None:
                    last_kind = "no_active_key"
                    break
                tried_slots.add(lease.slot)
                started = time.monotonic()
                request = urllib.request.Request(
                    self.upstream_url,
                    data=upstream_body,
                    headers={
                        "Authorization": f"Bearer {lease.key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                        "User-Agent": "meta-harness-nvidia-proxy/1",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        response_body = response.read()
                        status = int(response.status)
                        content_type = response.headers.get(
                            "Content-Type", "application/json"
                        )
                    self._validate_success(response_body)
                    self.pool.release(lease, outcome="success")
                    self._record("success")
                    LOGGER.info(
                        "request=%s slot=%s attempt=%s status=%s elapsed=%.2fs",
                        request_id,
                        lease.slot,
                        attempt,
                        status,
                        time.monotonic() - started,
                    )
                    return ProxyResponse(
                        status=status,
                        headers={"Content-Type": content_type},
                        body=response_body,
                    )
                except urllib.error.HTTPError as exc:
                    response_body = exc.read()
                    status = int(exc.code)
                    last_kind = f"http_{status}"
                    if status in AUTH_HTTP_STATUSES:
                        outcome = "auth"
                    elif status == 429:
                        outcome = "rate_limit"
                    elif status in RETRYABLE_HTTP_STATUSES:
                        outcome = "transient"
                    else:
                        outcome = "other"
                    self.pool.release(
                        lease,
                        outcome=outcome,
                        retry_after=self._retry_after(exc.headers),
                    )
                    self._record(last_kind)
                    LOGGER.warning(
                        "request=%s slot=%s attempt=%s status=%s elapsed=%.2fs",
                        request_id,
                        lease.slot,
                        attempt,
                        status,
                        time.monotonic() - started,
                    )
                    if status not in RETRYABLE_HTTP_STATUSES | AUTH_HTTP_STATUSES:
                        return ProxyResponse(
                            status=status,
                            headers={"Content-Type": "application/json"},
                            body=response_body,
                        )
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    ssl.SSLError,
                    ConnectionError,
                    http.client.IncompleteRead,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    ValueError,
                ) as exc:
                    last_kind = type(exc).__name__
                    self.pool.release(lease, outcome="transient")
                    self._record("transient_error")
                    LOGGER.warning(
                        "request=%s slot=%s attempt=%s error=%s elapsed=%.2fs",
                        request_id,
                        lease.slot,
                        attempt,
                        type(exc).__name__,
                        time.monotonic() - started,
                    )
        finally:
            self._global_slots.release()

        self._record("exhausted")
        return self._json_response(
            429,
            f"NVIDIA key pool temporarily unavailable ({last_kind})",
        )

    def snapshot(self) -> dict:
        data = self.pool.snapshot()
        with self._metrics_lock:
            data["requests"] = self._request_id
            data["metrics"] = dict(self._metrics)
        data["upstream_model"] = self.upstream_model
        data["max_attempts"] = self.max_attempts
        return data


class ProxyHandler(BaseHTTPRequestHandler):
    gateway: NvidiaSolverGateway
    server_version = "MetaHarnessNvidiaProxy/1"

    def _write(self, response: ProxyResponse) -> None:
        self.send_response(response.status)
        for name, value in response.headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(response.body)))
        self.end_headers()
        self.wfile.write(response.body)

    def do_GET(self) -> None:
        if self.path.rstrip("/") in {"/health", "/stats"}:
            body = json.dumps(self.gateway.snapshot(), sort_keys=True).encode("utf-8")
            self._write(
                ProxyResponse(200, {"Content-Type": "application/json"}, body)
            )
            return
        if self.path.rstrip("/") == "/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.gateway.upstream_model,
                            "object": "model",
                            "owned_by": "nvidia",
                        }
                    ],
                }
            ).encode("utf-8")
            self._write(
                ProxyResponse(200, {"Content-Type": "application/json"}, body)
            )
            return
        self._write(self.gateway._json_response(404, "not found"))

    def do_POST(self) -> None:
        if self.path.rstrip("/") not in {
            "/v1/chat/completions",
            "/chat/completions",
        }:
            self._write(self.gateway._json_response(404, "not found"))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._write(self.gateway._json_response(400, "invalid Content-Length"))
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._write(self.gateway._json_response(413, "invalid request size"))
            return
        self._write(self.gateway.forward(self.rfile.read(length)))

    def log_message(self, fmt: str, *args) -> None:
        LOGGER.debug("client=%s " + fmt, self.client_address[0], *args)


class ProxyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def load_keys(path: str | Path | None = None) -> list[str]:
    if path:
        raw = Path(path).expanduser().read_text(encoding="utf-8")
    else:
        raw = os.environ.get("NVIDIA_API_KEYS", "")
    keys = [item.strip() for item in raw.replace(",", "\n").splitlines() if item.strip()]
    if not keys:
        raise ValueError("no NVIDIA keys found")
    if any(not key.startswith("nvapi-") for key in keys):
        raise ValueError("every NVIDIA key must start with nvapi-")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate NVIDIA keys found")
    return keys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keys-file",
        default=os.environ.get("NVIDIA_KEYS_FILE"),
        help="One NVIDIA key per line; defaults to NVIDIA_KEYS_FILE",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=29173)
    parser.add_argument("--active-count", type=int, default=5)
    parser.add_argument("--rotation-seconds", type=float, default=60.0)
    parser.add_argument("--total-concurrency", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--upstream-base", default="https://integrate.api.nvidia.com/v1"
    )
    parser.add_argument("--upstream-model", default="openai/gpt-oss-120b")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    keys = load_keys(args.keys_file)
    pool = SlidingWindowKeyPool(
        keys,
        active_count=args.active_count,
        rotation_seconds=args.rotation_seconds,
        total_concurrency=args.total_concurrency,
    )
    gateway = NvidiaSolverGateway(
        pool,
        upstream_base=args.upstream_base,
        upstream_model=args.upstream_model,
        timeout=args.timeout,
        max_attempts=args.max_attempts,
    )
    ProxyHandler.gateway = gateway
    server = ProxyHTTPServer((args.host, args.port), ProxyHandler)
    LOGGER.info(
        "listening=http://%s:%s/v1 keys=%s active=%s rotation=%ss total_concurrency=%s per_key=%s",
        args.host,
        args.port,
        len(keys),
        pool.active_slots(),
        args.rotation_seconds,
        args.total_concurrency,
        pool.per_key_concurrency,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
