"""Per-node evolution memory (Meta-Meta-Harness METHOD.md §2.3 / §3.1).

Each node (harness commit) carries one generated summary, stored only in
``git notes --ref=memory`` -- no extra files:

    {
        "summary": "<= 200-word story of how this node evolved from root, "
                   "ending with per-dimension strengths/weaknesses>"
    }

The summary is generated **incrementally**: ``child.summary = parent.summary +
one sentence`` about this edge's (diff gist, delta_r). Generation uses the model
in ``model/config.toml [memory_llm]`` (Claude via the Anthropic Messages API). If
the model call fails for any reason, a deterministic template is used instead, so
memory generation NEVER blocks or fails a harness run.

Edges (diff, delta_r) themselves are NOT stored -- they are derived on demand
from git (``git diff parent..child`` and ``child.r_vec - parent.r_vec``). Only
the memory summary, which git cannot recompute, lives in a note.
"""

from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


CONFIG_PATH = Path(__file__).resolve().parents[1] / "model" / "config.toml"
SUMMARY_WORD_CAP = 200
DIFF_GIST_CHARS = 800
_RETRY_HTTP_STATUS = {429, 500, 502, 503, 504}


# --------------------------------------------------------------------------- #
# Config                                                                       #
# --------------------------------------------------------------------------- #
def _load_memory_llm_config(config_path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Read the [memory_llm] block; fall back to [proposer] if absent."""
    try:
        with open(config_path, "rb") as handle:
            config = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    block = config.get("memory_llm") or config.get("proposer") or {}
    return dict(block)


# --------------------------------------------------------------------------- #
# Minimal Anthropic Messages client (no extra deps)                            #
# --------------------------------------------------------------------------- #
def _call_anthropic(
    prompt: str,
    *,
    model: str,
    base_url: str,
    auth_token: str,
    max_tokens: int = 512,
    timeout: int = 120,
    max_retries: int = 3,
) -> str:
    """Call the Anthropic-compatible Messages API. Raises on failure."""
    url = base_url.rstrip("/") + "/v1/messages"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={
            "content-type": "application/json",
            "x-api-key": auth_token,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    last_error: BaseException | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            blocks = body.get("content") or []
            text = "".join(
                block.get("text", "")
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
            if not text.strip():
                raise RuntimeError("empty memory-model response")
            return text.strip()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in _RETRY_HTTP_STATUS or attempt == max_retries:
                raise
        except (urllib.error.URLError, TimeoutError, ssl.SSLError, ConnectionError, ValueError) as exc:
            last_error = exc
            if attempt == max_retries:
                raise
    raise RuntimeError(f"memory model call failed: {last_error}")


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #
def _cap_words(text: str, cap: int = SUMMARY_WORD_CAP) -> str:
    words = text.split()
    if len(words) <= cap:
        return text.strip()
    return " ".join(words[:cap]).rstrip(",.;:") + " ..."


def _fmt_delta(delta_r: list[float] | None) -> str:
    if not delta_r:
        return "n/a"
    return "[" + ", ".join(f"{d:+.3f}" for d in delta_r) + "]"


def _diff_gist(diff: str) -> str:
    diff = (diff or "").strip()
    if len(diff) <= DIFF_GIST_CHARS:
        return diff
    return diff[:DIFF_GIST_CHARS] + "\n... [truncated] ..."


def _strength_line(dims: list[str] | None, delta_r: list[float] | None) -> str:
    """Deterministic per-dimension strength/weakness line for the fallback."""
    if not dims or not delta_r or len(dims) != len(delta_r):
        return ""
    ups = [dims[i] for i, d in enumerate(delta_r) if d > 0]
    downs = [dims[i] for i, d in enumerate(delta_r) if d < 0]
    parts = []
    if ups:
        parts.append("improved " + ", ".join(ups))
    if downs:
        parts.append("regressed " + ", ".join(downs))
    return "; ".join(parts)


def _template_summary(
    parent_summary: str,
    diff: str,
    delta_r: list[float] | None,
    edge_id: str,
    dims: list[str] | None,
) -> str:
    """Deterministic fallback: parent story + one factual sentence."""
    first_line = ""
    for line in (diff or "").splitlines():
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            first_line = line.strip()[:80]
            break
    gist = first_line or "targeted mechanism change"
    step = f"iter {edge_id}: applied `{gist}` -> delta_r = {_fmt_delta(delta_r)}."
    strength = _strength_line(dims, delta_r)
    if strength:
        step += f" Now {strength} vs parent."
    story = f"{parent_summary.strip()} {step}".strip() if parent_summary.strip() else step
    return _cap_words(story)


def _build_prompt(
    parent_summary: str,
    diff: str,
    delta_r: list[float] | None,
    edge_id: str,
    dims: list[str] | None,
) -> str:
    dim_label = ", ".join(dims) if dims else "each reward dimension"
    parent_block = parent_summary.strip() or "(this is the first evolved node; no parent story yet)"
    return f"""Update a harness's evolution story to include ONE new step.

You are maintaining a running summary of how a harness evolved from the root
baseline to its current form, across a git lineage. Keep it factual and terse.

Parent's story so far:
{parent_block}

New step (edge {edge_id}):
- Diff applied (unified diff, may be truncated):
{_diff_gist(diff)}
- Measured effect on reward vector [{dim_label}]:
  delta_r = {_fmt_delta(delta_r)}

Write the UPDATED full story from root to here. Requirements:
- One paragraph, <= {SUMMARY_WORD_CAP} words.
- Preserve the key prior decisions from the parent's story, then add this step.
- End with one clause stating current strengths/weaknesses per dimension
  ({dim_label}).
- No preamble, no markdown headers, no bullet list. Output only the paragraph."""


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def generate_memory(
    parent_memory: dict[str, Any] | None,
    diff: str,
    delta_r: list[float] | None,
    edge_id: str,
    dims: list[str] | None = None,
    *,
    config_path: str | Path = CONFIG_PATH,
) -> dict[str, Any]:
    """Return the child node's memory ``{"summary": ...}``.

    Incremental: ``child.summary = parent.summary + one step``.

    Never raises. If the memory model is unavailable or errors, a deterministic
    template summary is used so a harness run is never blocked by memory
    generation (METHOD.md §3.1).
    """
    parent_memory = parent_memory or {}
    parent_summary = str(parent_memory.get("summary", "") or "")
    summary: str | None = None
    cfg = _load_memory_llm_config(config_path)
    model = cfg.get("model")
    base_url = cfg.get("base_url")
    auth_token = cfg.get("auth_token")
    auth_token_env = cfg.get("auth_token_env")
    if auth_token_env:
        auth_token = os.environ.get(str(auth_token_env))
    if model and base_url and auth_token:
        try:
            raw = _call_anthropic(
                _build_prompt(parent_summary, diff, delta_r, edge_id, dims),
                model=str(model),
                base_url=str(base_url),
                auth_token=str(auth_token),
            )
            summary = _cap_words(raw)
        except Exception:
            summary = None  # fall through to template

    if not summary:
        summary = _template_summary(parent_summary, diff, delta_r, edge_id, dims)

    return {"summary": summary}
