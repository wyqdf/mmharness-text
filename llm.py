"""LLM callable protocol used by harness memory systems."""

from __future__ import annotations

from typing import Protocol


class LLMCallable(Protocol):
    """Protocol for LLM call functions."""

    def __call__(self, prompt: str) -> str: ...
