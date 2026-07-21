from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from text_classification import llm as llm_module


class LLMConfigTests(unittest.TestCase):
    def test_custom_api_base_keeps_16384_default(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(llm_module, "CACHE_DIR", Path(tmp)),
        ):
            llm = llm_module.LLM(
                model="custom-model",
                api_base="http://localhost:8000/v1",
                max_workers=1,
            )
            try:
                self.assertEqual(llm.max_tokens, 16384)
                self.assertEqual(llm._model_kwargs["max_tokens"], 16384)
            finally:
                llm.__exit__()

    def test_local_helper_defaults_to_16384(self) -> None:
        parameter = inspect.signature(llm_module.make_local_llm).parameters[
            "max_tokens"
        ]
        self.assertEqual(parameter.default, 16384)

    def test_cache_namespace_separates_samples_without_reaching_provider(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(llm_module, "CACHE_DIR", Path(tmp)),
        ):
            provider = llm_module.ProviderLLM(
                model="custom-model",
                api_base="http://localhost:8000/v1",
                max_concurrent=1,
            )
            calls = []

            def fake_call(prompt, system_prompt, kwargs):
                calls.append(dict(kwargs))
                return {
                    "content": f"response-{len(calls)}",
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "cost": 0.0,
                }

            try:
                with patch.object(provider, "_call_completion", side_effect=fake_call):
                    first = provider.generate("same", _cache_namespace="sample:0")
                    second = provider.generate("same", _cache_namespace="sample:1")
                    cached = provider.generate("same", _cache_namespace="sample:0")
            finally:
                provider.__exit__()

        self.assertEqual(first, [["response-1"]])
        self.assertEqual(second, [["response-2"]])
        self.assertEqual(cached, [["response-1"]])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all("_cache_namespace" not in kwargs for kwargs in calls))


if __name__ == "__main__":
    unittest.main()
