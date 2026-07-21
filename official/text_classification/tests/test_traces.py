from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from text_classification.inner_loop import (
    evaluate_memory,
    run_inner_loop,
    trace_path_for_result,
    write_prediction_trace,
)
from text_classification.memory_system import MemorySystem


class _TwoCallMemory(MemorySystem):
    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        draft = self.call_llm(f"draft:{input}")
        final = self.call_llm(f"final:{input}")
        return final, {"draft": draft}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        pass

    def get_state(self) -> str:
        return "{}"

    def set_state(self, state: str) -> None:
        pass


class _CountingMemory(MemorySystem):
    def __init__(self, llm=lambda _: "gold"):
        super().__init__(llm)
        self.predict_calls = 0

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        self.predict_calls += 1
        response = self.call_llm(input)
        return response, {}

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        pass

    def get_state(self) -> str:
        return "{}"

    def set_state(self, state: str) -> None:
        pass


class PredictionTraceTests(unittest.TestCase):
    def test_evaluate_memory_captures_complete_multi_call_trace(self) -> None:
        responses = iter(["draft response", "gold"])
        memory = _TwoCallMemory(lambda _: next(responses))

        result = evaluate_memory(
            memory,
            [{"input": "question", "target": "gold"}],
            lambda prediction, target: prediction == target,
            max_workers=1,
        )

        trace = result["predictions"][0]
        self.assertEqual(trace["trace_version"], 2)
        self.assertEqual(trace["index"], 0)
        self.assertEqual(trace["input"], "question")
        self.assertEqual(trace["prediction"], "gold")
        self.assertEqual(trace["target"], "gold")
        self.assertTrue(trace["was_correct"])
        self.assertEqual(trace["metadata"], {"draft": "draft response"})
        self.assertEqual(len(trace["llm_calls"]), 2)
        self.assertEqual(trace["llm_calls"][0]["prompt_text"], "draft:question")
        self.assertEqual(
            trace["llm_calls"][1]["response_text"], "gold"
        )
        self.assertEqual(trace["prompt_text"], "final:question")
        self.assertEqual(trace["response_text"], "gold")
        self.assertEqual(trace["samples_per_example"], 1)
        self.assertEqual(len(trace["samples"]), 1)

    def test_three_samples_support_majority_and_sample_mean(self) -> None:
        responses = iter(
            [
                "draft one",
                "wrong",
                "draft two",
                "gold",
                "draft three",
                "gold",
            ]
        )
        majority = evaluate_memory(
            _TwoCallMemory(lambda _: next(responses)),
            [{"input": "question", "target": "gold"}],
            lambda prediction, target: prediction == target,
            max_workers=1,
            samples_per_example=3,
            aggregation="majority",
        )

        trace = majority["predictions"][0]
        self.assertEqual(trace["prediction"], "gold")
        self.assertEqual(trace["selected_sample_index"], 1)
        self.assertEqual(trace["vote_counts"], {"wrong": 1, "gold": 2})
        self.assertEqual(len(trace["samples"]), 3)
        self.assertEqual((majority["correct"], majority["total"]), (1, 1))

        direct_responses = iter(
            [
                "draft one",
                "wrong",
                "draft two",
                "gold",
                "draft three",
                "gold",
            ]
        )
        direct = evaluate_memory(
            _TwoCallMemory(lambda _: next(direct_responses)),
            [{"input": "question", "target": "gold"}],
            lambda prediction, target: prediction == target,
            max_workers=1,
            samples_per_example=3,
            aggregation="sample_mean",
        )
        self.assertEqual((direct["correct"], direct["total"]), (2, 3))

    def test_offline_loop_returns_val_predictions_for_reuse(self) -> None:
        memory = _CountingMemory()

        result = run_inner_loop(
            memory,
            [{"input": "train", "target": "gold"}],
            lambda prediction, target: prediction == target,
            mode="offline",
            num_epochs=1,
            val_examples=[
                {"input": "val-one", "target": "gold"},
                {"input": "val-two", "target": "gold"},
            ],
            val_samples_per_example=3,
            val_aggregation="sample_mean",
            skip_train_eval=True,
            max_workers=1,
        )

        val_result = result["val_result"]
        self.assertIsNotNone(val_result)
        self.assertEqual(memory.predict_calls, 6)
        self.assertEqual((val_result["correct"], val_result["total"]), (6, 6))
        self.assertEqual(len(val_result["predictions"]), 2)

    def test_samples_are_submitted_concurrently(self) -> None:
        barrier = threading.Barrier(3)

        def llm(_prompt: str) -> str:
            barrier.wait(timeout=1)
            return "gold"

        result = evaluate_memory(
            _CountingMemory(llm),
            [{"input": "question", "target": "gold"}],
            lambda prediction, target: prediction == target,
            max_workers=3,
            samples_per_example=3,
            aggregation="sample_mean",
        )

        self.assertEqual((result["correct"], result["total"]), (3, 3))

    def test_trace_writer_uses_jsonl_and_default_sibling_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result_path = Path(tmp) / "val.json"
            trace_path = trace_path_for_result(result_path)
            records = [
                {"index": 0, "input": "问题一", "prediction": "A"},
                {"index": 1, "input": "问题二", "prediction": "B"},
            ]

            write_prediction_trace(trace_path, records)

            lines = trace_path.read_text().splitlines()
            self.assertEqual(trace_path.name, "val_trace.jsonl")
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), records[0])
            self.assertEqual(json.loads(lines[1]), records[1])


if __name__ == "__main__":
    unittest.main()
