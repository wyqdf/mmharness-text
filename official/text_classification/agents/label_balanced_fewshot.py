"""Label-Balanced Few-Shot Memory - ensures equal label representation.

Unlike fewshot_all which uses random sampling (biasing toward frequent labels),
this system:
1. Maintains per-label buckets during training
2. Allocates context budget equally across labels (stratified sampling)
3. Prioritizes rare labels that would otherwise be underrepresented

This targets exploration axis (C: Selection algorithm) by replacing random
sampling with label-stratified selection.
"""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- Pay attention to which category/label the problem belongs to
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class LabelBalancedFewshot(MemorySystem):
    """Few-shot memory with label-stratified sampling."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []  # fallback order

    def _format_examples_section(self, seed: int | None = None) -> str:
        """Format examples with balanced label representation."""
        if not self.all_examples:
            return ""

        rng = random.Random(seed) if seed is not None else random.Random(42)

        # Calculate per-label budget
        labels = list(self.label_buckets.keys())
        if not labels:
            return ""

        # Allocate chars per label equally
        chars_per_label = MAX_CHARS // len(labels)

        selected = []
        total_chars = 0

        # Round-robin through labels, picking examples that fit budget
        for label in labels:
            bucket = self.label_buckets[label]
            if not bucket:
                continue

            # Shuffle bucket for diversity
            bucket_copy = list(bucket)
            rng.shuffle(bucket_copy)

            label_chars = 0
            for ex in bucket_copy:
                question = ex.get("raw_question", ex["input"])
                part = f"Q: {question}\nA: {ex['target']}"
                if label_chars + len(part) > chars_per_label:
                    break
                selected.append(part)
                label_chars += len(part) + 2
                total_chars += len(part) + 2

            if total_chars >= MAX_CHARS:
                break

        # Shuffle final order to avoid label clustering
        rng.shuffle(selected)

        return "\n\n".join(selected)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        examples_section = self._format_examples_section(seed=seed)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = r["ground_truth"]
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.label_buckets[label].append(ex)
            self.all_examples.append(ex)

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
