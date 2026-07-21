"""Confusion-Aware Few-Shot Memory - learns from prediction errors to help discriminate.

Unlike fewshot_all which blindly uses all examples, this system:
1. Tracks which labels get confused with each other during training
2. Builds a confusion map of commonly misclassified pairs
3. At prediction time, injects discrimination tips for confused label pairs
4. Uses ALL training examples as context (like fewshot_all) plus confusion guidance

This targets exploitation axis (A: Prompt template) by adding a novel
discrimination-aware prompt structure that explicitly teaches the model
about common confusion patterns.

Combines:
- Example storage from fewshot_all (proven best baseline)
- Confusion map tracking from error analysis (novel mechanism)
- Discrimination tip injection in prompt (novel prompt architecture)
"""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_TIPS = 5

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{discrimination_section}
{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
{discrimination_instruction}
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class ConfusionAwareFewshot(MemorySystem):
    """Few-shot memory with confusion-map-based discrimination tips."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        # confusion_map[correct_label][predicted_label] = count
        self.confusion_map: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._all_labels_seen: set[str] = set()

    def _get_discrimination_tips(self, labels_in_context: list[str]) -> list[str]:
        """Generate discrimination tips for commonly confused label pairs."""
        tips = []
        seen_pairs = set()

        for label in labels_in_context:
            if label not in self.confusion_map:
                continue
            # Sort by confusion frequency
            confused_labels = sorted(
                self.confusion_map[label].items(),
                key=lambda x: -x[1]
            )
            for confused_label, count in confused_labels:
                if count < 1:  # Only include pairs with at least 1 confusion
                    continue
                pair_key = tuple(sorted([label, confused_label]))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                tips.append(
                    f"- '{pair_key[0]}' vs '{pair_key[1]}': commonly confused. "
                    f"Pay close attention to distinguishing features."
                )
                if len(tips) >= MAX_TIPS:
                    return tips
        return tips

    def _get_all_labels_from_examples(self) -> list[str]:
        """Get unique labels from stored examples."""
        labels = set()
        for ex in self.examples:
            labels.add(ex["target"])
        return list(labels)

    def _format_examples_section(self, seed: int | None = None) -> str:
        """Format examples as few-shot demonstrations, respecting global char limit."""
        if not self.examples:
            return ""

        if seed is not None and len(self.examples) > 50:
            rng = random.Random(seed)
            to_use = rng.sample(self.examples, 50)
        else:
            to_use = self.examples[-50:]
            if seed is not None:
                rng = random.Random(seed)
                to_use = list(to_use)
                rng.shuffle(to_use)

        parts = []
        total_chars = 0
        for ex in to_use:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total_chars += len(part) + 2

        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        examples_section = self._format_examples_section(seed=seed)

        # Get labels present in current context
        labels_in_context = self._get_all_labels_from_examples()

        # Generate discrimination tips from confusion map
        tips = self._get_discrimination_tips(labels_in_context)

        if tips:
            discrimination_section = (
                "**Common Confusion Pairs to Watch For:**\n"
                + "\n".join(tips)
                + "\n"
            )
            discrimination_instruction = (
                "- Be especially careful to distinguish between the "
                "commonly confused categories listed above"
            )
        else:
            discrimination_section = ""
            discrimination_instruction = (
                "- Pay attention to which category/label the problem belongs to"
            )

        prompt = PROMPT_TEMPLATE.format(
            discrimination_section=discrimination_section,
            examples_section=examples_section,
            input=input,
            discrimination_instruction=discrimination_instruction,
        )

        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")

        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "num_confusion_pairs": sum(len(v) for v in self.confusion_map.values()),
            "num_tips": len(tips),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        """Learn from batch: store examples AND update confusion map."""
        for r in batch_results:
            # Store the example (like fewshot_all)
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
            self._all_labels_seen.add(r["ground_truth"])

            # Track confusion if prediction was wrong
            if not r["was_correct"] and r["prediction"]:
                predicted = r["prediction"].strip()
                ground_truth = r["ground_truth"].strip()
                if predicted != ground_truth:
                    self.confusion_map[ground_truth][predicted] += 1
                    self.confusion_map[predicted][ground_truth] += 1

    def get_context_length(self) -> int:
        return len(self._format_examples_section())

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
            "confusion_map": {
                k: dict(v) for k, v in self.confusion_map.items()
            },
            "all_labels_seen": list(self._all_labels_seen),
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._all_labels_seen = set(data.get("all_labels_seen", []))
        self.confusion_map = defaultdict(lambda: defaultdict(int))
        for k, v in data.get("confusion_map", {}).items():
            for k2, v2 in v.items():
                self.confusion_map[k][k2] = v2
