"""Label-Header Few-Shot Memory - organizes ALL examples by label with section headers.

Unlike fewshot_all which presents examples as a flat shuffled list, this system:
1. Groups ALL training examples by their label/category
2. Presents each group under a clear "### Category: <label>" header
3. Preserves all examples (like fewshot_all) — no per-label budget pruning
4. Shuffles order of sections and examples within sections for diversity

This targets exploitation axis (A: Prompt template) by providing a structured
category map that helps the model identify decision boundaries. The headers
create a visual "table of contents" for the label space.

Key mechanism change: The prompt ARCHITECTURE is fundamentally different —
structured label sections vs flat shuffled list. Unlike label_balanced_fewshot
which imposes per-label budgets (losing examples), this preserves ALL examples
but reorganizes them structurally. The innovation is in presentation, not selection.

References: Inspired by chain-of-thought prompting research showing that
structured context improves reasoning. Also relates to category-aware
prompting in classification tasks.
"""

import hashlib
import json
import random
from collections import defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_EXAMPLES = 50

PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.
The examples are organized by category to help you identify the correct answer.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Look at the category labels above and determine which category this problem belongs to
- Follow the patterns shown in the examples for that category
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class LabelHeaderFewshot(MemorySystem):
    """Few-shot memory with label-organized section headers.

    Preserves ALL training examples (like fewshot_all) but organizes them
    by label with clear section headers, giving the model a category map.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []

    def _format_examples_section(self, seed: int | None = None) -> str:
        """Format examples grouped by label with section headers.

        Uses ALL examples (up to MAX_EXAMPLES), organized by label.
        Unlike label_balanced_fewshot, does NOT impose per-label budgets —
        each label gets as many examples as fit within the global MAX_CHARS limit.
        """
        if not self.all_examples:
            return ""

        rng = random.Random(seed) if seed is not None else random.Random(42)

        labels = sorted(self.label_buckets.keys())
        if not labels:
            return ""

        # Shuffle label order for diversity (different queries see different orderings)
        labels_shuffled = list(labels)
        rng.shuffle(labels_shuffled)

        sections = []
        total_chars = 0

        for label in labels_shuffled:
            bucket = self.label_buckets[label]
            if not bucket:
                continue

            header = f"### Category: {label}"
            section_parts = [header]
            label_chars = len(header)

            # Shuffle examples within this label
            bucket_copy = list(bucket)
            rng.shuffle(bucket_copy)

            for ex in bucket_copy:
                question = ex.get("raw_question", ex["input"])
                part = f"Q: {question}\nA: {ex['target']}"
                if total_chars + label_chars + len(part) + 2 > MAX_CHARS:
                    break
                section_parts.append(part)
                label_chars += len(part) + 2

            if len(section_parts) > 1:  # At least one example besides header
                section_text = "\n\n".join(section_parts)
                sections.append(section_text)
                total_chars += len(section_text) + 2

            if total_chars >= MAX_CHARS:
                break

        return "\n\n".join(sections)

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
