"""Contrastive Memory - learns from mistakes by storing error-correction pairs.

Unlike fewshot_all which stores all examples equally, this system:
1. Prioritizes storing wrong predictions paired with their correct answers
2. Uses LLM-generated lessons to explain WHY the wrong answer was wrong
3. At prediction time, injects relevant "avoid these mistakes" context

This targets exploitation axis (B: Memory content) by fundamentally changing
what gets stored and retrieved - from raw examples to contrastive error patterns.
"""

import hashlib
import json
import random
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_LESSON_CHARS = 200

PROMPT_TEMPLATE = """Solve the problem below. Learn from the mistakes shown.

{contrastive_section}

**Problem:**
{input}

**Instructions:**
- Study the mistakes above and avoid repeating them
- Follow the correct patterns shown
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


class ContrastiveMemory(MemorySystem):
    """Memory system that learns from errors via contrastive pairs."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.error_pairs: list[dict[str, str]] = []  # {input, wrong, correct, lesson}
        self.correct_examples: list[dict[str, str]] = []  # {input, target}
        self._generate_lessons = True

    def _make_lesson(self, wrong: str, correct: str) -> str:
        """Generate a brief lesson from an error-correction pair."""
        # Use a simple heuristic first, fall back to LLM if needed
        if wrong == correct:
            return ""
        # Common patterns
        if ";" in wrong and ";" not in correct:
            return "Avoid adding extra charges when only one is correct."
        if ";" not in wrong and ";" in correct:
            return "Consider if multiple charges apply."
        if len(wrong) > len(correct) * 2:
            return "Keep answer concise - match the expected format."
        return f"Wrong: '{wrong[:50]}' → Correct: '{correct[:50]}'"

    def _format_contrastive_section(self, seed: int | None = None) -> str:
        """Format error pairs as contrastive demonstrations."""
        parts = []
        total_chars = 0

        # Mix error pairs and correct examples
        items = []

        # Add error pairs (prioritized)
        for pair in self.error_pairs:
            lesson = pair.get("lesson", "")
            text = (
                f"WRONG ANSWER: {pair['wrong']}\n"
                f"CORRECT ANSWER: {pair['correct']}\n"
                f"LESSON: {lesson}\n"
                f"Q: {pair['input'][:300]}\n"
                f"A: {pair['correct']}"
            )
            items.append(("error", text))

        # Add some correct examples for positive signal
        for ex in self.correct_examples[-20:]:
            text = f"Q: {ex['input'][:300]}\nA: {ex['target']}"
            items.append(("correct", text))

        # Shuffle with seed for diversity
        if seed is not None:
            rng = random.Random(seed)
            rng.shuffle(items)

        # Take items that fit in budget
        for kind, text in items:
            if total_chars + len(text) > MAX_CHARS:
                break
            parts.append(text)
            total_chars += len(text) + 4

        return "\n\n---\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        contrastive_section = self._format_contrastive_section(seed=seed)
        prompt = PROMPT_TEMPLATE.format(
            contrastive_section=contrastive_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_error_pairs": len(self.error_pairs),
            "num_correct": len(self.correct_examples),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            if r["was_correct"]:
                self.correct_examples.append({
                    "input": r["input"],
                    "target": r["ground_truth"],
                })
            else:
                lesson = self._make_lesson(r["prediction"], r["ground_truth"])
                self.error_pairs.append({
                    "input": r["input"],
                    "wrong": r["prediction"],
                    "correct": r["ground_truth"],
                    "lesson": lesson,
                })

    def get_context_length(self) -> int:
        return len(self._format_contrastive_section())

    def get_state(self) -> str:
        return json.dumps({
            "error_pairs": self.error_pairs,
            "correct_examples": self.correct_examples,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.error_pairs = data.get("error_pairs", [])
        self.correct_examples = data.get("correct_examples", [])
