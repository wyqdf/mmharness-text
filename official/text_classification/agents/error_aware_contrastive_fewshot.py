"""Error-Aware Contrastive Few-Shot Memory — learns from mistakes.

Unlike all existing systems that only store CORRECT examples as positive signals,
this system also tracks MISCLASSIFIED examples during training and injects their
corrections as explicit negative/contrastive signals at prediction time.

The system:
1. During training, stores both correct and incorrect predictions with their labels
2. At prediction time, retrieves both positive examples (correct) and error corrections
3. The prompt includes a "Past Errors to Avoid" section showing:
   - What the model previously predicted (wrong)
   - What the correct answer should have been
4. This gives the model explicit negative training signal: "don't make THIS mistake"

This targets exploration axis (B: Memory content). The key innovation is treating
error cases as FIRST-CLASS MEMORY ITEMS, not just discarding them. By presenting
error-correction pairs alongside correct examples, the model gets both:
- Positive signal: "for inputs like this, predict X" (correct examples)
- Negative signal: "for inputs like this, DON'T predict Y, predict Z instead" (error corrections)

Previous contrastive_memory (iteration 1) stored error-correction pairs but used a
fundamentally different mechanism — it tried to generate contrastive pairs by design.
This system uses the model's OWN training errors as naturally-occurring contrastive pairs,
which are more realistic and informative.
"""

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_EXAMPLES = 50
MAX_ERROR_CORRECTIONS = 10  # Max error-correction pairs to show


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


def _tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())


def _compute_idf(documents: list[list[str]]) -> dict[str, float]:
    n = len(documents)
    df: Counter = Counter()
    for doc in documents:
        for token in set(doc):
            df[token] += 1
    idf = {}
    for token, freq in df.items():
        idf[token] = math.log((n - freq + 0.5) / (freq + 0.5) + 1)
    return idf


def _bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    idf: dict[str, float],
    k1: float = 1.5,
    b: float = 0.75,
    avgdl: float = 100.0,
) -> float:
    tf = Counter(doc_tokens)
    dl = len(doc_tokens)
    query_tf = Counter(query_tokens)
    score = 0.0
    for token, qcount in query_tf.items():
        f = tf.get(token, 0)
        idf_val = idf.get(token, 1.0)
        numerator = f * (k1 + 1)
        denominator = f + k1 * (1 - b + b * dl / avgdl)
        score += qcount * idf_val * (numerator / denominator)
    return score


def _mmr_select_bm25(
    query_tokens: list[str],
    candidate_token_lists: list[list[str]],
    idf: dict[str, float],
    k: int,
    avgdl: float,
    lambda_param: float = 0.7,
) -> list[int]:
    selected: list[int] = []
    remaining = list(range(len(candidate_token_lists)))
    rel_scores = [
        _bm25_score(query_tokens, doc_tokens, idf, avgdl=avgdl)
        for doc_tokens in candidate_token_lists
    ]
    for _ in range(k):
        if not remaining:
            break
        best_score = -float('inf')
        best_idx = -1
        for i in remaining:
            rel = rel_scores[i]
            max_sel_sim = 0.0
            if selected:
                max_sel_sim = max(
                    _bm25_score(
                        candidate_token_lists[i],
                        candidate_token_lists[j],
                        idf,
                        avgdl=avgdl,
                    )
                    for j in selected
                )
            score = lambda_param * rel - (1 - lambda_param) * max_sel_sim
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx >= 0:
            selected.append(best_idx)
            remaining.remove(best_idx)
    return selected


class ErrorAwareContrastiveFewshot(MemorySystem):
    """Few-shot memory that learns from both correct examples and past errors.

    Tracks misclassified examples during training and presents error-correction
    pairs alongside correct examples at prediction time.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self.error_corrections: list[dict[str, str]] = []  # Error-correction pairs
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._error_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True

    def _rebuild_index(self) -> None:
        if not self.all_examples:
            self._idf = {}
            self._example_tokens = []
            self._avgdl = 100.0
            self._dirty = False
            return
        self._example_tokens = [
            _tokenize(ex.get("raw_question", ex["input"]))
            for ex in self.all_examples
        ]
        self._idf = _compute_idf(self._example_tokens)
        lengths = [len(t) for t in self._example_tokens]
        self._avgdl = sum(lengths) / len(lengths) if lengths else 100.0

        # Also tokenize error corrections for retrieval
        self._error_tokens = [
            _tokenize(ec.get("raw_question", ec["input"]))
            for ec in self.error_corrections
        ]
        self._dirty = False

    def _select_and_organize(self, query: str, seed: int | None = None) -> str:
        """Retrieve relevant examples via BM25, then organize by label."""
        if not self.all_examples:
            return ""

        if self._dirty:
            self._rebuild_index()

        query_tokens = _tokenize(query)
        rng = random.Random(seed) if seed is not None else random.Random(42)

        k = min(MAX_EXAMPLES, len(self.all_examples))
        selected_indices = _mmr_select_bm25(
            query_tokens,
            self._example_tokens,
            self._idf,
            k,
            self._avgdl,
            lambda_param=0.7,
        )

        by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        for i in selected_indices:
            ex = self.all_examples[i]
            label = ex["target"]
            by_label[label].append(ex)

        labels = sorted(by_label.keys())
        rng.shuffle(labels)

        sections = []
        total_chars = 0

        for label in labels:
            bucket = by_label[label]
            if not bucket:
                continue

            header = f"### Category: {label}"
            section_parts = [header]
            label_chars = len(header)

            bucket_copy = list(bucket)
            rng.shuffle(bucket_copy)

            for ex in bucket_copy:
                question = ex.get("raw_question", ex["input"])
                part = f"Q: {question}\nA: {ex['target']}"
                if total_chars + label_chars + len(part) + 2 > MAX_CHARS:
                    break
                section_parts.append(part)
                label_chars += len(part) + 2

            if len(section_parts) > 1:
                section_text = "\n\n".join(section_parts)
                sections.append(section_text)
                total_chars += len(section_text) + 2

            if total_chars >= MAX_CHARS:
                break

        return "\n\n".join(sections)

    def _select_error_corrections(self, query: str, seed: int | None = None) -> str:
        """Retrieve relevant error-correction pairs via BM25."""
        if not self.error_corrections:
            return ""

        if self._dirty:
            self._rebuild_index()

        query_tokens = _tokenize(query)
        rng = random.Random(seed) if seed is not None else random.Random(42)

        k = min(MAX_ERROR_CORRECTIONS, len(self.error_corrections))
        selected_indices = _mmr_select_bm25(
            query_tokens,
            self._error_tokens,
            self._idf,
            k,
            self._avgdl,
            lambda_param=0.7,
        )

        lines = ["The following are past classification mistakes made on similar inputs. "
                  "Learn from these errors to avoid repeating them:\n"]
        for i in selected_indices:
            ec = self.error_corrections[i]
            question = ec.get("raw_question", ec["input"])
            # Truncate long inputs for readability
            if len(question) > 200:
                question = question[:200] + "..."
            lines.append(
                f"- Input: \"{question}\"\n"
                f"  WRONG prediction: \"{ec['wrong_prediction']}\"\n"
                f"  CORRECT answer: \"{ec['correct_answer']}\"\n"
            )

        return "\n".join(lines)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        examples_section = self._select_and_organize(input, seed=seed)
        error_section = self._select_error_corrections(input, seed=seed)

        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            error_section=error_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "num_error_corrections": len(self.error_corrections),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = r["ground_truth"]
            was_correct = r.get("was_correct", True)

            if was_correct:
                # Store as positive example
                ex = {"input": r["input"], "target": r["ground_truth"]}
                if "raw_question" in r:
                    ex["raw_question"] = r["raw_question"]
                self.label_buckets[label].append(ex)
                self.all_examples.append(ex)
            else:
                # Store as error-correction pair
                ec = {
                    "input": r["input"],
                    "wrong_prediction": r.get("prediction", ""),
                    "correct_answer": r["ground_truth"],
                }
                if "raw_question" in r:
                    ec["raw_question"] = r["raw_question"]
                self.error_corrections.append(ec)
                # Also store the correct answer as a positive example
                ex = {"input": r["input"], "target": r["ground_truth"]}
                if "raw_question" in r:
                    ex["raw_question"] = r["raw_question"]
                self.label_buckets[label].append(ex)
                self.all_examples.append(ex)

        self._dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        last_input = self.all_examples[-1].get(
            "raw_question", self.all_examples[-1]["input"]
        )
        examples = self._select_and_organize(last_input)
        errors = self._select_error_corrections(last_input)
        return len(examples) + len(errors)

    def get_state(self) -> str:
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "error_corrections": self.error_corrections,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self.error_corrections = data.get("error_corrections", [])
        self._dirty = True


PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.
The examples below were selected for relevance to this problem and organized by category.

{examples_section}

{error_section}

**Problem:**
{input}

**Instructions:**
- Look at the category labels above and determine which category this problem belongs to
- Pay special attention to the "Past Errors to Avoid" section — these show mistakes that were made on similar inputs. Do NOT repeat these errors.
- The examples were selected because they are most relevant to this problem
- Follow the patterns shown in the examples for the matching category
- Respond in JSON format

{{"reasoning": "[your reasoning about which category matches, noting any past errors to avoid]", "final_answer": "[your answer]"}}"""
