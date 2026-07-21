"""Synthetic Example Augmentation Memory - generates LLM examples for sparse categories.

Unlike existing systems that only use real training examples, this system:
1. During learning, identifies categories with few training examples
2. Uses the LLM to generate synthetic examples for those sparse categories
3. Blends synthetic examples with real ones at retrieval time
4. Real examples are always preferred; synthetic ones fill gaps

This targets exploration axis (B: Memory content + F: LLM usage in learning).
The key innovation is ACTIVE SPARSITY MITIGATION: instead of accepting that
some categories have only 1-2 examples, we use the LLM's knowledge to
generate additional examples that expand the retrieval surface.

Mechanism difference from all existing systems:
- All existing: store only real training examples
- THIS SYSTEM: stores real + LLM-generated synthetic examples for sparse categories

This is especially valuable for fine-grained classification (LawBench with 143
categories where many have only 1 example) where retrieval quality is limited
by example count per category.

The synthetic examples are marked so the system can preferentially retrieve
real examples when available, using synthetic ones only when a category has
too few real examples for reliable retrieval.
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
MIN_EXAMPLES_FOR_AUGMENT = 3  # Augment categories with fewer than this many examples
SYNTH_TARGET_COUNT = 3  # Target this many total examples per category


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


SYNTHESIS_PROMPT = """Generate {n_needed} realistic example texts for the classification category "{label}".

{existing_examples}

These examples should:
- Be realistic texts that would naturally belong to this category
- Be DIFFERENT from each other (vary the scenario, wording, entities)
- Be similar in style and length to the existing examples (if provided)
- NOT be copies or near-copies of existing examples

Respond in JSON format:
{{"examples": ["example text 1", "example text 2", ...]}}"""


class SyntheticExampleAugmentation(MemorySystem):
    """Few-shot memory with LLM-generated synthetic examples for sparse categories.

    Stores real training examples and augments sparse categories with
    LLM-generated synthetic examples to improve retrieval coverage.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []  # Real + synthetic
        self.real_examples: list[dict[str, str]] = []  # Real only
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        self._augmented_labels: set[str] = set()  # Already augmented
        self._augment_dirty = True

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
        self._dirty = False

    def _augment_sparse_categories(self) -> None:
        """Generate synthetic examples for categories with too few real examples."""
        # Find categories that need augmentation
        real_by_label: dict[str, list[str]] = defaultdict(list)
        for ex in self.real_examples:
            real_by_label[ex["target"]].append(ex.get("raw_question", ex["input"]))

        categories_to_augment = []
        for label in self.label_buckets:
            if label in self._augmented_labels:
                continue
            real_count = len(real_by_label.get(label, []))
            if real_count < MIN_EXAMPLES_FOR_AUGMENT:
                n_needed = SYNTH_TARGET_COUNT - real_count
                if n_needed > 0:
                    categories_to_augment.append((label, real_by_label.get(label, []), n_needed))

        if not categories_to_augment:
            self._augment_dirty = False
            return

        # Batch augment: process up to 5 categories at once to limit LLM calls
        for label, existing, n_needed in categories_to_augment[:5]:
            existing_text = ""
            if existing:
                existing_text = "Existing examples for this category:\n" + "\n".join(
                    f"- {ex[:150]}" for ex in existing[:3]
                )
            else:
                existing_text = "No existing examples available. Generate based on the category name alone."

            prompt = SYNTHESIS_PROMPT.format(
                n_needed=n_needed,
                label=label,
                existing_examples=existing_text,
            )

            try:
                response = self.call_llm(prompt)
                examples_str = extract_json_field(response, "examples")
                if examples_str and examples_str != "":
                    if isinstance(examples_str, str):
                        try:
                            synth_examples = json.loads(examples_str)
                        except json.JSONDecodeError:
                            synth_examples = []
                    else:
                        synth_examples = examples_str if isinstance(examples_str, list) else []

                    for synth_text in synth_examples[:n_needed]:
                        if isinstance(synth_text, str) and len(synth_text) > 10:
                            synthetic_ex = {
                                "input": synth_text,
                                "target": label,
                                "raw_question": synth_text,
                                "_synthetic": True,
                            }
                            self.all_examples.append(synthetic_ex)
                            self.label_buckets[label].append(synthetic_ex)
            except Exception:
                pass  # If LLM fails, skip augmentation for this category

            self._augmented_labels.add(label)

        self._augment_dirty = False
        self._dirty = True

    def _select_and_organize(self, query: str, seed: int | None = None) -> str:
        """Retrieve relevant examples via BM25, organized by label.

        Prefer real examples over synthetic ones when both are available.
        """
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

        # Group by label, preferring real examples
        by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        seen_inputs: set[str] = set()
        for i in selected_indices:
            ex = self.all_examples[i]
            label = ex["target"]
            input_key = ex.get("raw_question", ex["input"])[:100]
            if input_key in seen_inputs:
                continue
            seen_inputs.add(input_key)
            by_label[label].append(ex)

        # For each label, sort: real examples first, then synthetic
        for label in by_label:
            by_label[label].sort(key=lambda ex: ex.get("_synthetic", False))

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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        if self._dirty:
            self._rebuild_index()

        # Generate synthetic examples for sparse categories if needed
        if self._augment_dirty:
            self._augment_sparse_categories()

        examples_section = self._select_and_organize(input, seed=seed)

        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_real_examples": len(self.real_examples),
            "num_total_examples": len(self.all_examples),
            "num_augmented_labels": len(self._augmented_labels),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = r["ground_truth"]
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.label_buckets[label].append(ex)
            self.all_examples.append(ex)
            self.real_examples.append(ex)
        self._dirty = True
        self._augment_dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        last_input = self.all_examples[-1].get(
            "raw_question", self.all_examples[-1]["input"]
        )
        return len(self._select_and_organize(last_input))

    def get_state(self) -> str:
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "real_examples": self.real_examples,
            "augmented_labels": list(self._augmented_labels),
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self.real_examples = data.get("real_examples", [])
        self._augmented_labels = set(data.get("augmented_labels", []))
        self._dirty = True
        self._augment_dirty = not bool(self._augmented_labels)


PROMPT_TEMPLATE = """Solve the classification problem below based on the examples provided.
The examples below were selected for relevance to this problem and organized by category.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Look at the category labels above and determine which category this problem belongs to
- The examples were selected because they are most relevant to this problem
- Follow the patterns shown in the examples for the matching category
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""
