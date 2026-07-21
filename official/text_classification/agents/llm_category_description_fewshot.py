"""LLM-Category-Description Few-Shot Memory — uses LLM-generated category descriptions.

Unlike label_name_guided_fewshot which presents raw label names with character-overlap
grouping, this system uses the LLM to generate DETAILED SEMANTIC DESCRIPTIONS of each
category based on the training examples observed so far. These descriptions provide
richer discriminative context than raw label names, especially for semantically similar
but character-different labels (e.g., 盗窃 vs 破坏电力设备 have low character overlap
but represent different crimes).

The system:
1. Accumulates training examples grouped by label (like all other systems)
2. When enough examples are accumulated, generates LLM-based descriptions for each label
3. At prediction time, presents category descriptions alongside BM25-retrieved examples
4. The model uses descriptions to understand WHAT each category means, not just its name

This targets exploitation axis (A: Prompt template). The key innovation is that category
descriptions provide semantic grounding that label names alone cannot convey. For example:
- "盗窃" (theft): "Secretly taking someone else's property"
- "抢劫" (robbery): "Taking property through violence or threats"

Previous LLM-heavy approaches (rule_induction, error_guided) used LLM for learning-time
augmentation and regressed. This system uses LLM for PREDICTION-TIME context enrichment,
which is fundamentally different — the descriptions are injected into the prompt where
the LLM excels, not used to build brittle rule sets.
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
DESC_TRIGGER_COUNT = 3  # Generate descriptions after this many examples per label
MAX_DESC_PER_CALL = 15  # Max labels to describe in one LLM call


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


class LLMCategoryDescriptionFewshot(MemorySystem):
    """Few-shot memory with LLM-generated category descriptions.

    Generates semantic descriptions of each label category using the LLM,
    then presents these descriptions alongside BM25-retrieved examples.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        self._category_descriptions: dict[str, str] = {}
        self._desc_generated_for: set[str] = set()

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

    def _generate_descriptions(self) -> None:
        """Generate LLM descriptions for labels that have enough examples."""
        # Find labels that need descriptions
        labels_needing_desc = [
            label for label, examples in self.label_buckets.items()
            if len(examples) >= DESC_TRIGGER_COUNT
            and label not in self._desc_generated_for
        ]
        if not labels_needing_desc:
            return

        # Process in batches
        for batch_start in range(0, len(labels_needing_desc), MAX_DESC_PER_CALL):
            batch = labels_needing_desc[batch_start:batch_start + MAX_DESC_PER_CALL]

            # Build examples context for each label
            label_example_text = ""
            for label in batch:
                examples = self.label_buckets[label]
                sample_exs = examples[:3]  # Use up to 3 examples per label
                label_example_text += f"\nCategory: {label}\n"
                for ex in sample_exs:
                    q = ex.get("raw_question", ex["input"])
                    # Truncate long inputs
                    if len(q) > 300:
                        q = q[:300] + "..."
                    label_example_text += f"  Example: {q}\n"

            prompt = DESC_PROMPT.format(
                num_labels=len(batch),
                label_examples=label_example_text,
            )
            response = self.call_llm(prompt)

            # Parse descriptions from response
            for label in batch:
                desc = extract_json_field(response, label)
                if desc:
                    self._category_descriptions[label] = desc
                    self._desc_generated_for.add(label)

            # If JSON extraction failed, try line-by-line parsing
            if not any(l in self._desc_generated_for for l in batch):
                for label in batch:
                    # Look for "label: description" pattern
                    pattern = re.escape(label) + r'[:\s]+(.+?)(?:\n|$)'
                    match = re.search(pattern, response)
                    if match:
                        self._category_descriptions[label] = match.group(1).strip()
                        self._desc_generated_for.add(label)

    def _format_category_guide(self) -> str:
        """Format category descriptions as a guide section."""
        if not self._category_descriptions:
            return ""

        lines = ["**Category Guide — what each category means:**"]
        for label in sorted(self._category_descriptions.keys()):
            desc = self._category_descriptions[label]
            lines.append(f"- **{label}**: {desc}")

        return "\n".join(lines)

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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        # Generate descriptions if we have enough examples
        self._generate_descriptions()

        category_guide = self._format_category_guide()
        examples_section = self._select_and_organize(input, seed=seed)

        prompt = PROMPT_TEMPLATE.format(
            category_guide=category_guide,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "num_descriptions": len(self._category_descriptions),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = r["ground_truth"]
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.label_buckets[label].append(ex)
            self.all_examples.append(ex)
        self._dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        self._generate_descriptions()
        category_guide = self._format_category_guide()
        last_input = self.all_examples[-1].get(
            "raw_question", self.all_examples[-1]["input"]
        )
        examples = self._select_and_organize(last_input)
        return len(category_guide) + len(examples)

    def get_state(self) -> str:
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "category_descriptions": self._category_descriptions,
            "desc_generated_for": list(self._desc_generated_for),
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self._category_descriptions = data.get("category_descriptions", {})
        self._desc_generated_for = set(data.get("desc_generated_for", []))
        self._dirty = True


DESC_PROMPT = """You are an expert classifier. I will show you {num_labels} categories with examples of items that belong to each category.

For each category, write a brief description (1-2 sentences) that captures what the category means and how to distinguish it from similar categories. Focus on the KEY distinguishing features.

{label_examples}

Respond in JSON format where each key is the category name and the value is your description:
{{"category1": "description1", "category2": "description2", ...}}"""


PROMPT_TEMPLATE = """Solve the classification problem below.

{category_guide}

## Relevant Examples

{examples_section}

## Problem

{input}

## Instructions

1. FIRST, read the category guide above to understand what each category means.
   - The descriptions explain the KEY features that distinguish each category.
   - Pay special attention to categories that are similar — the descriptions highlight differences.

2. THEN, use the examples to confirm your choice by matching patterns.

3. Choose the single most specific category that best matches the problem.

Respond in JSON format:
{{"reasoning": "[your reasoning about which category matches and why]", "final_answer": "[your answer]"}}"""
