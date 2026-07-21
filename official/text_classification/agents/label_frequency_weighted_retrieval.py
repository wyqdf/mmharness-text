"""Label-Frequency-Weighted Retrieval — soft-boosts rare labels in BM25 selection.

Unlike label_adaptive_fewshot (iter 12) which HARD-BACKFILLS missing labels after
BM25 retrieval (adding potentially irrelevant examples), this system applies a SOFT
weight to BM25 scores based on inverse label frequency. Examples from rare labels
get a gentle boost, making them more likely to be selected by MMR — but only if
they're already somewhat relevant to the query.

Key differences from label_adaptive_fewshot (iter 12):
- Iter 12: hard backfill → adds one example per missing label regardless of relevance
- THIS SYSTEM: soft weighting → rare label examples get score boost but must still be relevant

Key differences from bm25_label_header_fewshot:
- bm25_label_header: all examples weighted equally by BM25
- THIS SYSTEM: BM25 scores multiplied by sqrt(max_freq / label_freq) before MMR selection

The weight formula sqrt(max_freq / freq) gives:
- Labels with 1 example: weight = sqrt(max_freq) ≈ 2.2x boost (for LawBench)
- Labels with 5 examples: weight = 1.0x (no boost)
- This is gentle enough to not overwhelm relevance signals

This targets exploration axis (C: Selection algorithm). The mechanism change is
label-frequency-aware scoring in the MMR selection loop.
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


def _mmr_select_weighted(
    query_tokens: list[str],
    candidate_token_lists: list[list[str]],
    idf: dict[str, float],
    k: int,
    avgdl: float,
    label_weights: dict[int, float],
    lambda_param: float = 0.7,
) -> list[int]:
    """MMR selection with per-example label frequency weights."""
    selected: list[int] = []
    remaining = list(range(len(candidate_token_lists)))
    rel_scores = [
        _bm25_score(query_tokens, doc_tokens, idf, avgdl=avgdl)
        for doc_tokens in candidate_token_lists
    ]
    # Apply label frequency weights to relevance scores
    weighted_rel_scores = [
        rel_scores[i] * label_weights.get(i, 1.0)
        for i in range(len(rel_scores))
    ]

    for _ in range(k):
        if not remaining:
            break
        best_score = -float('inf')
        best_idx = -1
        for i in remaining:
            rel = weighted_rel_scores[i]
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


class LabelFrequencyWeightedRetrieval(MemorySystem):
    """Few-shot memory with label-frequency-weighted BM25 retrieval.

    Applies soft inverse-frequency weights to BM25 scores so rare labels
    get gentle boosts in MMR selection, without hard backfill.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        self._label_weights: dict[int, float] = {}
        self._weights_dirty = True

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

    def _rebuild_label_weights(self) -> None:
        """Compute per-example weights based on inverse label frequency."""
        if not self.label_buckets:
            self._label_weights = {}
            self._weights_dirty = False
            return

        label_counts = {label: len(exs) for label, exs in self.label_buckets.items()}
        max_count = max(label_counts.values())

        self._label_weights = {}
        for i, ex in enumerate(self.all_examples):
            label = ex["target"]
            freq = label_counts.get(label, 1)
            # Gentle boost: sqrt(max_freq / freq)
            # Labels with max freq get weight 1.0, rare labels get up to sqrt(max_freq)
            self._label_weights[i] = math.sqrt(max_count / freq)

        self._weights_dirty = False

    def _select_and_organize(self, query: str, seed: int | None = None) -> str:
        """Retrieve relevant examples via label-frequency-weighted BM25, then organize by label."""
        if not self.all_examples:
            return ""

        if self._dirty:
            self._rebuild_index()
        if self._weights_dirty:
            self._rebuild_label_weights()

        query_tokens = _tokenize(query)
        rng = random.Random(seed) if seed is not None else random.Random(42)

        k = min(MAX_EXAMPLES, len(self.all_examples))
        selected_indices = _mmr_select_weighted(
            query_tokens,
            self._example_tokens,
            self._idf,
            k,
            self._avgdl,
            self._label_weights,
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
        self._dirty = True
        self._weights_dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        last_input = self.all_examples[-1].get("raw_question", self.all_examples[-1]["input"])
        return len(self._select_and_organize(last_input))

    def get_state(self) -> str:
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self._dirty = True
        self._weights_dirty = True


PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.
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
