"""Contrastive Disambiguation Few-Shot Memory - retrieves examples that distinguish confusable labels.

Unlike existing systems that retrieve examples based solely on relevance to the query,
this system adds a second retrieval stage specifically for disambiguation:
1. Stage 1: BM25 retrieves top examples → identifies top candidate labels
2. Stage 2: For the top-2 candidate labels, retrieves ADDITIONAL examples that
   maximally distinguish between them (contrastive examples)
3. Presents disambiguation guidance alongside regular examples

This targets exploration axis (C: Selection algorithm). The key innovation is
contrastive retrieval: instead of just finding relevant examples, we find examples
that help the model distinguish between confusable categories.

The mechanism is fundamentally different from all existing systems:
- Existing: single-stage BM25 retrieval based on query relevance
- THIS SYSTEM: two-stage retrieval with contrastive disambiguation

This directly addresses the LawBench problem where the model confuses similar crime
categories (行贿 vs 单位行贿, 盗窃 vs 破坏电力设备, etc.).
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
MAX_DISAMBIGUATION = 6  # Extra examples for disambiguation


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


def _find_confusable_labels(
    query_tokens: list[str],
    label_buckets: dict[str, list[dict[str, str]]],
    label_token_lists: dict[str, list[list[str]]],
    idf: dict[str, float],
    avgdl: float,
    top_k: int = 2,
) -> list[str]:
    """Find the top-k labels most likely to be confused with the query's best match.

    Uses BM25 max-score per label to rank labels, then returns the top-k
    after the single best label (i.e., the most confusable alternatives).
    """
    label_scores = {}
    for label, token_lists in label_token_lists.items():
        if not token_lists:
            continue
        max_score = max(
            _bm25_score(query_tokens, dt, idf, avgdl=avgdl)
            for dt in token_lists
        )
        label_scores[label] = max_score

    sorted_labels = sorted(label_scores.items(), key=lambda x: -x[1])
    # Return top-k labels (excluding the #1 which is the predicted label)
    return [label for label, score in sorted_labels[1:top_k + 1]]


def _select_contrastive_examples(
    label_a: str,
    label_b: str,
    examples_a: list[dict[str, str]],
    examples_b: list[dict[str, str]],
    idf: dict[str, float],
    avgdl: float,
    max_per_pair: int = 2,
) -> list[dict[str, str]]:
    """Select examples that maximally distinguish between two confusable labels.

    For each label, picks examples that are most similar to the label's own examples
    but most dissimilar to the other label's examples.
    """
    tokens_a = [_tokenize(ex.get("raw_question", ex["input"])) for ex in examples_a]
    tokens_b = [_tokenize(ex.get("raw_question", ex["input"])) for ex in examples_b]

    if not tokens_a or not tokens_b:
        return []

    # Compute centroid-like scores for each label
    # Pick examples from A that are most "A-like" (high intra-label, low inter-label)
    scored_a = []
    for i, ex in enumerate(examples_a):
        own_sim = sum(_bm25_score(tokens_a[i], tokens_a[j], idf, avgdl=avgdl)
                      for j in range(len(tokens_a)) if j != i) / max(len(tokens_a) - 1, 1)
        other_sim = sum(_bm25_score(tokens_a[i], tokens_b[j], idf, avgdl=avgdl)
                        for j in range(len(tokens_b))) / max(len(tokens_b), 1)
        discriminability = own_sim - other_sim
        scored_a.append((discriminability, ex))

    scored_b = []
    for i, ex in enumerate(examples_b):
        own_sim = sum(_bm25_score(tokens_b[i], tokens_b[j], idf, avgdl=avgdl)
                      for j in range(len(tokens_b)) if j != i) / max(len(tokens_b) - 1, 1)
        other_sim = sum(_bm25_score(tokens_b[i], tokens_a[j], idf, avgdl=avgdl)
                        for j in range(len(tokens_a))) / max(len(tokens_a), 1)
        discriminability = own_sim - other_sim
        scored_b.append((discriminability, ex))

    # Select top discriminative examples from each label
    scored_a.sort(key=lambda x: -x[0])
    scored_b.sort(key=lambda x: -x[0])

    result = []
    for _, ex in scored_a[:max_per_pair]:
        result.append(ex)
    for _, ex in scored_b[:max_per_pair]:
        result.append(ex)

    return result


class ContrastiveDisambiguationFewshot(MemorySystem):
    """Few-shot memory with contrastive disambiguation between confusable labels.

    Two-stage retrieval:
    1. BM25 retrieves relevant examples (standard)
    2. Identifies top confusable labels and retrieves contrastive examples
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        # Per-label token lists for contrastive retrieval
        self._label_token_lists: dict[str, list[list[str]]] = defaultdict(list)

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

        # Build per-label token lists
        self._label_token_lists = defaultdict(list)
        for ex in self.all_examples:
            label = ex["target"]
            self._label_token_lists[label].append(
                _tokenize(ex.get("raw_question", ex["input"]))
            )

        self._dirty = False

    def _select_relevant_examples(self, query: str, seed: int | None = None) -> str:
        """Stage 1: BM25 retrieval of relevant examples, organized by label."""
        if not self.all_examples:
            return ""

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
            by_label[ex["target"]].append(ex)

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

    def _select_disambiguation_examples(
        self, query: str, relevant_section_chars: int
    ) -> str:
        """Stage 2: Retrieve contrastive examples for confusable labels."""
        if not self.all_examples:
            return ""

        query_tokens = _tokenize(query)

        # Find confusable labels
        confusable = _find_confusable_labels(
            query_tokens,
            self.label_buckets,
            self._label_token_lists,
            self._idf,
            self._avgdl,
            top_k=2,
        )

        if not confusable:
            return ""

        # For each confusable label, get its top BM25 match as the "predicted" label
        # Then retrieve contrastive examples
        label_scores = {}
        for label, token_lists in self._label_token_lists.items():
            if not token_lists:
                continue
            max_score = max(
                _bm25_score(query_tokens, dt, self._idf, avgdl=self._avgdl)
                for dt in token_lists
            )
            label_scores[label] = max_score

        sorted_labels = sorted(label_scores.items(), key=lambda x: -x[1])
        if not sorted_labels:
            return ""

        predicted_label = sorted_labels[0][0]
        predicted_examples = self.label_buckets.get(predicted_label, [])

        disambiguation_sections = []
        total_chars = 0
        budget = MAX_CHARS - relevant_section_chars - 2000  # Leave room for prompt

        for confusable_label in confusable:
            if total_chars >= budget:
                break

            confusable_examples = self.label_buckets.get(confusable_label, [])
            if not confusable_examples or not predicted_examples:
                continue

            contrastive = _select_contrastive_examples(
                predicted_label,
                confusable_label,
                predicted_examples,
                confusable_examples,
                self._idf,
                self._avgdl,
                max_per_pair=1,
            )

            if not contrastive:
                continue

            section = f"### Disambiguation: '{predicted_label}' vs '{confusable_label}'"
            section += "\nThese categories are easily confused. Study the examples below to learn the difference:\n"

            for ex in contrastive:
                question = ex.get("raw_question", ex["input"])
                part = f"Q: {question}\nA: {ex['target']}"
                if total_chars + len(section) + len(part) + 2 > budget:
                    break
                section += f"\n{part}"
                total_chars += len(part) + 2

            disambiguation_sections.append(section)
            total_chars += len(section) + 2

        if not disambiguation_sections:
            return ""

        return "**Disambiguation Guide** (confusable categories):\n\n" + "\n\n".join(
            disambiguation_sections
        )

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        if self._dirty:
            self._rebuild_index()

        # Stage 1: Relevant examples
        relevant_section = self._select_relevant_examples(input, seed=seed)

        # Stage 2: Disambiguation examples
        disambiguation_section = self._select_disambiguation_examples(
            input, len(relevant_section)
        )

        prompt = PROMPT_TEMPLATE.format(
            relevant_section=relevant_section,
            disambiguation_section=disambiguation_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "has_disambiguation": bool(disambiguation_section),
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
        if self._dirty:
            self._rebuild_index()
        last_input = self.all_examples[-1].get(
            "raw_question", self.all_examples[-1]["input"]
        )
        relevant = self._select_relevant_examples(last_input)
        disambiguation = self._select_disambiguation_examples(last_input, len(relevant))
        return len(relevant) + len(disambiguation)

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


PROMPT_TEMPLATE = """Solve the classification problem below based on the examples provided.

{relevant_section}

{disambiguation_section}

## Problem

{input}

## Instructions

- Look at the category labels and examples to determine which category this problem belongs to
- If a Disambiguation Guide is provided above, pay special attention to it — these are categories that are easily confused
- Follow the patterns shown in the examples for the matching category
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""
