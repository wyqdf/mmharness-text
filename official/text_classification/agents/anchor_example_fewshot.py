"""Anchor Example Few-Shot Memory — leads with the most relevant example.

Unlike bm25_label_header_fewshot which organizes ALL retrieved examples by label,
this system LEADS with the single most relevant example (the "anchor") before
presenting the label-organized sections.

The mechanism:
1. BM25+MMR retrieves top-K examples (same as bm25_label_header_fewshot)
2. The single highest-scoring example is extracted as the "anchor"
3. The anchor is presented FIRST with a "Most Similar Example" header
4. The remaining examples are organized by label as usual

Why this is different from bm25_label_header_fewshot:
- bm25_label_header: examples organized by label only → model must scan labels
- THIS SYSTEM: anchor example first → model immediately sees the most similar case,
  then uses label sections for disambiguation

The anchor provides a strong initial signal that biases the model toward the most
similar training case. The label sections then help disambiguate if the anchor is
from a confusable category. This mimics how humans classify: first find the closest
match, then verify against category definitions.

This targets exploitation axis (A: Prompt template). The mechanism change is
relevance-ranked anchor presentation before label-organized body.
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


class AnchorExampleFewshot(MemorySystem):
    """Few-shot memory that leads with the most relevant example (anchor).

    The anchor example is presented first, followed by label-organized sections
    from the remaining retrieved examples.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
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
        self._dirty = False

    def _select_and_organize(self, query: str, seed: int | None = None) -> str:
        """Retrieve examples, extract anchor, organize rest by label."""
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

        if not selected_indices:
            return ""

        # Find the anchor: the single most BM25-relevant example
        anchor_idx = max(
            selected_indices,
            key=lambda i: _bm25_score(query_tokens, self._example_tokens[i], self._idf, avgdl=self._avgdl),
        )
        anchor_ex = self.all_examples[anchor_idx]

        # Remaining examples (excluding anchor)
        remaining_indices = [i for i in selected_indices if i != anchor_idx]

        # Organize remaining by label
        by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
        for i in remaining_indices:
            ex = self.all_examples[i]
            label = ex["target"]
            by_label[label].append(ex)

        # Format anchor section
        anchor_question = anchor_ex.get("raw_question", anchor_ex["input"])
        anchor_section = f"### Most Similar Example\n\nQ: {anchor_question}\nA: {anchor_ex['target']}"

        # Format label sections
        labels = sorted(by_label.keys())
        rng.shuffle(labels)

        sections = [anchor_section]
        total_chars = len(anchor_section) + 2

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


PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- FIRST, look at the "Most Similar Example" — this is the training example most similar to the problem
- THEN, check the category sections to see if the similar example's category is correct, or if another category fits better
- If the most similar example's category seems right, follow that pattern
- If a different category has examples that match the problem better, choose that category
- Respond in JSON format

{{"reasoning": "[your reasoning about which category matches and why]", "final_answer": "[your answer]"}}"""
