"""Hard Negative Few-Shot Memory — includes BM25-similar but different-label examples.

Unlike error_aware_contrastive_fewshot which uses PAST TRAINING ERRORS as negative
signals, this system retrieves HARD NEGATIVES at prediction time: examples that are
BM25-similar to the query but belong to DIFFERENT labels.

The mechanism:
1. BM25+MMR retrieves top-K positive examples (same as bm25_label_header_fewshot)
2. Additionally retrieves hard negatives: examples with high BM25 scores but from
   labels NOT represented in the positive set
3. Positives are organized by label with section headers (as usual)
4. Hard negatives are presented in a separate "Similar But Different" section

Why this is different from error_aware_contrastive_fewshot:
- error_aware: uses PAST errors from training → static, may not match current query
- THIS SYSTEM: uses QUERY-SPECIFIC hard negatives → dynamic, always relevant

Why this is different from contrastive_disambiguation_fewshot:
- contrastive_disambiguation: retrieves pairs that distinguish confusable labels
- THIS SYSTEM: retrieves examples that are similar but wrong → teaches "what NOT to do"

The hard negatives help the model understand the BOUNDARIES between categories by
showing examples that are close to the query but from different categories. This
is analogous to hard negative mining in metric learning.

This targets exploration axis (B: Memory content). The mechanism change is
query-specific negative example injection.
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
MAX_NEGATIVES = 5  # Number of hard negatives to include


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


class HardNegativeFewshot(MemorySystem):
    """Few-shot memory with BM25-similar hard negatives.

    Retrieves positive examples (relevant) and hard negatives (similar but wrong label)
    to help the model understand category boundaries.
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
        """Retrieve positives and hard negatives, organize for prompt."""
        if not self.all_examples:
            return ""

        if self._dirty:
            self._rebuild_index()

        query_tokens = _tokenize(query)
        rng = random.Random(seed) if seed is not None else random.Random(42)

        # Step 1: Retrieve positive examples via BM25+MMR
        k = min(MAX_EXAMPLES, len(self.all_examples))
        selected_indices = _mmr_select_bm25(
            query_tokens,
            self._example_tokens,
            self._idf,
            k,
            self._avgdl,
            lambda_param=0.7,
        )

        # Step 2: Identify positive labels
        positive_labels = set()
        for i in selected_indices:
            positive_labels.add(self.all_examples[i]["target"])

        # Step 3: Retrieve hard negatives (high BM25 score but different label)
        all_scores = [
            (i, _bm25_score(query_tokens, self._example_tokens[i], self._idf, avgdl=self._avgdl))
            for i in range(len(self.all_examples))
        ]
        all_scores.sort(key=lambda x: -x[1])

        negative_indices = []
        for i, score in all_scores:
            if i not in set(selected_indices):
                label = self.all_examples[i]["target"]
                if label not in positive_labels:
                    negative_indices.append(i)
                    if len(negative_indices) >= MAX_NEGATIVES:
                        break

        # Step 4: Organize positives by label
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

        # Step 5: Add hard negatives section
        if negative_indices:
            neg_header = "### ⚠️ Similar But Different Categories (NOT matching)"
            neg_parts = [neg_header]
            neg_chars = len(neg_header)

            neg_examples = [self.all_examples[i] for i in negative_indices]
            rng.shuffle(neg_examples)

            for ex in neg_examples:
                question = ex.get("raw_question", ex["input"])
                part = f"Q: {question}\nA: {ex['target']}"
                if total_chars + neg_chars + len(part) + 2 > MAX_CHARS:
                    break
                neg_parts.append(part)
                neg_chars += len(part) + 2

            if len(neg_parts) > 1:
                neg_section = "\n\n".join(neg_parts)
                sections.append(neg_section)
                total_chars += len(neg_section) + 2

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

The examples below include:
- **Matching category examples** — examples from categories that may match the problem
- **Similar but different examples** — examples that look similar but are from DIFFERENT categories (use these to avoid confusion)

{examples_section}

**Problem:**
{input}

**Instructions:**
- Look at the category labels above and determine which category this problem belongs to
- Pay attention to the "Similar But Different" section — these examples may look relevant but belong to WRONG categories
- Use the similar-but-different examples to understand what the problem is NOT, to avoid common confusions
- Follow the patterns shown in the matching category examples
- Respond in JSON format

{{"reasoning": "[your reasoning about which category matches, considering both positive and negative examples]", "final_answer": "[your answer]"}}"""
