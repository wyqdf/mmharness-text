"""TF-IDF Retrieval Few-Shot Memory - selects most relevant examples per query.

Unlike fewshot_all which uses random/static example selection, this system:
1. Builds a TF-IDF index over all stored training examples
2. At prediction time, computes cosine similarity between query and all examples
3. Uses Maximal Marginal Relevance (MMR) to select diverse, relevant examples
4. Fills remaining context budget with diverse coverage examples

This targets exploration axis (C: Selection algorithm) by replacing random
sampling with similarity-based retrieval plus diversity-aware selection.

Key mechanism change: The selection algorithm is fundamentally different -
TF-IDF similarity + MMR instead of random sampling or round-robin.
"""

import hashlib
import json
import math
import random
import re
from collections import Counter
from typing import Any

from ..llm import LLMCallable
from ..memory_system import MemorySystem, extract_json_field

MAX_CHARS = 30000
MAX_EXAMPLES = 50


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer."""
    return re.findall(r'\w+', text.lower())


def _compute_idf(documents: list[list[str]]) -> dict[str, float]:
    """Compute IDF scores for a corpus of token lists."""
    n = len(documents)
    df: Counter = Counter()
    for doc in documents:
        for token in set(doc):
            df[token] += 1
    idf = {}
    for token, freq in df.items():
        idf[token] = math.log((n + 1) / (freq + 1)) + 1  # smoothed IDF
    return idf


def _compute_tfidf(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """Compute TF-IDF vector as a sparse dict."""
    tf = Counter(tokens)
    total = len(tokens) if tokens else 1
    vec = {}
    for token, count in tf.items():
        vec[token] = (count / total) * idf.get(token, 1.0)
    return vec


def _cosine_sim(vec1: dict[str, float], vec2: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors."""
    common = set(vec1.keys()) & set(vec2.keys())
    if not common:
        return 0.0
    dot = sum(vec1[k] * vec2[k] for k in common)
    norm1 = math.sqrt(sum(v**2 for v in vec1.values()))
    norm2 = math.sqrt(sum(v**2 for v in vec2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def _mmr_select(
    query_vec: dict[str, float],
    candidate_vecs: list[dict[str, float]],
    k: int,
    lambda_param: float = 0.7,
) -> list[int]:
    """Maximal Marginal Relevance selection for diversity + relevance."""
    selected: list[int] = []
    remaining = list(range(len(candidate_vecs)))

    for _ in range(k):
        if not remaining:
            break
        best_score = -float('inf')
        best_idx = -1
        for i in remaining:
            rel = _cosine_sim(query_vec, candidate_vecs[i])
            max_sel_sim = 0.0
            if selected:
                max_sel_sim = max(
                    _cosine_sim(candidate_vecs[i], candidate_vecs[j])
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


class TfidfRetrievalFewshot(MemorySystem):
    """Few-shot memory with TF-IDF-based retrieval and MMR diversity selection."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        # Precomputed TF-IDF state (rebuilt on each learn_from_batch)
        self._idf: dict[str, float] = {}
        self._example_vecs: list[dict[str, float]] = []
        self._dirty = True  # Flag to rebuild index

    def _rebuild_index(self) -> None:
        """Rebuild TF-IDF index from stored examples."""
        if not self.examples:
            self._idf = {}
            self._example_vecs = []
            self._dirty = False
            return

        all_tokens = [_tokenize(ex.get("raw_question", ex["input"])) for ex in self.examples]
        self._idf = _compute_idf(all_tokens)
        self._example_vecs = [_compute_tfidf(tokens, self._idf) for tokens in all_tokens]
        self._dirty = False

    def _select_examples(self, query: str, seed: int | None = None) -> list[dict[str, str]]:
        """Select relevant + diverse examples for a given query."""
        if not self.examples:
            return []

        if self._dirty:
            self._rebuild_index()

        # Compute query vector
        query_tokens = _tokenize(query)
        query_vec = _compute_tfidf(query_tokens, self._idf)

        # MMR selection for top-k relevant + diverse examples
        k = min(MAX_EXAMPLES, len(self.examples))
        selected_indices = _mmr_select(query_vec, self._example_vecs, k, lambda_param=0.7)

        return [self.examples[i] for i in selected_indices]

    def _format_examples_section(self, query: str, seed: int | None = None) -> str:
        """Format selected examples as few-shot demonstrations.

        Examples are in MMR order (most relevant first) — do NOT shuffle,
        as the ordering carries relevance signal.
        """
        selected = self._select_examples(query, seed)
        if not selected:
            return ""

        parts = []
        total_chars = 0
        for ex in selected:
            question = ex.get("raw_question", ex["input"])
            part = f"Q: {question}\nA: {ex['target']}"
            if total_chars + len(part) > MAX_CHARS:
                break
            parts.append(part)
            total_chars += len(part) + 2

        return "\n\n".join(parts)

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)
        examples_section = self._format_examples_section(input, seed=seed)
        prompt = PROMPT_TEMPLATE.format(
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_examples": len(self.examples),
            "index_dirty": self._dirty,
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        """Accumulate examples and mark index as needing rebuild."""
        for r in batch_results:
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.examples.append(ex)
        self._dirty = True

    def get_context_length(self) -> int:
        if not self.examples:
            return 0
        # Approximate: use last query as representative
        last_input = self.examples[-1].get("raw_question", self.examples[-1]["input"])
        return len(self._format_examples_section(last_input))

    def get_state(self) -> str:
        return json.dumps({
            "examples": self.examples,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.examples = data.get("examples", [])
        self._dirty = True


PROMPT_TEMPLATE = """Solve the problem below based on the examples provided.

{examples_section}

**Problem:**
{input}

**Instructions:**
- Follow the patterns shown in the examples above
- The examples above were selected because they are most relevant to this problem
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""
