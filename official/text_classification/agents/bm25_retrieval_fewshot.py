"""BM25 Retrieval Few-Shot Memory - selects most relevant examples via BM25 scoring.

Unlike tfidf_retrieval_fewshot which uses TF-IDF cosine similarity, this system:
1. Builds a BM25 index over all stored training examples
2. At prediction time, computes BM25 scores between query and all examples
3. Uses Maximal Marginal Relevance (MMR) to select diverse, relevant examples
4. BM25's saturation function prevents common terms from dominating

This targets exploration axis (C: Selection algorithm) by replacing TF-IDF
with BM25 scoring, which has two key advantages:
- Term frequency saturation: diminishing returns for repeated terms
- Document length normalization: prevents long documents from being favored

Key mechanism change: The scoring function is fundamentally different from
tfidf_retrieval_fewshot. BM25 uses a saturation curve (k1 parameter) that
caps the contribution of any single term, and normalizes by document length
relative to average document length. This is a well-established information
retrieval technique (Robertson et al., 1994) that often outperforms raw TF-IDF.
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
    """Compute IDF scores using BM25's probabilistic IDF formula."""
    n = len(documents)
    df: Counter = Counter()
    for doc in documents:
        for token in set(doc):
            df[token] += 1
    # BM25 probabilistic IDF: log((n - df + 0.5) / (df + 0.5) + 1)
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
    """Compute BM25 score between query and document.

    BM25 saturation formula:
    score = sum_over_matching_terms(
        IDF(t) * (f(t,d) * (k1 + 1)) / (f(t,d) + k1 * (1 - b + b * dl/avgdl))
    )
    where f(t,d) is term frequency in document, dl is document length.
    """
    tf = Counter(doc_tokens)
    dl = len(doc_tokens)
    query_tf = Counter(query_tokens)

    score = 0.0
    for token, qcount in query_tf.items():
        f = tf.get(token, 0)
        idf_val = idf.get(token, 1.0)
        # Saturation: term frequency contribution caps at k1+1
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
    """Maximal Marginal Relevance selection using BM25 scores."""
    selected: list[int] = []
    remaining = list(range(len(candidate_token_lists)))

    # Precompute BM25 scores for all candidates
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
                # Compute max BM25 similarity to already-selected examples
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


class Bm25RetrievalFewshot(MemorySystem):
    """Few-shot memory with BM25-based retrieval and MMR diversity selection."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.examples: list[dict[str, str]] = []
        # Precomputed BM25 state (rebuilt on each learn_from_batch)
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True

    def _rebuild_index(self) -> None:
        """Rebuild BM25 index from stored examples."""
        if not self.examples:
            self._idf = {}
            self._example_tokens = []
            self._avgdl = 100.0
            self._dirty = False
            return

        self._example_tokens = [
            _tokenize(ex.get("raw_question", ex["input"]))
            for ex in self.examples
        ]
        self._idf = _compute_idf(self._example_tokens)
        lengths = [len(t) for t in self._example_tokens]
        self._avgdl = sum(lengths) / len(lengths) if lengths else 100.0
        self._dirty = False

    def _select_examples(self, query: str) -> list[dict[str, str]]:
        """Select relevant + diverse examples for a given query using BM25."""
        if not self.examples:
            return []

        if self._dirty:
            self._rebuild_index()

        query_tokens = _tokenize(query)

        k = min(MAX_EXAMPLES, len(self.examples))
        selected_indices = _mmr_select_bm25(
            query_tokens,
            self._example_tokens,
            self._idf,
            k,
            self._avgdl,
            lambda_param=0.7,
        )

        return [self.examples[i] for i in selected_indices]

    def _format_examples_section(self, query: str) -> str:
        """Format selected examples as few-shot demonstrations."""
        selected = self._select_examples(query)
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
        examples_section = self._format_examples_section(input)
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
