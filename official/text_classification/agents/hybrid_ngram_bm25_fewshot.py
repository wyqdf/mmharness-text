"""Hybrid Character N-gram + BM25 Retrieval Few-Shot Memory.

Unlike bm25_label_header_fewshot which uses only word-level BM25 for retrieval,
this system combines BM25 with character n-gram scoring. Character n-grams capture
domain-specific patterns that word tokenization misses:
- Chemical SMILES fragments (e.g., "c1ccc", "C(=O)N")
- Chinese compound legal terms (e.g., "盗窃电", "力设备")
- Medical terminology character patterns

The hybrid approach:
1. Computes both BM25 word-level scores and character n-gram TF-IDF scores
2. Normalizes both score distributions to [0,1]
3. Blends with configurable alpha (default 0.7 for BM25, 0.3 for n-gram)
4. Applies MMR diversity on the blended scores
5. Organizes by label section headers

This targets exploration axis (C: Selection algorithm). The key novelty is the
MULTI-SIGNAL retrieval: BM25 captures term-level relevance while character n-grams
capture sub-word patterns. Neither alone handles all text types well — BM25 works
for natural language but fragments SMILES; n-grams capture SMILES but are noisy
for natural language. The blend handles both.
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
NGRAM_N = 3  # Character n-gram size


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


def _tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())


def _char_ngrams(text: str, n: int = NGRAM_N) -> list[str]:
    """Extract character n-grams from text."""
    text = text.lower().strip()
    return [text[i:i+n] for i in range(len(text) - n + 1)]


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


def _compute_ngram_idf(documents: list[list[str]]) -> dict[str, float]:
    """Compute IDF for character n-grams."""
    n = len(documents)
    df: Counter = Counter()
    for doc in documents:
        for ngram in set(doc):
            df[ngram] += 1
    idf = {}
    for ngram, freq in df.items():
        idf[ngram] = math.log((n - freq + 0.5) / (freq + 0.5) + 1)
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


def _ngram_tfidf_score(
    query_ngrams: list[str],
    doc_ngrams: set[str],
    ngram_idf: dict[str, float],
) -> float:
    """Compute TF-IDF score using character n-grams."""
    if not query_ngrams or not doc_ngrams:
        return 0.0
    q_tf = Counter(query_ngrams)
    score = 0.0
    for ng, qcount in q_tf.items():
        if ng in doc_ngrams:
            score += qcount * ngram_idf.get(ng, 1.0)
    return score


def _normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize scores to [0,1]."""
    if not scores:
        return []
    mn, mx = min(scores), max(scores)
    if mx == mn:
        return [1.0] * len(scores)
    return [(s - mn) / (mx - mn) for s in scores]


def _hybrid_mmr_select(
    query_tokens: list[str],
    query_ngrams: list[str],
    candidate_token_lists: list[list[str]],
    candidate_ngram_sets: list[set[str]],
    word_idf: dict[str, float],
    ngram_idf: dict[str, float],
    k: int,
    avgdl: float,
    alpha: float = 0.7,
    lambda_param: float = 0.7,
) -> list[int]:
    """Select top-k using hybrid BM25 + char n-gram scoring with MMR diversity."""
    # Compute raw scores
    bm25_scores = [
        _bm25_score(query_tokens, dt, word_idf, avgdl=avgdl)
        for dt in candidate_token_lists
    ]
    ngram_scores = [
        _ngram_tfidf_score(query_ngrams, dng, ngram_idf)
        for dng in candidate_ngram_sets
    ]

    # Normalize
    bm25_norm = _normalize_scores(bm25_scores)
    ngram_norm = _normalize_scores(ngram_scores)

    # Blend
    hybrid_scores = [
        alpha * b + (1 - alpha) * n
        for b, n in zip(bm25_norm, ngram_norm)
    ]

    # MMR selection on hybrid scores
    selected: list[int] = []
    remaining = list(range(len(candidate_token_lists)))

    for _ in range(k):
        if not remaining:
            break
        best_score = -float('inf')
        best_idx = -1
        for i in remaining:
            rel = hybrid_scores[i]
            max_sel_sim = 0.0
            if selected:
                # Diversity penalty using BM25 between candidates
                max_sel_sim = max(
                    _bm25_score(
                        candidate_token_lists[i],
                        candidate_token_lists[j],
                        word_idf,
                        avgdl=avgdl,
                    )
                    for j in selected
                )
                # Normalize the similarity penalty
                if max_sel_sim > 0:
                    all_sims = [
                        _bm25_score(candidate_token_lists[i], candidate_token_lists[j], word_idf, avgdl=avgdl)
                        for j in range(len(candidate_token_lists))
                        if j != i
                    ]
                    if all_sims:
                        sim_max = max(all_sims) if all_sims else 1.0
                        sim_min = min(all_sims) if all_sims else 0.0
                        if sim_max > sim_min:
                            max_sel_sim = (max_sel_sim - sim_min) / (sim_max - sim_min)
                        else:
                            max_sel_sim = 0.0

            score = lambda_param * rel - (1 - lambda_param) * max_sel_sim
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx >= 0:
            selected.append(best_idx)
            remaining.remove(best_idx)
    return selected


class HybridNgramBm25Fewshot(MemorySystem):
    """Few-shot memory with hybrid character n-gram + BM25 retrieval.

    Combines word-level BM25 with character n-gram TF-IDF for retrieval,
    then organizes examples by label section headers.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self._word_idf: dict[str, float] = {}
        self._ngram_idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._example_ngrams: list[set[str]] = []
        self._example_raw_texts: list[str] = []
        self._avgdl: float = 100.0
        self._dirty = True

    def _rebuild_index(self) -> None:
        if not self.all_examples:
            self._word_idf = {}
            self._ngram_idf = {}
            self._example_tokens = []
            self._example_ngrams = []
            self._example_raw_texts = []
            self._avgdl = 100.0
            self._dirty = False
            return

        self._example_raw_texts = [
            ex.get("raw_question", ex["input"]) for ex in self.all_examples
        ]
        self._example_tokens = [_tokenize(text) for text in self._example_raw_texts]
        self._example_ngrams = [
            set(_char_ngrams(text, NGRAM_N)) for text in self._example_raw_texts
        ]

        self._word_idf = _compute_idf(self._example_tokens)
        all_ngram_lists = [_char_ngrams(text, NGRAM_N) for text in self._example_raw_texts]
        self._ngram_idf = _compute_ngram_idf(all_ngram_lists)

        lengths = [len(t) for t in self._example_tokens]
        self._avgdl = sum(lengths) / len(lengths) if lengths else 100.0
        self._dirty = False

    def _select_and_organize(self, query: str, seed: int | None = None) -> str:
        """Retrieve via hybrid BM25+ngram, organize by label."""
        if not self.all_examples:
            return ""

        if self._dirty:
            self._rebuild_index()

        query_tokens = _tokenize(query)
        query_ngrams = _char_ngrams(query, NGRAM_N)
        rng = random.Random(seed) if seed is not None else random.Random(42)

        k = min(MAX_EXAMPLES, len(self.all_examples))
        selected_indices = _hybrid_mmr_select(
            query_tokens,
            query_ngrams,
            self._example_tokens,
            self._example_ngrams,
            self._word_idf,
            self._ngram_idf,
            k,
            self._avgdl,
            alpha=0.7,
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
