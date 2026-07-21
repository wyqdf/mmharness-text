"""Self-Correcting with Label List — adds a plain label list to the critique prompt.

The iter-8 combination (label_name_guided_self_correcting) failed because the full
taxonomy with disambiguation hints made prompts too long (27782 tokens on LawBench),
causing regressions on USPTO (-7.7pp) and SD (-4.0pp).

This system takes a MINIMAL approach: instead of the full taxonomy with character-overlap
grouping and disambiguation hints, it adds just the PLAIN LIST OF LABEL NAMES to the
critique prompt. This gives the critique step the ability to verify the predicted label
exists in the label list, without the prompt bloat of the full taxonomy.

Key differences from label_name_guided_self_correcting (iter 8):
- Iter 8: full taxonomy (grouped, with hints) → ~25000 chars of taxonomy alone
- THIS SYSTEM: plain label list → ~1500 chars for 143 labels

Key differences from self_correcting_fewshot:
- self_correcting: critique checks "is reasoning consistent with examples?"
- THIS SYSTEM: critique ALSO checks "does the predicted label exist in the label list?"

This targets exploitation axis (A: Prompt template). The mechanism change is adding
label awareness to the self-critique step via a compact label list.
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


class SelfCorrectingLabelList(MemorySystem):
    """Few-shot memory with two-pass self-correcting prediction + plain label list.

    Combines BM25+label-header retrieval with an LLM self-critique step.
    The critique prompt includes a plain list of all label names, enabling
    the model to verify its predicted label exists in the label space.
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

    def _format_label_list(self) -> str:
        """Format a plain list of all label names."""
        labels = sorted(self.label_buckets.keys())
        lines = ["**All Available Categories:**"]
        for label in labels:
            lines.append(f"- {label}")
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
        examples_section = self._select_and_organize(input, seed=seed)
        label_list = self._format_label_list()

        # Pass 1: Initial prediction
        initial_prompt = INITIAL_PROMPT.format(
            examples_section=examples_section,
            input=input,
        )
        initial_response = self.call_llm(initial_prompt)
        initial_answer = extract_json_field(initial_response, "final_answer")

        # Pass 2: Self-critique WITH label list
        critique_prompt = CRITIQUE_PROMPT.format(
            label_list=label_list,
            examples_section=examples_section,
            input=input,
            initial_response=initial_response,
        )
        critique_response = self.call_llm(critique_prompt)
        critique = extract_json_field(critique_response, "critique")
        should_correct = extract_json_field(critique_response, "should_correct")

        # Pass 3: Final prediction (only if critique suggests correction)
        if should_correct.lower() in ("true", "yes", "1"):
            correction_prompt = CORRECTION_PROMPT.format(
                label_list=label_list,
                examples_section=examples_section,
                input=input,
                initial_response=initial_response,
                critique=critique,
            )
            final_response = self.call_llm(correction_prompt)
            final_answer = extract_json_field(final_response, "final_answer")
            corrected = True
        else:
            final_response = initial_response
            final_answer = initial_answer
            corrected = False

        return final_answer, {
            "full_response": final_response,
            "initial_answer": initial_answer,
            "corrected": corrected,
            "critique": critique,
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
        examples = self._select_and_organize(last_input)
        label_list = self._format_label_list()
        return len(examples) + len(label_list)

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


INITIAL_PROMPT = """Solve the problem below based on the examples provided.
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


CRITIQUE_PROMPT = """You are reviewing an initial prediction for a classification task.

{label_list}

**Examples provided:**
{examples_section}

**Problem:**
{input}

**Initial prediction:**
{initial_response}

**Your task:**
Critically examine the initial prediction. Check:
1. Does the predicted category exist in the category list above? If not, find the closest valid category.
2. Is the reasoning consistent with the examples provided?
3. Does the predicted category match the pattern seen in similar examples?
4. Is there a more likely category based on the examples and the category list?
5. Are there any overlooked features that suggest a different category?

Respond in JSON format:
{{"critique": "[your analysis of the initial prediction - what's right or wrong]", "should_correct": "[true/false - whether the initial answer should be corrected]"}}"""


CORRECTION_PROMPT = """You are correcting a classification prediction based on a critique.

{label_list}

**Examples provided:**
{examples_section}

**Problem:**
{input}

**Initial prediction:**
{initial_response}

**Critique of initial prediction:**
{critique}

**Your task:**
Based on the critique above, make a corrected prediction. Pay attention to:
- The category list above — your answer must be one of these categories
- The examples and the issues identified in the critique
- Give your best final answer.

Respond in JSON format:
{{"reasoning": "[your corrected reasoning, addressing the critique]", "final_answer": "[your corrected answer]"}}"""
