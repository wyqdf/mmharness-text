"""Focused Discrimination Few-Shot Memory — two-stage with binary discrimination.

Unlike self_correcting_fewshot which uses open-ended self-critique ("is your
reasoning correct?"), this system uses FOCUSED BINARY DISCRIMINATION between
the top-2 candidate labels.

The mechanism:
1. Stage 1: BM25 retrieval + label headers → initial prediction (same as
   self_correcting_fewshot)
2. Stage 2: Identify the top-2 candidate labels from the initial prediction.
   Retrieve examples ONLY from those two labels. Ask a focused binary question:
   "Here are examples of label A and label B. Which does this input match?"
3. Use the discrimination result as the final answer.

Why this is fundamentally different from self-critique:
- Self-critique: "Critique your reasoning" → open-ended, model may defend its
  initial answer (anchoring bias)
- Focused discrimination: "Is this A or B?" → binary choice, model must actively
  compare against specific alternatives

This is inspired by how human experts classify: narrow to 2-3 candidates, then
use distinguishing features to pick the right one.

Targets exploitation axis (F: LLM usage in prediction).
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
MAX_DISCRIMINATION_EXAMPLES = 8  # Per label in discrimination stage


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


def _group_labels_by_shared_chars(
    labels: list[str], min_shared: int = 2
) -> list[list[str]]:
    """Group labels that share significant character overlap."""
    label_sets = {l: set(l) for l in labels}
    used = set()
    groups = []
    for label in sorted(labels, key=len, reverse=True):
        if label in used:
            continue
        group = [label]
        used.add(label)
        label_chars = label_sets[label]
        for other in sorted(labels, key=len, reverse=True):
            if other in used:
                continue
            other_chars = label_sets[other]
            shared = label_chars & other_chars
            union = label_chars | other_chars
            if len(shared) >= min_shared and len(shared) / len(union) >= 0.25:
                group.append(other)
                used.add(other)
        groups.append(group)
    for label in labels:
        if label not in used:
            groups.append([label])
    return groups


class FocusedDiscriminationFewshot(MemorySystem):
    """Two-stage classification: initial prediction → focused discrimination.

    Stage 1: Label taxonomy + BM25 examples → initial prediction
    Stage 2: Retrieve examples from top-2 candidate labels only →
             focused binary discrimination question
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        self._label_groups: list[list[str]] = []
        self._groups_dirty = True
        # Per-label BM25 token lists for label-level scoring
        self._label_example_indices: dict[str, list[int]] = defaultdict(list)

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
        # Build per-label index
        self._label_example_indices = defaultdict(list)
        for i, ex in enumerate(self.all_examples):
            self._label_example_indices[ex["target"]].append(i)
        self._dirty = False

    def _rebuild_label_groups(self) -> None:
        labels = sorted(self.label_buckets.keys())
        self._label_groups = _group_labels_by_shared_chars(labels, min_shared=2)
        self._groups_dirty = False

    def _format_label_taxonomy(self) -> str:
        if not self._label_groups:
            return ""
        lines = ["**All Available Categories (grouped by type):**"]
        for group in self._label_groups:
            if len(group) > 1:
                lines.append("")
                for label in sorted(group):
                    similar = [
                        other for other in group
                        if other != label and len(set(label) & set(other)) >= 2
                    ]
                    if similar:
                        hint_parts = []
                        for s in similar[:2]:
                            unique_chars = set(label) - set(s)
                            if unique_chars:
                                hint_parts.append(
                                    f"vs '{s}': look for {''.join(sorted(unique_chars))}"
                                )
                        hint = f" ({'; '.join(hint_parts)})" if hint_parts else ""
                    else:
                        hint = ""
                    lines.append(f"- {label}{hint}")
            else:
                lines.append(f"- {group[0]}")
        return "\n".join(lines)

    def _select_and_organize(self, query: str, seed: int | None = None) -> str:
        """Retrieve relevant examples via BM25, organize by label."""
        if not self.all_examples:
            return ""
        if self._dirty:
            self._rebuild_index()
        query_tokens = _tokenize(query)
        rng = random.Random(seed) if seed is not None else random.Random(42)
        k = min(MAX_EXAMPLES, len(self.all_examples))
        selected_indices = _mmr_select_bm25(
            query_tokens, self._example_tokens, self._idf,
            k, self._avgdl, lambda_param=0.7,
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

    def _get_label_bm25_scores(self, query_tokens: list[str]) -> dict[str, float]:
        """Get aggregate BM25 score per label for the query."""
        if self._dirty:
            self._rebuild_index()
        label_scores: dict[str, float] = {}
        for label, indices in self._label_example_indices.items():
            if not indices:
                continue
            scores = [
                _bm25_score(query_tokens, self._example_tokens[i], self._idf, avgdl=self._avgdl)
                for i in indices
            ]
            # Use max score as representative (best example for this label)
            label_scores[label] = max(scores) if scores else 0.0
        return label_scores

    def _extract_predicted_label(self, response: str) -> str:
        """Extract the predicted label from the initial response."""
        answer = extract_json_field(response, "final_answer")
        # Clean up common formatting
        answer = answer.strip()
        # Remove common prefixes/suffixes
        for prefix in ["[罪名]", "[分类]", "[类别]"]:
            if answer.startswith(prefix):
                answer = answer[len(prefix):]
        for suffix in ["<eoa>", "<end>"]:
            if answer.endswith(suffix):
                answer = answer[:-len(suffix)]
        return answer.strip()

    def _find_second_label(
        self, predicted_label: str, query_tokens: list[str]
    ) -> str:
        """Find the second-most-likely label (for discrimination)."""
        label_scores = self._get_label_bm25_scores(query_tokens)
        if not label_scores:
            return ""
        # Sort by score descending
        sorted_labels = sorted(label_scores.items(), key=lambda x: -x[1])
        # Find the first label that's different from the prediction
        for label, score in sorted_labels:
            if label != predicted_label:
                return label
        return ""

    def _select_label_examples(
        self, label: str, query_tokens: list[str], seed: int
    ) -> list[dict[str, str]]:
        """Select top examples from a specific label, ranked by BM25 relevance."""
        if self._dirty:
            self._rebuild_index()
        indices = self._label_example_indices.get(label, [])
        if not indices:
            return []
        rng = random.Random(seed)
        scored = [
            (i, _bm25_score(query_tokens, self._example_tokens[i], self._idf, avgdl=self._avgdl))
            for i in indices
        ]
        scored.sort(key=lambda x: -x[1])
        # Take top examples, with some randomness
        top_k = min(MAX_DISCRIMINATION_EXAMPLES * 2, len(scored))
        top_indices = [s[0] for s in scored[:top_k]]
        rng.shuffle(top_indices)
        return [self.all_examples[i] for i in top_indices[:MAX_DISCRIMINATION_EXAMPLES]]

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        if self._groups_dirty:
            self._rebuild_label_groups()

        taxonomy = self._format_label_taxonomy()
        examples_section = self._select_and_organize(input, seed=seed)

        # Stage 1: Initial prediction with full context
        initial_prompt = INITIAL_PROMPT.format(
            taxonomy=taxonomy,
            examples_section=examples_section,
            input=input,
        )
        initial_response = self.call_llm(initial_prompt)
        initial_answer = extract_json_field(initial_response, "final_answer")
        predicted_label = self._extract_predicted_label(initial_response)

        # Stage 2: Focused discrimination between top-2 labels
        query_tokens = _tokenize(input)
        second_label = self._find_second_label(predicted_label, query_tokens)

        final_answer = initial_answer
        corrected = False
        discrimination_response = ""

        if second_label and predicted_label in self.label_buckets:
            # Retrieve examples from both candidate labels
            label_a_examples = self._select_label_examples(
                predicted_label, query_tokens, seed
            )
            label_b_examples = self._select_label_examples(
                second_label, query_tokens, seed + 1
            )

            if label_a_examples and label_b_examples:
                # Format focused discrimination context
                section_a = f"### Category: {predicted_label}\n"
                for ex in label_a_examples:
                    q = ex.get("raw_question", ex["input"])
                    section_a += f"Q: {q}\nA: {predicted_label}\n\n"

                section_b = f"### Category: {second_label}\n"
                for ex in label_b_examples:
                    q = ex.get("raw_question", ex["input"])
                    section_b += f"Q: {q}\nA: {second_label}\n\n"

                disc_prompt = DISCRIMINATION_PROMPT.format(
                    label_a=predicted_label,
                    label_b=second_label,
                    section_a=section_a,
                    section_b=section_b,
                    input=input,
                    initial_answer=predicted_label,
                )
                discrimination_response = self.call_llm(disc_prompt)
                disc_answer = extract_json_field(discrimination_response, "final_answer")

                # Use discrimination result if it's a valid label
                if disc_answer in (predicted_label, second_label):
                    final_answer = disc_answer
                    corrected = disc_answer != initial_answer

        return final_answer, {
            "initial_answer": initial_answer,
            "predicted_label": predicted_label,
            "second_label": second_label,
            "corrected": corrected,
            "discrimination_response": discrimination_response,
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
        self._groups_dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        if self._groups_dirty:
            self._rebuild_label_groups()
        taxonomy = self._format_label_taxonomy()
        last_input = self.all_examples[-1].get(
            "raw_question", self.all_examples[-1]["input"]
        )
        examples = self._select_and_organize(last_input)
        return len(taxonomy) + len(examples)

    def get_state(self) -> str:
        if self._groups_dirty and self.label_buckets:
            self._rebuild_label_groups()
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "label_groups": self._label_groups,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self._label_groups = data.get("label_groups", [])
        self._dirty = True
        self._groups_dirty = not bool(self._label_groups)


INITIAL_PROMPT = """Solve the classification problem below.

{taxonomy}

## Relevant Examples

{examples_section}

## Problem

{input}

## Instructions

1. FIRST, scan the category list above to identify which category best matches the problem.
   - Pay close attention to disambiguation hints when categories are similar.
   - The category names themselves describe what each category means.

2. THEN, use the examples to confirm your choice.

3. If multiple categories seem possible, choose the most specific one that fully matches.

Respond in JSON format:
{{"reasoning": "[your reasoning about which category matches and why]", "final_answer": "[your answer]"}}"""


DISCRIMINATION_PROMPT = """You need to classify the input below into ONE of exactly two categories.

## The Two Candidate Categories

{section_a}

{section_b}

## The Input to Classify

{input}

## Initial Prediction

Your initial prediction was: **{initial_answer}**

## Your Task

Based on the examples above from each category, determine which of the two categories
better matches the input. Focus on the DISTINGUISHING features:
- What makes Category "{label_a}" different from Category "{label_b}"?
- Which set of examples is most similar to the input?

You MUST choose one of the two categories: "{label_a}" or "{label_b}".

Respond in JSON format:
{{"reasoning": "[compare the input against both categories' examples, noting distinguishing features]", "final_answer": "[your answer — must be exactly \"{label_a}\" or \"{label_b}\"]"}}"""
