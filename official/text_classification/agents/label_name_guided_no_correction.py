"""Label-Name-Guided Few-Shot with Verification-Only Second Pass.

Unlike label_name_guided_fewshot (single pass, 48.7% avg) and
self_correcting_fewshot (two-pass with correction, 48.1% avg), this system
combines the best of both WITHOUT the harmful correction mechanism.

KEY INSIGHT from trace analysis: Self-correction is ALWAYS harmful.
- USPTO: 15 corrections, ALL wrong (0% help rate)
- LawBench: 1 correction, wrong (0% help rate)
- SD: 2 corrections, ALL wrong (0% help rate)

The improvement of self_correcting_fewshot over bm25_label_header_fewshot
comes from the better prompt template, NOT from correction.

This system:
1. Uses the label taxonomy from label_name_guided_fewshot (best on LawBench: 40.0%)
2. Makes an initial prediction (Pass 1)
3. Runs a VERIFICATION pass: checks if the predicted label exists in the
   retrieved examples or taxonomy. If yes, keep it. If no, re-classify
   with the label list as guidance.
4. Does NOT do self-critique or correction — only verifies label validity.

The verification step catches a specific failure mode: when the model
hallucinates a label that doesn't exist (e.g., predicts "经济犯" when
that's not a valid category). This is different from self-correction which
tries to improve reasoning — verification only checks structural validity.

Mechanism: Exploitation axis (F: LLM usage) — two-pass with verification
instead of correction. The second pass is a STRUCTURAL check, not a
reasoning critique.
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


class LabelNameGuidedNoCorrection(MemorySystem):
    """Label taxonomy guidance with verification-only second pass.

    Combines the taxonomy from label_name_guided_fewshot with a structural
    verification step that catches hallucinated labels without the harmful
    self-correction mechanism.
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
        self._all_labels: set[str] = set()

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

    def _rebuild_label_groups(self) -> None:
        labels = sorted(self.label_buckets.keys())
        self._label_groups = _group_labels_by_shared_chars(labels, min_shared=2)
        self._all_labels = set(labels)
        self._groups_dirty = False

    def _format_label_taxonomy(self) -> str:
        """Format the full label taxonomy grouped by shared character components."""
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

    def _format_compact_label_list(self) -> str:
        """Format a compact label list for the verification pass."""
        labels = sorted(self._all_labels)
        return "Valid categories: " + ", ".join(labels)

    def _select_and_organize(self, query: str, seed: int | None = None) -> tuple[str, set[str]]:
        """Retrieve relevant examples via BM25, then organize by label.
        Returns (formatted_text, set_of_retrieved_labels)."""
        if not self.all_examples:
            return "", set()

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
        retrieved_labels: set[str] = set()
        for i in selected_indices:
            ex = self.all_examples[i]
            label = ex["target"]
            by_label[label].append(ex)
            retrieved_labels.add(label)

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

        return "\n\n".join(sections), retrieved_labels

    def _label_is_valid(self, predicted_answer: str) -> bool:
        """Check if the predicted label exists in the known label set."""
        if not predicted_answer:
            return False
        # Direct match
        if predicted_answer in self._all_labels:
            return True
        # Check if any known label is contained in the prediction (for multi-label)
        for label in self._all_labels:
            if label in predicted_answer:
                return True
        # Check for close matches (edit distance ≤ 2 for typos)
        for label in self._all_labels:
            if len(label) > 3 and abs(len(label) - len(predicted_answer)) <= 2:
                # Simple character overlap check
                shared = len(set(label) & set(predicted_answer))
                if shared / max(len(set(label)), len(set(predicted_answer))) >= 0.7:
                    return True
        return False

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        if self._groups_dirty:
            self._rebuild_label_groups()

        taxonomy = self._format_label_taxonomy()
        examples_section, retrieved_labels = self._select_and_organize(input, seed=seed)

        # Pass 1: Initial prediction with taxonomy
        initial_prompt = INITIAL_PROMPT.format(
            taxonomy=taxonomy,
            examples_section=examples_section,
            input=input,
        )
        initial_response = self.call_llm(initial_prompt)
        initial_answer = extract_json_field(initial_response, "final_answer")

        # Structural verification: is the predicted label valid?
        label_valid = self._label_is_valid(initial_answer)

        if label_valid:
            # Label is valid — keep the initial answer (no correction)
            return initial_answer, {
                "full_response": initial_response,
                "initial_answer": initial_answer,
                "verified": True,
                "label_valid": True,
                "num_labels": len(self.label_buckets),
                "num_examples": len(self.all_examples),
                "num_groups": len(self._label_groups),
            }

        # Pass 2: Label is NOT valid — re-classify with compact label list
        compact_labels = self._format_compact_label_list()
        reclassify_prompt = RECLASSIFY_PROMPT.format(
            compact_labels=compact_labels,
            examples_section=examples_section,
            input=input,
            initial_answer=initial_answer,
        )
        reclassify_response = self.call_llm(reclassify_prompt)
        reclassify_answer = extract_json_field(reclassify_response, "final_answer")

        return reclassify_answer, {
            "full_response": reclassify_response,
            "initial_answer": initial_answer,
            "reclassified_answer": reclassify_answer,
            "verified": True,
            "label_valid": False,
            "reclassified": True,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "num_groups": len(self._label_groups),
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
        examples, _ = self._select_and_organize(last_input)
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
   - Pay close attention to disambiguation hints (e.g., "vs X: look for Y") when categories are similar.
   - The category names themselves describe what each category means.

2. THEN, use the examples to confirm your choice.

3. If multiple categories seem possible, choose the most specific one that fully matches.

Respond in JSON format:
{{"reasoning": "[your reasoning about which category matches and why]", "final_answer": "[your answer]"}}"""


RECLASSIFY_PROMPT = """Your previous answer was not a valid category. Please re-classify.

**Valid categories:**
{compact_labels}

**Relevant Examples:**
{examples_section}

**Problem:**
{input}

**Your previous invalid answer:** {initial_answer}

**Instructions:**
- Choose ONLY from the valid categories listed above
- Use the examples to guide your choice
- Pick the most specific category that matches the problem

Respond in JSON format:
{{"reasoning": "[your reasoning]", "final_answer": "[your answer - must be one of the valid categories]"}}"""
