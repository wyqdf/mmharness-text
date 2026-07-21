"""Hierarchical Group-Label Few-Shot Memory — two-stage coarse-to-fine classification.

Unlike all existing systems that present all labels at once for single-stage
classification, this system uses a TWO-STAGE hierarchical approach:

Stage 1 (Coarse): Present label GROUPS (clusters of related labels) and ask
the model to identify which GROUP the input belongs to. This reduces the
classification from N labels to ~N/3 groups.

Stage 2 (Fine): Present examples ONLY from the selected group and ask the
model to choose the specific label within that group.

Why this is fundamentally different:
- label_name_guided_fewshot: Single stage, all 143 labels at once → model
  must scan the entire taxonomy
- THIS SYSTEM: Two stages, first ~47 groups then ~3 labels → model makes
  two easier decisions instead of one hard one

This mirrors how humans classify: first identify the general category
(e.g., "property crime"), then narrow down (e.g., "theft vs. vandalism").
The coarse stage eliminates 2/3 of candidates, making the fine stage much
easier.

The grouping is based on character overlap (same as label_name_guided_fewshot's
taxonomy display), but here it's used as a DECISION STRUCTURE, not just display
format. The model actively navigates the hierarchy.

Mechanism: Exploration axis (A: Prompt template) — hierarchical decision
structure instead of flat classification. Novel prompt architecture that
decomposes a hard classification into two easier sub-problems.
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


def _format_group_name(group: list[str]) -> str:
    """Create a descriptive name for a label group."""
    if len(group) == 1:
        return group[0]
    # Find shared characters
    if len(group) <= 3:
        return " / ".join(sorted(group))
    # For larger groups, show first few + count
    sorted_group = sorted(group)
    shared_chars = set(sorted_group[0])
    for label in sorted_group[1:]:
        shared_chars &= set(label)
    if shared_chars:
        shared_str = "".join(sorted(shared_chars))
        return f"[{shared_str}] ({len(group)} categories: {', '.join(sorted_group[:3])}...)"
    return f"Group of {len(group)}: {', '.join(sorted_group[:3])}..."


class HierarchicalGroupLabelFewshot(MemorySystem):
    """Two-stage hierarchical classification with label groups."""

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
        self._label_to_group: dict[str, int] = {}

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
        self._label_to_group = {}
        for gi, group in enumerate(self._label_groups):
            for label in group:
                self._label_to_group[label] = gi
        self._groups_dirty = False

    def _format_group_list(self) -> str:
        """Format the list of label groups for Stage 1."""
        lines = ["**Category Groups** (choose the most relevant group):"]
        for i, group in enumerate(self._label_groups):
            group_name = _format_group_name(group)
            lines.append(f"  Group {i+1}: {group_name}")
        return "\n".join(lines)

    def _select_examples_from_group(
        self, query: str, group_labels: set[str], seed: int | None = None
    ) -> str:
        """Retrieve examples only from the selected label group."""
        if not self.all_examples:
            return ""

        if self._dirty:
            self._rebuild_index()

        query_tokens = _tokenize(query)
        rng = random.Random(seed) if seed is not None else random.Random(42)

        # Filter to examples in the selected group
        group_indices = [
            i for i, ex in enumerate(self.all_examples)
            if ex["target"] in group_labels
        ]

        if not group_indices:
            return ""

        group_token_lists = [self._example_tokens[i] for i in group_indices]
        k = min(MAX_EXAMPLES, len(group_indices))
        selected_local = _mmr_select_bm25(
            query_tokens,
            group_token_lists,
            self._idf,
            k,
            self._avgdl,
            lambda_param=0.7,
        )

        # Map back to global indices
        selected_indices = [group_indices[li] for li in selected_local]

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

    def _select_and_organize_all(self, query: str, seed: int | None = None) -> str:
        """Retrieve relevant examples via BM25, organize by label (for fallback)."""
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

    def predict(self, input: str) -> tuple[str, dict[str, Any]]:
        seed = _seed_for_input(input)

        if self._groups_dirty:
            self._rebuild_label_groups()

        # If very few groups (≤3), skip hierarchy and use flat classification
        if len(self._label_groups) <= 3:
            examples_section = self._select_and_organize_all(input, seed=seed)
            flat_labels = ", ".join(sorted(self.label_buckets.keys()))
            prompt = FLAT_PROMPT.format(
                label_list=flat_labels,
                examples_section=examples_section,
                input=input,
            )
            response = self.call_llm(prompt)
            answer = extract_json_field(response, "final_answer")
            return answer, {
                "full_response": response,
                "stage": "flat",
                "num_labels": len(self.label_buckets),
                "num_examples": len(self.all_examples),
            }

        # Stage 1: Identify the group
        group_list = self._format_group_list()
        # Also provide a few top BM25 examples for context (from all labels)
        context_examples = self._select_and_organize_all(input, seed=seed)

        stage1_prompt = STAGE1_PROMPT.format(
            group_list=group_list,
            context_examples=context_examples,
            input=input,
        )
        stage1_response = self.call_llm(stage1_prompt)
        group_answer = extract_json_field(stage1_response, "group")

        # Parse the group number
        selected_group_idx = None
        group_match = re.search(r'(\d+)', group_answer)
        if group_match:
            selected_group_idx = int(group_match.group(1)) - 1  # 1-indexed to 0-indexed

        # Validate group index
        if selected_group_idx is not None and 0 <= selected_group_idx < len(self._label_groups):
            selected_labels = set(self._label_groups[selected_group_idx])
        else:
            # Fallback: try to match group name to labels
            selected_labels = set()
            for group in self._label_groups:
                for label in group:
                    if label in group_answer:
                        selected_labels.add(label)
            if not selected_labels:
                # Ultimate fallback: use all labels
                selected_labels = set(self.label_buckets.keys())

        # Stage 2: Classify within the selected group
        group_examples = self._select_examples_from_group(input, selected_labels, seed=seed)

        # Format the candidate labels for stage 2
        candidate_labels = sorted(selected_labels)
        if len(candidate_labels) <= 10:
            label_display = ", ".join(candidate_labels)
        else:
            label_display = ", ".join(candidate_labels[:10]) + f" ... ({len(candidate_labels)} total)"

        stage2_prompt = STAGE2_PROMPT.format(
            candidate_labels=label_display,
            examples_section=group_examples,
            input=input,
        )
        stage2_response = self.call_llm(stage2_prompt)
        final_answer = extract_json_field(stage2_response, "final_answer")

        return final_answer, {
            "full_response": stage2_response,
            "stage1_response": stage1_response,
            "selected_group": group_answer,
            "selected_group_idx": selected_group_idx,
            "num_candidates": len(candidate_labels),
            "stage": "hierarchical",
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
        group_list = self._format_group_list()
        last_input = self.all_examples[-1].get(
            "raw_question", self.all_examples[-1]["input"]
        )
        examples = self._select_and_organize_all(last_input)
        return len(group_list) + len(examples)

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


STAGE1_PROMPT = """You are classifying a problem into one of the category groups below.

**Step 1: Identify the most relevant category group.**

{group_list}

**Some relevant examples for context:**
{context_examples}

**Problem:**
{input}

**Instructions:**
- Look at the problem and the context examples above
- Identify which CATEGORY GROUP (by number) the problem most likely belongs to
- Choose the single most relevant group number

Respond in JSON format:
{{"reasoning": "[which group matches and why]", "group": "[group number, e.g., '3']"}}"""


STAGE2_PROMPT = """You are classifying a problem into one specific category.

The problem has been identified as belonging to one of these categories:
**Candidate categories:** {candidate_labels}

**Examples from these categories:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Choose the SINGLE most specific category that matches the problem
- Use the examples to guide your decision
- If multiple categories seem possible, choose the most specific one

Respond in JSON format:
{{"reasoning": "[your reasoning about which category matches]", "final_answer": "[your answer]"}}"""


FLAT_PROMPT = """Solve the classification problem below.

**Available categories:** {label_list}

**Examples:**
{examples_section}

**Problem:**
{input}

**Instructions:**
- Choose the category that best matches the problem
- Use the examples to guide your decision

Respond in JSON format:
{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""
