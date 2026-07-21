"""Rule-Distilled Few-Shot Memory — uses LLM-generated decision rules alongside examples.

Unlike systems that only use raw training examples as few-shot demonstrations,
this system uses the LLM to DISTILL concise decision rules from the training data.
Rules provide compact discriminative guidance that complements raw examples.

The system:
1. During training, accumulates examples in label buckets
2. When labels change, triggers rule distillation via LLM:
   - For each label, generates a concise rule distinguishing it from similar labels
3. At prediction time, presents BOTH:
   - Distilled decision rules for all labels (compact, always fits in budget)
   - BM25-retrieved examples organized by label (for concrete patterns)
4. The model uses rules for initial candidate identification, then examples for confirmation

This targets exploration axis (F: LLM usage in learning). The key innovation is
USING THE LLM FOR KNOWLEDGE DISTILLATION during learning, not just for prediction.
The distilled rules capture semantic decision logic that raw examples cannot express
compactly.

Previous attempts:
- rule_induction_memory (iter 5): FAILED — used rules ALONE without examples, and
  tried to classify based solely on rules. Rules were generated per-example, not per-label.
- llm_category_description_fewshot (iter 9): FAILED — generated verbose descriptions
  that consumed too much context without adding discriminative value.

This system is fundamentally different:
- Rules are CONCISE (1 sentence per label, not a paragraph)
- Rules focus on DISTINGUISHING similar labels (not describing each label in isolation)
- Rules AUGMENT examples, they don't replace them
- Rules are generated ONCE from all training data, not per-example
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
MAX_EXAMPLES = 40  # Slightly fewer to leave room for rules
RULE_DISTILL_THRESHOLD = 5  # Re-distill rules after this many new labels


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


class RuleDistilledFewshot(MemorySystem):
    """Few-shot memory with LLM-distilled decision rules.

    Generates concise decision rules from training examples, then presents
    rules alongside BM25-retrieved examples at prediction time.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self.distilled_rules: dict[str, str] = {}  # label -> rule text
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        self._rules_dirty = True
        self._last_distill_label_count = 0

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

    def _distill_rules(self) -> None:
        """Use LLM to generate concise decision rules for all labels."""
        labels = sorted(self.label_buckets.keys())
        if not labels:
            self._rules_dirty = False
            return

        # Build label-to-examples mapping for the prompt
        label_info = []
        for label in labels:
            examples = self.label_buckets[label]
            # Show up to 3 example inputs per label
            sample_inputs = []
            for ex in examples[:3]:
                q = ex.get("raw_question", ex["input"])
                if len(q) > 150:
                    q = q[:150] + "..."
                sample_inputs.append(q)
            label_info.append({
                "label": label,
                "count": len(examples),
                "samples": sample_inputs,
            })

        # Batch labels to keep prompt manageable (max ~30 labels per batch)
        batch_size = 30
        all_rules = {}

        for batch_start in range(0, len(label_info), batch_size):
            batch = label_info[batch_start:batch_start + batch_size]

            # Format batch for the LLM
            labels_text = ""
            for info in batch:
                samples_text = "\n".join(f"  - {s}" for s in info["samples"])
                labels_text += f"\nLabel: {info['label']} ({info['count']} examples)\n{samples_text}\n"

            prompt = RULE_DISTILL_PROMPT.format(labels_text=labels_text)
            response = self.call_llm(prompt)

            # Extract rules from response
            rules_text = extract_json_field(response, "rules")
            if not rules_text:
                # Try to parse the full response as rules
                rules_text = response

            # Parse individual rules: expect format "label: rule" per line
            for line in rules_text.split("\n"):
                line = line.strip()
                if not line or ":" not in line:
                    continue
                # Try to match "label: rule" format
                for label in [l for l in labels if l in line]:
                    rule_part = line.split(label, 1)[1].strip()
                    if rule_part.startswith(":") or rule_part.startswith("："):
                        rule_part = rule_part[1:].strip()
                    if rule_part and len(rule_part) > 5:
                        all_rules[label] = rule_part[:200]  # Cap rule length
                        break

        self.distilled_rules = all_rules
        self._rules_dirty = False
        self._last_distill_label_count = len(labels)

    def _format_rules_section(self) -> str:
        """Format distilled rules as a compact reference section."""
        if not self.distilled_rules:
            return ""

        lines = ["**Decision Rules (for quick reference):**"]
        for label in sorted(self.distilled_rules.keys()):
            rule = self.distilled_rules[label]
            lines.append(f"- **{label}**: {rule}")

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

        # Distill rules if needed
        if self._rules_dirty and self.label_buckets:
            self._distill_rules()

        rules_section = self._format_rules_section()
        examples_section = self._select_and_organize(input, seed=seed)

        prompt = PROMPT_TEMPLATE.format(
            rules_section=rules_section,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "num_rules": len(self.distilled_rules),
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

        # Trigger rule distillation if labels changed significantly
        new_label_count = len(self.label_buckets)
        if new_label_count - self._last_distill_label_count >= RULE_DISTILL_THRESHOLD:
            self._rules_dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        rules = self._format_rules_section()
        last_input = self.all_examples[-1].get("raw_question", self.all_examples[-1]["input"])
        examples = self._select_and_organize(last_input)
        return len(rules) + len(examples)

    def get_state(self) -> str:
        if self._rules_dirty and self.label_buckets:
            self._distill_rules()
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "distilled_rules": self.distilled_rules,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self.distilled_rules = data.get("distilled_rules", {})
        self._dirty = True
        self._rules_dirty = not bool(self.distilled_rules)


RULE_DISTILL_PROMPT = """You are a classification expert. Given the following labels and example inputs for each label, generate a CONCISE decision rule for each label that helps distinguish it from similar labels.

Each rule should be ONE sentence that captures the KEY discriminative feature — what makes this label unique compared to others. Focus on:
- Specific keywords or patterns that indicate this label
- The boundary between this label and similar ones
- What to look for (or NOT look for) when deciding

{labels_text}

Respond in JSON format with a single "rules" field containing all rules, one per line:
{{"rules": "label1: rule text\\nlabel2: rule text\\n..."}}

Rules should be concise (under 30 words each). Focus on DISCRIMINATION, not description."""


PROMPT_TEMPLATE = """Solve the classification problem below.

{rules_section}

## Relevant Examples

{examples_section}

## Problem

{input}

## Instructions

1. FIRST, use the decision rules above to identify which category best matches the problem.
2. THEN, use the examples to confirm your choice.
3. If multiple categories seem possible, choose the most specific one that fully matches.

Respond in JSON format:
{{"reasoning": "[your reasoning about which category matches and why]", "final_answer": "[your answer]"}}"""
