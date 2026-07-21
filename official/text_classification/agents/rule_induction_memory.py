"""Rule Induction Memory - LLM-generated classification rules from training examples.

Unlike systems that just store raw examples or extract keywords, this system:
1. Accumulates training examples grouped by label
2. After each batch, uses the LLM to generate natural language classification
   rules for each label based on the accumulated examples
3. At prediction time, presents BOTH the induced rules AND relevant examples

This targets exploration axis (F: LLM usage in learning) with a fundamentally
different mechanism from keyword_guided_fewshot:
- keyword_guided: extracts TF-IDF terms (statistical, surface-level)
- THIS SYSTEM: generates natural language decision rules (LLM-based, semantic)

The rules capture decision logic and reasoning patterns, not just discriminative
terms. For example, a rule might say "If the text describes symptoms of fever
AND rash AND joint pain, classify as dengue" — this is a structured decision
criterion that a keyword list cannot express.

Key mechanism: The LLM analyzes batches of examples per label and induces
generalizable rules. These rules are updated as more examples arrive, creating
a progressively refined decision framework. At prediction time, rules serve
as explicit criteria alongside few-shot examples.

The mechanism is fundamentally different from:
- keyword_guided_fewshot: TF-IDF keywords (statistical, word-level)
- confusion_aware_fewshot: generic tips (hand-crafted)
- THIS SYSTEM: LLM-induced rules (semantic, data-driven, structured)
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
RULE_UPDATE_THRESHOLD = 5  # Re-induce rules after this many new examples per label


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


class RuleInductionMemory(MemorySystem):
    """Few-shot memory with LLM-induced classification rules.

    Combines BM25+label-header retrieval with LLM-generated decision rules.
    Rules are induced from training examples and presented alongside examples
    at prediction time.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self.label_rules: dict[str, str] = {}  # label → natural language rules
        self._label_rule_version: dict[str, int] = {}  # track when rules were last updated
        self._idf: dict[str, float] = {}
        self._example_tokens: list[list[str]] = []
        self._avgdl: float = 100.0
        self._dirty = True
        self._rules_dirty_labels: set[str] = set()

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

    def _induce_rules_for_label(self, label: str) -> None:
        """Use LLM to generate classification rules for a label from its examples."""
        examples = self.label_buckets.get(label, [])
        if len(examples) < 2:
            self.label_rules[label] = ""
            self._rules_dirty_labels.discard(label)
            return

        # Sample up to 10 examples for rule induction (to stay within context)
        sample = examples if len(examples) <= 10 else random.sample(examples, 10)
        example_texts = []
        for ex in sample:
            q = ex.get("raw_question", ex["input"])
            # Truncate long examples
            if len(q) > 500:
                q = q[:500] + "..."
            example_texts.append(f"- {q}")

        examples_str = "\n".join(example_texts)
        # Get other labels for contrastive rules
        other_labels = [l for l in self.label_buckets if l != label]
        other_labels_str = ", ".join(sorted(other_labels)[:10]) if other_labels else "N/A"

        prompt = RULE_INDUCTION_PROMPT.format(
            label=label,
            other_labels=other_labels_str,
            examples_str=examples_str,
        )

        response = self.call_llm(prompt)
        rules = extract_json_field(response, "rules")
        self.label_rules[label] = rules
        self._label_rule_version[label] = len(examples)
        self._rules_dirty_labels.discard(label)

    def _update_rules_if_needed(self) -> None:
        """Re-induce rules for labels that have accumulated enough new examples."""
        for label in list(self._rules_dirty_labels):
            current_count = len(self.label_buckets.get(label, []))
            last_version = self._label_rule_version.get(label, 0)
            if current_count - last_version >= RULE_UPDATE_THRESHOLD or last_version == 0:
                self._induce_rules_for_label(label)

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

            # Add rules for this label if available
            rules = self.label_rules.get(label, "")
            if rules:
                rule_part = f"Rules: {rules}"
                section_parts.append(rule_part)
                label_chars += len(rule_part) + 2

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

        # Update rules if needed before prediction
        if self._rules_dirty_labels:
            self._update_rules_if_needed()

        examples_section = self._select_and_organize(input, seed=seed)

        # Build a separate rules summary section
        rules_summary = self._format_rules_summary()

        prompt = PROMPT_TEMPLATE.format(
            rules_summary=rules_summary,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "has_rules": bool(self.label_rules),
        }

    def _format_rules_summary(self) -> str:
        """Format a summary of all classification rules."""
        if not self.label_rules:
            return ""

        lines = ["**Classification Rules (learned from training data):**"]
        for label in sorted(self.label_rules.keys()):
            rules = self.label_rules.get(label, "")
            if rules:
                lines.append(f"- **{label}**: {rules}")
        return "\n".join(lines)

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = r["ground_truth"]
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.label_buckets[label].append(ex)
            self.all_examples.append(ex)
            self._rules_dirty_labels.add(label)
        self._dirty = True

    def get_context_length(self) -> int:
        if not self.all_examples:
            return 0
        last_input = self.all_examples[-1].get("raw_question", self.all_examples[-1]["input"])
        examples_section = self._select_and_organize(last_input)
        rules_summary = self._format_rules_summary()
        return len(examples_section) + len(rules_summary)

    def get_state(self) -> str:
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "label_rules": self.label_rules,
            "label_rule_version": self._label_rule_version,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self.label_rules = data.get("label_rules", {})
        self._label_rule_version = data.get("label_rule_version", {})
        self._dirty = True
        # Mark all labels with rules as needing version check
        self._rules_dirty_labels = set(self.label_buckets.keys())


RULE_INDUCTION_PROMPT = """You are analyzing training examples for a text classification task.
Your goal is to create concise, useful classification rules for the category "{label}".

**Examples belonging to category "{label}":**
{examples_str}

**Other categories in this task:** {other_labels_str}

**Your task:**
Based on the examples above, write 2-4 concise rules that help distinguish "{label}"
from other categories. Focus on:
1. Key features, patterns, or keywords that indicate this category
2. Structural patterns (e.g., format, length, style)
3. Semantic themes or topics characteristic of this category
4. How to distinguish this category from the most similar other categories

Be specific and data-driven. Avoid vague rules.

Respond in JSON format:
{{"rules": "[your 2-4 concise classification rules for this label, as a single text block]"}}"""


PROMPT_TEMPLATE = """Solve the problem below based on the classification rules and examples provided.

{rules_summary}

{examples_section}

**Problem:**
{input}

**Instructions:**
- First, check the classification rules above to identify which category this problem likely belongs to
- Then verify your choice against the examples shown
- Follow the patterns shown in the examples for the matching category
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""
