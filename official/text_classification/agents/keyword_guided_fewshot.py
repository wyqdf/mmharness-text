"""Keyword-Guided Few-Shot Memory - extracts discriminative keywords per label.

Unlike systems that just store examples, this system:
1. Accumulates training examples grouped by label
2. After each batch, computes per-label TF-IDF to find discriminative terms
3. At prediction time, presents BOTH few-shot examples AND a compact
   "key features" section showing the most distinguishing terms per label

This targets exploitation axis (B: Memory content) and exploration axis
(F: LLM usage in learning). The key innovation is using information-theoretic
feature extraction (TF-IDF) to compress label knowledge into compact keyword
lists that complement few-shot examples.

The mechanism is fundamentally different from confusion_aware_fewshot (which
added generic discrimination tips). Here we extract data-driven discriminative
features — terms that are frequent in one label but rare in others. These
compact keyword guides help the model focus on distinguishing features without
adding noise.

Key advantages over confusion_aware_fewshot:
- Data-driven (TF-IDF) vs heuristic-based tips
- Compact keyword lists vs verbose discrimination paragraphs
- Works for any domain (chemical, medical, legal) because features are
  extracted from actual training data, not hand-crafted rules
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
TOP_KEYWORDS_PER_LABEL = 8  # Number of discriminative keywords per label


def _seed_for_input(input: str) -> int:
    return int.from_bytes(hashlib.sha256(input.encode()).digest()[:8], "big")


def _tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())


def _compute_label_keywords(
    label_buckets: dict[str, list[dict[str, str]]],
    top_k: int = TOP_KEYWORDS_PER_LABEL,
) -> dict[str, list[str]]:
    """Extract the most discriminative keywords per label using TF-IDF.

    For each label, compute the average TF-IDF of each term across its examples,
    then subtract the average TF-IDF across all OTHER labels. The top-k terms
    with the highest differential score are the most discriminative.
    """
    if not label_buckets:
        return {}

    # Build corpus: tokenize all examples
    all_docs = []
    label_docs: dict[str, list[list[str]]] = {}
    for label, examples in label_buckets.items():
        docs = [_tokenize(ex.get("raw_question", ex["input"])) for ex in examples]
        label_docs[label] = docs
        all_docs.extend(docs)

    if not all_docs:
        return {}

    # Compute global IDF
    n = len(all_docs)
    df: Counter = Counter()
    for doc in all_docs:
        for token in set(doc):
            df[token] += 1
    idf = {}
    for token, freq in df.items():
        idf[token] = math.log((n - freq + 0.5) / (freq + 0.5) + 1)

    # Compute per-label average TF-IDF
    label_tfidf: dict[str, dict[str, float]] = {}
    for label, docs in label_docs.items():
        tfidf_sum: Counter = Counter()
        for doc in docs:
            tf = Counter(doc)
            for token, count in tf.items():
                tfidf_sum[token] += count * idf.get(token, 0)
        n_docs = len(docs) if docs else 1
        label_tfidf[label] = {token: score / n_docs for token, score in tfidf_sum.items()}

    # For each label, find terms with highest differential (label-specific vs others)
    result: dict[str, list[str]] = {}
    for label in label_buckets:
        label_scores = label_tfidf.get(label, {})
        # Compute average score across OTHER labels
        other_labels = [l for l in label_buckets if l != label]
        other_avg: dict[str, float] = {}
        for token in label_scores:
            total = sum(label_tfidf.get(l, {}).get(token, 0) for l in other_labels)
            other_avg[token] = total / max(len(other_labels), 1)

        # Differential score: how much more discriminative for this label
        differential = {
            token: label_scores[token] - other_avg.get(token, 0)
            for token in label_scores
            if label_scores[token] - other_avg.get(token, 0) > 0
        }

        # Top-k by differential
        sorted_terms = sorted(differential.items(), key=lambda x: -x[1])
        result[label] = [term for term, score in sorted_terms[:top_k]]

    return result


class KeywordGuidedFewshot(MemorySystem):
    """Few-shot memory with extracted discriminative keywords per label.

    Stores all training examples and extracts per-label discriminative keywords
    using TF-IDF analysis. At prediction time, presents both few-shot examples
    and a compact keyword guide showing the most distinguishing features per label.
    """

    def __init__(self, llm: LLMCallable):
        super().__init__(llm)
        self.label_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.all_examples: list[dict[str, str]] = []
        self.label_keywords: dict[str, list[str]] = {}
        self._keywords_dirty = True

    def _rebuild_keywords(self) -> None:
        """Recompute discriminative keywords from current training data."""
        self.label_keywords = _compute_label_keywords(self.label_buckets)
        self._keywords_dirty = False

    def _format_keyword_guide(self) -> str:
        """Format the discriminative keyword guide section."""
        if not self.label_keywords:
            return ""

        lines = ["**Key Distinguishing Features by Category:**"]
        for label in sorted(self.label_keywords.keys()):
            keywords = self.label_keywords[label]
            if keywords:
                kw_str = ", ".join(keywords)
                lines.append(f"- **{label}**: {kw_str}")
        return "\n".join(lines)

    def _format_examples_section(self, seed: int | None = None) -> str:
        """Format examples as few-shot demonstrations with label headers."""
        if not self.all_examples:
            return ""

        rng = random.Random(seed) if seed is not None else random.Random(42)

        labels = sorted(self.label_buckets.keys())
        if not labels:
            return ""

        labels_shuffled = list(labels)
        rng.shuffle(labels_shuffled)

        sections = []
        total_chars = 0

        for label in labels_shuffled:
            bucket = self.label_buckets[label]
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

        if self._keywords_dirty and self.all_examples:
            self._rebuild_keywords()

        examples_section = self._format_examples_section(seed=seed)
        keyword_guide = self._format_keyword_guide()

        prompt = PROMPT_TEMPLATE.format(
            keyword_guide=keyword_guide,
            examples_section=examples_section,
            input=input,
        )
        response = self.call_llm(prompt)
        answer = extract_json_field(response, "final_answer")
        return answer, {
            "full_response": response,
            "num_labels": len(self.label_buckets),
            "num_examples": len(self.all_examples),
            "has_keywords": bool(self.label_keywords),
        }

    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
        for r in batch_results:
            label = r["ground_truth"]
            ex = {"input": r["input"], "target": r["ground_truth"]}
            if "raw_question" in r:
                ex["raw_question"] = r["raw_question"]
            self.label_buckets[label].append(ex)
            self.all_examples.append(ex)
        self._keywords_dirty = True

    def get_context_length(self) -> int:
        seed = 42
        examples_section = self._format_examples_section(seed=seed)
        keyword_guide = self._format_keyword_guide()
        return len(keyword_guide) + len(examples_section)

    def get_state(self) -> str:
        if self._keywords_dirty and self.all_examples:
            self._rebuild_keywords()
        return json.dumps({
            "label_buckets": dict(self.label_buckets),
            "all_examples": self.all_examples,
            "label_keywords": self.label_keywords,
        }, indent=2, ensure_ascii=False)

    def set_state(self, state: str) -> None:
        data = json.loads(state)
        self.label_buckets = defaultdict(list, data.get("label_buckets", {}))
        self.all_examples = data.get("all_examples", [])
        self.label_keywords = data.get("label_keywords", {})
        self._keywords_dirty = not bool(self.label_keywords)


PROMPT_TEMPLATE = """Solve the problem below based on the examples and key features provided.

{keyword_guide}

{examples_section}

**Problem:**
{input}

**Instructions:**
- Use the key distinguishing features above to help identify the correct category
- Look at the category labels and examples to determine which category this problem belongs to
- Follow the patterns shown in the examples for the matching category
- Respond in JSON format

{{"reasoning": "[your reasoning]", "final_answer": "[your answer]"}}"""
