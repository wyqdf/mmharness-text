# Domain Reference — Text Classification (mmharness-text-git-v2)

This is the **task binding** for the generic `mmharness` skill. The skill defines
the git-native evolution mechanics; this file defines *what* is being evolved,
*which* interface a candidate must satisfy, and *what* the reward vector means for
the text-classification domain. For *how to run the benchmark and write results
back to git*, see [`benchmark.md`](./benchmark.md).

---

## 1. Objective

Evolve a **general-purpose memory system** (a "harness") that classifies text by
learning from labeled examples at train time and predicting labels at eval time.
The optimization target is the **mechanism** — how examples are stored,
selected, organized, and turned into a prompt — **not** model weights and **not**
dataset-specific rules.

The reward is multi-objective: the harness must do well across three
heterogeneous classification tasks at once (see §4). A harness that spikes on one
task by overfitting its quirks is a failure.

---

## 2. Paths

| What | Path |
|---|---|
| Project root | `/home/yepeijie/workspace/mmharness/mmharness-text-git-v2` |
| Harness git repo (nodes = commits) | `harness/` (its own `.git`) |
| Candidate file at each commit | `harness/candidate.py` |
| Shared interface (do not re-implement) | `harness/memory_system.py`, `harness/llm.py` |
| Benchmark entrypoint | `benchmark/evaluate.py` |
| Model router (never bypass) | `model/client.py`, `model/config.toml` |
| Benchmark evidence | `benchmark/logs/<run-name>/evaluations/<evaluation_id>/<task>/` |
| Python | `/home/yepeijie/workspace/mmharness/.venv/bin/python` |

Baseline branches in the harness repo: `baseline/no_memory`,
`baseline/fewshot_all`. Start candidates from a
baseline or a strong prior `candidate/*` node.

---

## 3. Candidate contract

`candidate.py` MUST define a factory:

```python
def build_harness(llm) -> MemorySystem:
    ...
```

that returns an instance of a `MemorySystem` subclass. Required imports (the
files already exist in the harness repo — import, don't redefine):

```python
from llm import LLMCallable
from memory_system import MemorySystem, extract_json_field
```

The subclass MUST implement:

```python
def predict(self, input: str) -> tuple[str, dict[str, Any]]:
    # Return (answer, metadata). Must work at COLD START (no learning yet).

def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None:
    # Online feedback or offline labeled training data; see §5.

def get_state(self) -> str:
    # JSON-serializable snapshot of memory state.

def set_state(self, state: str) -> None:
    # Restore from get_state()'s output.
```

Rules:

- **Model access:** call `self.call_llm(prompt)` only. Do **not** touch
  `self._llm` directly, and do **not** build an API client — routing is the
  `model/` layer's job. This keeps model switching to `model/config.toml`.
- **Answer extraction:** if you ask the model for JSON, extract with
  `extract_json_field(response, "final_answer")` — not custom regex. The final
  answer field must be `{"final_answer": "..."}`.
- **Preserve the task instruction:** you may reorganize memory/context freely, but
  the original per-query task statement and output requirement inside `input`
  must survive into the final prompt.
- **Context length matters:** the results note also stores `ctx_vec`, the mean
  injected-context characters per task, derived from each complete trace row as
  `max(0, len(prompt_text) - len(input))`. `get_state()` itself is saved in
  `memory.json`; it is not used as the context-length measurement.

---

## 4. Reward vector

The benchmark evaluates three tasks; the reward vector is their **validation
accuracies**, in this fixed order:

```
r_vec = [ USPTO.val.accuracy,
          Symptom2Disease.val.accuracy,
          LawBench.val.accuracy ]        # K = 3
```

These tasks are deliberately heterogeneous (technical patent text / colloquial
symptom descriptions / legal text), so the three dimensions genuinely trade off —
this is what makes the Pareto frontier non-trivial. Reason **per dimension**:

- A mechanism that lifts one accuracy while sinking another is only worth
  committing if it Pareto-improves or fills a frontier gap.
- The scalar average `avg_val = mean(r_vec)` is the generalist score, but do
  **not** collapse to it while proposing — the per-dimension vector is the signal.

The authoritative `r_vec` for each node is whatever the benchmark writes into
`git notes --ref=results`. Compare nodes only when their results-note `mode`
matches. Do not overwrite authoritative results-note scores.

---

## 5. Learning semantics

The benchmark supports both learning protocols.

In **offline** mode, `learn_from_batch()` receives labeled training examples
directly:

```python
{
  "input": "...",          # the query text
  "prediction": "...",     # equals ground_truth during training
  "ground_truth": "...",   # the correct label
  "was_correct": True,
  "metadata": {}           # may include extra fields, e.g. "raw_question"
}
```

In **online** mode, the harness first calls `predict()` without seeing the
label. After prediction, `learn_from_batch()` receives feedback:

```python
{
  "input": "...",
  "prediction": "the harness prediction",
  "ground_truth": "the correct label",
  "was_correct": false,
  "metadata": {}
}
```

With `batch_size=1`, this is predict → reveal feedback → update for every
training sample. For larger batches, all predictions in the batch finish before
one update. Candidate implementations must work under both protocols.

Validation and test results are **never** fed back to `learn_from_batch()`. So
the harness must generalize from training examples alone. `predict()` must
produce a sensible answer even before any `learn_from_batch()` call (cold start).

---

## 6. Anti-overfitting (hard rules)

- Do **not** hardcode knowledge about any specific dataset, label set, or domain
  vocabulary.
- Do **not** write dataset names, label names, or domain-specific keyword lists
  in candidate code, prompts, comments, class names, or function names.
- Do **not** branch on which dataset is running.
- General mechanisms are allowed only when they are dataset-agnostic.

A candidate that would behave differently if you renamed the datasets is
overfit — rewrite it.

---

## 7. What counts as a strategy-level candidate here

Good (mechanism changes):

- New **selection** algorithm.
- New **prompt architecture**.
- New **learning strategy**.
- New **memory structure**.
- **Crossover** — merge the selection from node A with the memory format from
  node B (a git merge commit is a natural crossover).

Not acceptable (parameter variants): only changing pool size, number of retrieved
examples, similarity threshold, context budget, ranking weights, or prompt
wording, with otherwise-identical `predict()` / `learn_from_batch()` logic.

---

## 8. Reference: `MemorySystem` interface (already in the harness repo)

```python
class MemorySystem(ABC):
    def __init__(self, llm: LLMCallable): ...
    def call_llm(self, prompt: str) -> str: ...          # use this for model calls
    def predict(self, input: str) -> tuple[str, dict[str, Any]]: ...
    def learn_from_batch(self, batch_results: list[dict[str, Any]]) -> None: ...
    def get_state(self) -> str: ...
    def set_state(self, state: str) -> None: ...
    def get_context_length(self) -> int: ...             # = len(get_state())
```

`extract_json_field(text, field, default="")` robustly pulls a field out of a
possibly-messy JSON/model response.
