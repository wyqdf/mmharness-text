注：某种意外导致的历史残留，与domainspecific高度重复，但本身对proposer并没有正影响或负影响。



# Benchmark Contract

This file defines the authoritative Git state and the non-authoritative runtime
evidence for the text-classification evolution loop.

## 1. Fixed dimensions

Both vectors use this fixed order:

```text
[USPTO, Symptom2Disease, LawBench]
```

- `r_vec`: validation accuracy for each task.
- `ctx_vec`: mean injected-context characters for each task, computed as
  `max(0, len(prompt_text) - len(input))` over every validation prediction.

## 2. Run the benchmark

```bash
cd /home/yepeijie/workspace/mmharness/mmharness-text-git-v2
/home/yepeijie/workspace/mmharness/.venv/bin/python benchmark/evaluate.py \
  --harness-ref <ref> \
  --mode online \
  --run-dir benchmark/logs/<run-name>
```

The runner evaluates all three tasks in one foreground process. It checks out
the requested harness ref and restores the previous harness branch afterward.
Its stdout JSON is an internal handoff to `outerloop/evolve.py`; it is not a
persisted result artifact.

`--mode online` predicts each training sample before revealing feedback and then
updates memory. `--mode offline` trains directly from labeled examples. Offline
is the CLI default; an outerloop run fixes one mode for all comparable nodes.

Smoke checks must also provide a run directory:

```bash
/home/yepeijie/workspace/mmharness/.venv/bin/python benchmark/evaluate.py \
  --harness-ref <ref> \
  --mode online \
  --run-dir benchmark/logs/<run-name> \
  --smoke
```

Smoke scores are never written to Git notes.

## 3. Git state

### Results note

The authoritative evaluation state is `git notes --ref=results`:

```json
{
  "status": "ok",
  "mode": "online",
  "r_vec": [0.0, 0.0, 0.0],
  "ctx_vec": [0, 0, 0],
  "evaluation_id": "example_run_online_example_commit_001"
}
```

A failed evaluation uses the same shape with empty vectors:

```json
{
  "status": "failed",
  "mode": "online",
  "r_vec": [],
  "ctx_vec": [],
  "evaluation_id": "example_run_online_example_commit_001"
}
```

`mode` is required because reward vectors from different learning protocols are
not comparable. The note does not repeat ref, commit, parent, hypothesis, task
names, per-task metrics, model settings, errors, timestamps, or artifact paths. Those values
are either derivable from Git/the fixed contract or belong to runtime evidence.

### Derived state

- Pending candidate: a `candidate/*` commit without a terminal note for the run mode

## 4. Runtime evidence

Every actual evaluation gets a unique immutable directory:

```text
benchmark/logs/<run>/evaluations/<evaluation_id>/<task>/
├── trace.jsonl
├── memory.json
├── runtime.json
└── process.log       # created only when the task/process fails
```

### trace.jsonl

One line is written for every prediction actually executed by the benchmark:

```json
{
  "phase": "train",
  "input": "...",
  "prompt_text": "...",
  "prediction": "...",
  "target": "...",
  "was_correct": true,
  "metrics": {},
  "metadata": {}
}
```

`phase` is `train` for online training predictions and `val`/`test` for formal
evaluation predictions. Offline training does not predict, so its trace starts
at validation/test. `metadata` is the complete free-form object returned by the
harness's `predict()`. Trace persistence has no row limit, no first-N filter,
and no preview/string truncation. Repeated `eval_samples` are complete rows.
Each `(example, sample_idx)` is scheduled as an independent future, while rows
are persisted in deterministic example order and then sample order.

The trace does not store step numbers, epochs, batch heartbeats, lengths,
durations, commit identity, or aggregate scores. Lengths are derivable from the
complete strings; candidate identity is resolved through `evaluation_id` in the
results note.

### memory.json

The complete post-training value returned by `harness.get_state()`, parsed as
JSON when possible. It is benchmark evidence, not the Git evolution-memory
note.

### runtime.json

```json
{
  "model": "<solver-model-id>",
  "model_client_version": "<model-client-version>",
  "seed": 0,
  "run_mode": "<mode>_train_then_val",
  "samples": {"train": 0, "val": 0, "predictions": 0},
  "duration_seconds": 0.0,
  "tokens": {"calls": 0, "input": 0, "output": 0, "total": 0},
  "retries": 0,
  "exit_code": 0,
  "error": null
}
```

It contains execution metadata only, never scores or hypotheses.

### process.log

Created only for failure diagnosis. It may contain retry messages, captured
stdout/stderr, and the exception traceback. It is not proposer evidence and is
never an evolution-state source.

## 5. Files that do not exist

The Git state and runtime evidence defined above are complete. Do not create
any additional summary, result, frontier, handoff, or secondary-prediction
files in the repository or run directory.

`claude_sessions/` remains a separate proposer audit trail. It is retained but
is neither Git state nor benchmark trace.
