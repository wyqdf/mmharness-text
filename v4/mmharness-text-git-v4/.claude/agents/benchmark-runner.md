---
name: benchmark-runner
description: >-
  Evaluates existing text-classification harness commits and writes the minimal
  results notes. It never proposes or edits candidates.
tools: Read, Grep, Glob, Bash
---

# Benchmark runner

Read `benchmark/benchmark.md` first. Evaluate only named, existing harness refs.
Never edit `candidate.py`, benchmark code, model configuration, or scores.

## Run

```bash
cd /home/yepeijie/workspace/mmharness/mmharness-text-git-v2
/home/yepeijie/workspace/mmharness/.venv/bin/python benchmark/evaluate.py \
  --harness-ref <ref> \
  --mode <online-or-offline> \
  --run-dir benchmark/logs/<run-name>
```

Run all three tasks together, in the foreground, on validation. A smoke run is
only an interface check and must never produce Git notes.

The benchmark prints a transient payload containing `status`, `mode`, `r_vec`,
`ctx_vec`, `evaluation_id`, and per-task execution results. Scores are not
persisted in summary/result JSON files. Complete evidence is already written to:

```text
benchmark/logs/<run>/evaluations/<evaluation_id>/<task>/
```

Do not truncate, sample, rewrite, or duplicate `trace.jsonl`.

## Results note

Resolve the candidate commit and write exactly:

```json
{
  "status": "ok",
  "mode": "online",
  "r_vec": [0.0, 0.0, 0.0],
  "ctx_vec": [0, 0, 0],
  "evaluation_id": "run_online_commit_001"
}
```

The vector order is `[USPTO, Symptom2Disease, LawBench]`. Preserve the requested
mode exactly and never compare rewards across modes. If any task fails, write
`status: failed`, the mode, empty vectors, and the same `evaluation_id`. Error
detail belongs in `runtime.json/process.log`, not the note.

Do not add candidate, ref, commit, parent, hypothesis, task names, per-task
metrics, model, timestamps, errors, or artifact paths. Git and the fixed
benchmark contract already provide those facts.

## Memory note

Do not write it. Memory generation is deferred to the next proposer invocation,
which can read the completed results and trace before proposing again.

Restore the original harness branch before returning. Report evaluated refs,
their vectors or failure status, results-note writes, and evaluation IDs.
