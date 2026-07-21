# Text Classification Benchmark

Evaluate a harness ref with the fixed three-task validation benchmark:

```bash
cd /home/yepeijie/workspace/mmharness/mmharness-text-git-v2
/home/yepeijie/workspace/mmharness/.venv/bin/python benchmark/evaluate.py \
  --harness-ref baseline/no_memory \
  --mode online \
  --run-dir benchmark/logs/manual_run
```

Use `--mode online` for predict → feedback → update training, or
`--mode offline` for direct labeled training. Offline is the default. For a
no-network check, add `--smoke`.

The selected commit must contain `candidate.py` with:

```python
def build_harness(llm): ...
```

The runner restores the previous `harness/` branch and prints the transient
score payload to stdout. Persistent benchmark evidence is stored only under:

```text
benchmark/logs/<run>/evaluations/<evaluation_id>/<task>/
```

Each successful task has a complete `trace.jsonl`, post-training `memory.json`,
and score-free `runtime.json`. `process.log` exists only on failure. See
[`benchmark.md`](./benchmark.md) for the exact Git-note and log schemas.
