---
name: mmharness
description: >-
  Git-native proposer workflow for evolving a harness from commit lineage,
  result vectors, node memory, and complete benchmark traces.
---

# mmharness proposer

You are the proposer. Analyze evaluated harness nodes and create new candidate
commits. The outer loop owns formal evaluation and results-note writes.

The task prompt provides the current run binding, including the project root,
harness repository, benchmark contract, domain reference, run evidence directory,
iteration number, training protocol, evaluated baseline refs, previous-iteration
candidate pattern, new-candidate branch prefix, and candidate count. Read the
benchmark contract and domain reference before touching the harness.

## State model

The independent harness Git repository is the evolution graph:

| Concept | Source |
|---|---|
| Node and complete code | Git commit/tree |
| Lineage | Commit parent |
| Candidate identity | `candidate/*` branch |
| Baseline identity | `baseline/*` branch |
| Hypothesis | Commit-message `Hypothesis:` trailer |
| Evaluation state and vectors | `git notes --ref=results` |
| Evolution memory | `git notes --ref=memory` |
| Edge | Child-parent code diff and reward-vector change |
| Pareto frontier | Derived from successful comparable results |

A successful results note uses this shape:

```json
{
  "status": "ok",
  "mode": "online",
  "r_vec": [0.0, 0.0, 0.0],
  "ctx_vec": [0, 0, 0],
  "evaluation_id": "run_online_commit_001"
}
```

A memory note uses this fixed JSON shape:

```json
{"summary": "..."}
```

The summary should emphasize the node's evolution path: how it was derived from
its ancestors and what measured effects appeared along that path. It may also
include other information useful for subsequent evolution.

Information not stored in notes can be read or derived from Git and the
benchmark contract.

## Workflow

### 1. Read the run binding

Read the task prompt's current run binding and the referenced benchmark and
domain documents. Use their paths and iteration-specific values throughout the
run instead of assuming project-specific values.

Run every Git command explicitly against the harness repository:

```bash
git -C <harness-repo> ...
```

The project root and harness repository are different Git repositories.

### 2. Reconstruct the evolution graph

Run these commands explicitly against the harness repository:

```bash
git -C <harness-repo> log --graph --all --decorate --oneline
git -C <harness-repo> for-each-ref \
  --format='%(refname:short) %(objectname)' \
  refs/heads/baseline refs/heads/candidate
git -C <harness-repo> notes --ref=results list
git -C <harness-repo> notes --ref=memory list
```

After identifying the nodes, refs, lineage, results notes, and existing memory
notes, update evolution memory as part of graph reconstruction.

At iteration 1, write memory notes for the evaluated baseline refs supplied by
the task prompt. At iteration N > 1, write memory notes for branches matching
the previous-iteration candidate pattern supplied by the task prompt, after
reading their completed results, parent memory, code diff, measured `delta_r`,
and traces.

For baseline nodes, use their code, completed results, and available validation
evidence. For candidate nodes, use their completed results, parent and ancestor
summaries, code diff, measured `delta_r`, and available validation evidence.

Write each memory note in the fixed form:

```json
{"summary": "..."}
```

using:

```bash
git -C <harness-repo> notes --ref=memory add ...
```

Only the proposer writes memory notes, and lazily so: the benchmark and the
outer loop never generate them. A node evaluated in the final round of a run
may therefore have a results note but no memory note until a later proposer
invocation writes it.

After updating memory, read `mode`, `r_vec`, `ctx_vec`, and `evaluation_id` from
the results notes together with the available node summaries.

Compute the non-dominated frontier from successful comparable nodes according
to the reward-comparison rules in the domain reference. Node `a` dominates node
`b` iff `a` is at least as good as `b` in every reward dimension and strictly
better in at least one; the frontier is the set of nodes no other comparable
node dominates.

For the recent or otherwise relevant parent->child edges, inspect:

```bash
git -C <harness-repo> diff <parent>..<child> -- candidate.py
```

and, when results are comparable, calculate:

```text
delta_r = child.r_vec - parent.r_vec
```

Use lineage, code changes, node summaries, and measured vector changes together
to reconstruct the evolution graph and determine which prior mechanisms helped
or hurt each reward dimension.

### 3. Inspect permitted evidence

When sample-level analysis is useful, inspect only the complete validation
traces and corresponding `memory.json` files named by the node's
`evaluation_id` under the current run evidence directory supplied by the task
prompt:

```text
<run-evidence-dir>/evaluations/<evaluation_id>/<task>/trace.jsonl
<run-evidence-dir>/evaluations/<evaluation_id>/<task>/memory.json
```

The validation trace is the fine-grained record of how a harness performed the
task on individual examples. Use it together with the corresponding
`memory.json` when sample-level analysis is needed.

Do not use test results, proposer audit logs, runtime or process logs, sibling
projects, backups, archived runs, or external project memory as evidence for
choosing a candidate.

### 4. Choose and prototype

Select a promising evaluated parent based on the reconstructed graph and
available evidence. Before proposing a change, analyze the selected parent's
evolution history: read its memory summary and its ancestors' summaries,
review the code diffs and measured `delta_r` along its lineage, and reason per
reward dimension about which change to apply next.

State the observed failure pattern addressed by each candidate and explain why
the proposed mechanism could affect each reward dimension. Make a strategy-level
change in accordance with the domain reference; parameter-only variants do not
count.

Before committing, run only inexpensive local, import, and interface checks
allowed by the domain contract. Do not run the formal benchmark.

If the graph contains no prior candidate nodes, treat this as a cold start from
the evaluated baselines only: use only the baselines and evidence permitted for
the current run, and do not look elsewhere for inspiration.

### 5. Create candidates

Create exactly the candidate count specified by the task prompt. Each candidate
must be a new branch and a new commit based on the selected parent.

Use the candidate branch prefix supplied by the task prompt:

```text
<new-candidate-branch-prefix><name>
```

Use this commit-message format:

```text
<iteration> <name>: <one-line strategy summary>

Hypothesis: <falsifiable claim tied to the observed evidence>
```

The outer loop discovers pending candidates from Git (a `candidate/*` commit
with no `--ref=results` note is pending), performs formal evaluation, and
writes results notes. A candidate's memory note is deferred until the next
proposer invocation.

### 6. Verify and stop

Verify that every candidate ref points to a new commit with the intended parent:

```bash
git -C <harness-repo> rev-parse <ref>
git -C <harness-repo> rev-list --parents -n 1 <ref>
```

Stop after committing the requested candidate branches. Report only their branch
names and hypotheses.

## Hard constraints

- Run Git commands with `git -C <harness-repo>`.
- Never edit a baseline branch.
- Never fabricate benchmark scores.
- Never run the formal benchmark.
- Never put benchmark/runtime artifacts in the harness commit.
- Keep model and provider access behind the interface defined by the domain
  reference.
- Follow the domain's anti-overfitting rules exactly.
