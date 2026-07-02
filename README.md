# Text Harness Git Store

This directory is managed as an independent git repository.

- `main` contains the stable public interface shared by all candidates.
- Each `baseline/*` branch contains exactly one baseline implementation in `candidate.py`.
- Runners should checkout a branch and load `candidate.build_harness(llm)`.

Baseline branches:

- `baseline/no_memory`
- `baseline/fewshot_memory`
- `baseline/fewshot_all`
