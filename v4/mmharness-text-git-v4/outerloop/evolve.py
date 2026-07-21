"""Git-native multi-round evolution loop for mmharness-text-git-v2.

Git is the only evolution state. There is no side-file: lineage is the commit
parent pointer, an edge's (diff, delta_r) is derived from git on demand, and the
Pareto frontier is a computation over the `r_vec` in `git notes --ref=results`.
The only extra state git cannot recompute -- each node's evolution summary
`{summary}` -- lives in `git notes --ref=memory`.

The loop has three responsibilities:

1. Evaluate seed/baseline harness refs and write git notes (results + memory).
2. Call the mmharness proposer skill to create new harness candidate branches
   (each a commit whose message carries the hypothesis). No handoff file.
3. Discover the new candidate branches from git (a `candidate/*` branch with no
   `--ref=results` note is pending), evaluate them locally, and write notes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HARNESS_DIR = ROOT / "harness"
BENCHMARK_DIR = ROOT / "benchmark"
SKILLS_DIR = ROOT / ".claude" / "skills"
PROPOSER_SKILL = SKILLS_DIR / "mmharness"
CONTRACT_PATH = BENCHMARK_DIR / "benchmark.md"
DOMAIN_REFERENCE_PATH = BENCHMARK_DIR / "domainspecific.md"
DEFAULT_LOGS_DIR = BENCHMARK_DIR / "logs"
PYTHON = Path("/home/yepeijie/workspace/mmharness/.venv/bin/python")
DEFAULT_TASKS = ["USPTO", "Symptom2Disease", "LawBench"]
PROPOSER_ALLOWED_TOOLS = ["Read", "Glob", "Grep", "Write", "Edit", "Bash"]

from model.client import MODEL_CLIENT_VERSION


def load_model_config() -> dict[str, Any]:
    config_path = ROOT / "model" / "config.toml"
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib
    with open(config_path, "rb") as handle:
        return tomllib.load(handle)


def apply_proposer_env() -> dict[str, str]:
    proposer = load_model_config().get("proposer", {})
    updates: dict[str, str] = {}
    base_url = proposer.get("base_url")
    token = proposer.get("auth_token")
    token_env = proposer.get("auth_token_env")
    if token_env:
        token = os.environ.get(str(token_env))
    if not token:
        token = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get(
            "ANTHROPIC_API_KEY"
        )
    if base_url:
        updates["ANTHROPIC_BASE_URL"] = str(base_url)
    if token:
        updates["ANTHROPIC_AUTH_TOKEN"] = str(token)
        updates["ANTHROPIC_API_KEY"] = str(token)
    return updates


@dataclass
class Candidate:
    name: str
    ref: str


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        timeout=timeout,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def git(args: list[str], check: bool = True) -> str:
    result = run_cmd(["git", "-C", str(HARNESS_DIR), *args], check=check)
    return result.stdout.strip()


def ensure_harness_repo() -> None:
    if not (HARNESS_DIR / ".git").exists():
        raise SystemExit(f"Not a git repo: {HARNESS_DIR}")


def resolve_ref(ref: str) -> str:
    return git(["rev-parse", ref])


def current_ref() -> str:
    ref = git(["rev-parse", "--abbrev-ref", "HEAD"])
    if ref == "HEAD":
        return git(["rev-parse", "HEAD"])
    return ref


def restore_ref(ref: str) -> None:
    git(["checkout", "--quiet", ref], check=False)


def list_baseline_refs() -> list[str]:
    out = git(["for-each-ref", "--format=%(refname:short)", "refs/heads/baseline"])
    return [line.strip() for line in out.splitlines() if line.strip()]


def list_candidate_refs() -> set[str]:
    """All `candidate/*` branch short names currently in the harness repo."""
    out = git(["for-each-ref", "--format=%(refname:short)", "refs/heads/candidate"])
    return {line.strip() for line in out.splitlines() if line.strip()}


def baseline_commits() -> set[str]:
    commits: set[str] = set()
    for ref in list_baseline_refs():
        try:
            commits.add(resolve_ref(ref))
        except subprocess.CalledProcessError:
            pass
    return commits


def get_note(ref: str, commit: str) -> str:
    result = run_cmd(
        ["git", "-C", str(HARNESS_DIR), "notes", f"--ref={ref}", "show", commit],
        check=False,
    )
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def add_note(ref: str, commit: str, text: str) -> None:
    run_cmd(
        ["git", "-C", str(HARNESS_DIR), "notes", f"--ref={ref}", "add", "-f", "-m", text, commit],
        check=True,
    )


def remove_note(ref: str, commit: str) -> None:
    run_cmd(
        ["git", "-C", str(HARNESS_DIR), "notes", f"--ref={ref}", "remove", commit],
        check=False,
    )


def parse_json_note(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def result_note(commit: str) -> dict[str, Any] | None:
    return parse_json_note(get_note("results", commit))


def has_terminal_result(commit: str, mode: str) -> bool:
    note = result_note(commit)
    if not note or note.get("status") not in {"ok", "failed"}:
        return False
    if note.get("mode") != mode:
        return False
    if not note.get("evaluation_id"):
        return False
    if note.get("status") == "failed":
        return True
    r_vec = note.get("r_vec")
    ctx_vec = note.get("ctx_vec")
    return (
        isinstance(r_vec, list)
        and isinstance(ctx_vec, list)
        and len(r_vec) == len(DEFAULT_TASKS)
        and len(ctx_vec) == len(DEFAULT_TASKS)
    )


def safe_ref(ref: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in ref).strip("_") or "ref"


def next_evaluation_id(logs_dir: Path, commit: str, mode: str) -> str:
    base = f"{safe_ref(logs_dir.name)}_{mode}_{commit[:8]}"
    evaluations_dir = logs_dir / "evaluations"
    for index in range(1, 10000):
        evaluation_id = f"{base}_{index:03d}"
        if not (evaluations_dir / evaluation_id).exists():
            return evaluation_id
    raise RuntimeError(f"cannot allocate evaluation id under {evaluations_dir}")


def extract_first_json(stdout: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stdout):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(stdout[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "harness_hash" in obj:
            return obj
    raise ValueError("benchmark stdout did not contain a result JSON object")


def benchmark_harness(
    harness_ref: str,
    evaluation_id: str,
    logs_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, str | None]:
    cmd = [
        str(PYTHON if PYTHON.exists() else sys.executable),
        "benchmark/evaluate.py",
        "--harness-ref",
        harness_ref,
        "--run-dir",
        str(logs_dir),
        "--evaluation-id",
        evaluation_id,
        "--mode",
        args.mode,
        "--max-workers",
        str(args.max_workers),
    ]
    if args.smoke:
        cmd.append("--smoke")
    if args.num_train is not None:
        cmd.extend(["--num-train", str(args.num_train)])
    if args.num_val is not None:
        cmd.extend(["--num-val", str(args.num_val)])

    try:
        result = run_cmd(cmd, cwd=ROOT, timeout=args.eval_timeout)
    except subprocess.TimeoutExpired as exc:
        return None, f"benchmark timed out after {args.eval_timeout}s: {exc}"
    try:
        payload = extract_first_json(result.stdout)
    except ValueError as exc:
        detail = result.stderr or result.stdout or str(exc)
        return None, detail
    return payload, None


def write_process_failure(
    logs_dir: Path,
    evaluation_id: str,
    tasks: list[str],
    args: argparse.Namespace,
    error: str,
) -> None:
    for task in tasks:
        task_dir = logs_dir / "evaluations" / evaluation_id / task
        task_dir.mkdir(parents=True, exist_ok=True)
        process_path = task_dir / "process.log"
        if not process_path.exists():
            process_path.write_text(error.rstrip() + "\n", encoding="utf-8")
        runtime_path = task_dir / "runtime.json"
        if not runtime_path.exists():
            runtime = {
                "model": "unavailable",
                "model_client_version": MODEL_CLIENT_VERSION,
                "seed": 42,
                "run_mode": f"{args.mode}_train_then_val",
                "samples": {"train": 0, "val": 0, "predictions": 0},
                "duration_seconds": 0.0,
                "tokens": {"calls": 0, "input": 0, "output": 0, "total": 0},
                "retries": 0,
                "exit_code": 1,
                "error": {"type": "BenchmarkProcessError", "message": error},
            }
            runtime_path.write_text(
                json.dumps(runtime, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


def evaluate_ref(
    harness_ref: str,
    tasks: list[str],
    logs_dir: Path,
    args: argparse.Namespace,
    write_notes: bool = True,
) -> dict[str, Any]:
    commit = resolve_ref(harness_ref)
    evaluation_id = next_evaluation_id(logs_dir, commit, args.mode)
    payload, error = benchmark_harness(
        harness_ref, evaluation_id, logs_dir, args
    )
    if error:
        write_process_failure(logs_dir, evaluation_id, tasks, args, error)
    r_vec = payload.get("r_vec") if payload else []
    ctx_vec = payload.get("ctx_vec") if payload else []
    status = "ok" if (
        not error
        and payload
        and payload.get("status") == "ok"
        and payload.get("mode") == args.mode
        and payload.get("harness_hash") == commit
        and isinstance(r_vec, list)
        and isinstance(ctx_vec, list)
        and len(r_vec) == len(tasks)
        and len(ctx_vec) == len(tasks)
    ) else "failed"
    note = {
        "status": status,
        "mode": args.mode,
        "r_vec": [float(value) for value in r_vec] if status == "ok" else [],
        "ctx_vec": [int(value) for value in ctx_vec] if status == "ok" else [],
        "evaluation_id": (
            str(payload.get("evaluation_id"))
            if payload and payload.get("evaluation_id")
            else evaluation_id
        ),
    }
    if write_notes and not args.smoke:
        add_note("results", commit, json.dumps(note, ensure_ascii=False, indent=2))
        remove_note("memory", commit)
    return note


def candidate_from_ref(ref: str) -> Candidate:
    """Build a candidate identity from its git branch."""
    name = ref.rsplit("/", 1)[-1] or ref
    return Candidate(name=name, ref=ref)


def evaluated_baseline_refs(args: argparse.Namespace) -> list[str]:
    refs = args.baselines or list_baseline_refs()
    evaluated: list[str] = []
    for ref in refs:
        try:
            note = result_note(resolve_ref(ref))
        except subprocess.CalledProcessError:
            continue
        if note and note.get("status") == "ok" and note.get("mode") == args.mode:
            evaluated.append(ref)
    return evaluated


def render_proposer_prompt(
    iteration: int,
    logs_dir: Path,
    args: argparse.Namespace,
) -> str:
    baselines = json.dumps(evaluated_baseline_refs(args), ensure_ascii=False)
    return f"""Use the mmharness skill for evolution iteration {iteration}.

Current run binding:
- Project root: {ROOT}
- Harness repository: {HARNESS_DIR}
- Benchmark contract: {CONTRACT_PATH}
- Domain reference: {DOMAIN_REFERENCE_PATH}
- Run name: {args.run_name}
- Training protocol: {args.mode}
- Run evidence directory: {logs_dir}
- Evaluated baseline refs: {baselines}
- Previous-iteration candidate pattern: candidate/{args.run_name}_iter{iteration - 1}_*
- New-candidate branch prefix: candidate/{args.run_name}_iter{iteration}_
- Candidates to create: {args.candidates_per_round}

Read the benchmark contract and domain reference, then follow the mmharness
skill. Stop after committing the requested candidate branches and report their
names and hypotheses.
"""


def import_claude_wrapper():
    candidate_dirs = [parent / "text_classification" for parent in (ROOT, *ROOT.parents)]
    errors: list[str] = []
    for wrapper_dir in candidate_dirs:
        if not wrapper_dir.exists():
            continue
        sys.path.insert(0, str(wrapper_dir))
        try:
            import claude_wrapper  # type: ignore
            return claude_wrapper
        except ImportError as exc:
            errors.append(f"{wrapper_dir}: {exc}")
        finally:
            try:
                sys.path.remove(str(wrapper_dir))
            except ValueError:
                pass
    raise SystemExit(
        "Cannot import claude_wrapper. Tried: "
        + ", ".join(str(path) for path in candidate_dirs)
        + (f". Errors: {'; '.join(errors)}" if errors else "")
    )


def run_proposer(
    iteration: int,
    logs_dir: Path,
    args: argparse.Namespace,
) -> bool:
    if args.no_propose:
        print("  proposer skipped (--no-propose)")
        return False

    claude_wrapper = import_claude_wrapper()
    prompt = render_proposer_prompt(iteration, logs_dir, args)
    old_env = os.environ.copy()
    os.environ.update(apply_proposer_env())
    try:
        result = claude_wrapper.run(
            prompt=prompt,
            model=args.proposer_model,
            allowed_tools=PROPOSER_ALLOWED_TOOLS,
            skills=[str(PROPOSER_SKILL)],
            cwd=str(ROOT),
            log_dir=str(logs_dir / "claude_sessions"),
            name=f"iter{iteration}",
            timeout_seconds=args.propose_timeout,
            effort=args.proposer_effort,
        )
    finally:
        os.environ.clear()
        os.environ.update(old_env)
    result.show()
    return result.exit_code == 0


def check_or_repair_results(
    candidates: list[Candidate],
    tasks: list[str],
    logs_dir: Path,
    args: argparse.Namespace,
    write_notes: bool = True,
) -> tuple[list[str], list[str]]:
    evaluated: list[str] = []
    failed: list[str] = []
    baseline_hashes = baseline_commits()
    for candidate in candidates:
        try:
            commit = resolve_ref(candidate.ref)
        except subprocess.CalledProcessError as exc:
            print(f"  missing ref {candidate.ref}: {exc.stderr.strip()}")
            failed.append(candidate.name)
            continue
        if candidate.ref.startswith("candidate/") and commit in baseline_hashes:
            print(f"  invalid candidate ref points to baseline commit: {candidate.name} {candidate.ref} {commit[:8]}")
            failed.append(candidate.name)
            continue
        has_terminal = not args.smoke and has_terminal_result(commit, args.mode)
        if has_terminal and not args.force_eval:
            print(f"  results note exists: {candidate.name} {commit[:8]}")
            note = result_note(commit) or {}
            if note.get("status") == "ok":
                evaluated.append(candidate.name)
            else:
                failed.append(candidate.name)
            continue
        if args.repair_missing_results:
            print(f"  repairing missing result note: {candidate.name} ({candidate.ref})")
            note = evaluate_ref(candidate.ref, tasks, logs_dir, args, write_notes=write_notes)
            if note.get("status") == "ok":
                evaluated.append(candidate.name)
            else:
                failed.append(candidate.name)
        else:
            print(f"  missing result note: {candidate.name} {commit[:8]}")
            failed.append(candidate.name)
    return evaluated, failed


def evaluate_baselines(tasks: list[str], logs_dir: Path, args: argparse.Namespace) -> None:
    refs = args.baselines or list_baseline_refs()
    if not refs:
        print("  no baseline refs found")
        return
    print(f"Phase 0: baselines ({len(refs)})")

    candidates = [Candidate(name=ref, ref=ref) for ref in refs]
    evaluated, failed = check_or_repair_results(
        candidates,
        tasks,
        logs_dir,
        args,
    )
    if evaluated:
        print(f"  baseline evaluated: {', '.join(evaluated)}")
    if failed:
        print(f"  baseline failed: {', '.join(failed)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--start-iteration", type=int, default=1)
    parser.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--baselines", nargs="*", help="Baseline refs. Defaults to baseline/* branches.")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use benchmark smoke mode.")
    parser.add_argument(
        "--mode",
        choices=["online", "offline"],
        default="offline",
        help="Training protocol used for every benchmark in this run.",
    )
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument("--no-propose", action="store_true", help="Only evaluate any not-yet-scored candidate/* branches already in the repo; do not call the proposer.")
    parser.set_defaults(repair_missing_results=True)
    parser.add_argument("--repair-missing-results", dest="repair_missing_results", action="store_true", help="Run local benchmark runner when result notes are missing. Enabled by default.")
    parser.add_argument("--no-repair-missing-results", dest="repair_missing_results", action="store_false", help="Only check git notes and do not run local benchmark runner.")
    parser.add_argument("--candidates-per-round", type=int, default=2)
    proposer_cfg = load_model_config().get("proposer", {})
    parser.add_argument("--proposer-model", default=os.environ.get("PROPOSER_MODEL", str(proposer_cfg.get("model", "claude-opus-4-6"))))
    parser.add_argument("--proposer-effort", default="max")
    parser.add_argument("--propose-timeout", type=int, default=2400)
    parser.add_argument("--eval-timeout", type=int, default=7200)
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--num-train", type=int)
    parser.add_argument("--num-val", type=int)
    return parser.parse_args()


def discover_new_candidates(
    before: set[str],
    args: argparse.Namespace,
) -> list[Candidate]:
    """New pending candidates = candidate/* branches that appeared since `before`,
    or existing candidate/* branches that still have no --ref=results note.

    Pending status is expressed entirely in git: a candidate branch is pending
    iff it lacks a complete results note (and does not still point at a baseline
    commit). No handoff file is consulted.
    """
    baseline_hashes = baseline_commits()
    after = list_candidate_refs()
    fresh = after - before
    candidates: list[Candidate] = []
    for ref in sorted(after):
        try:
            commit = resolve_ref(ref)
        except subprocess.CalledProcessError:
            continue
        if commit in baseline_hashes:
            continue
        is_new = ref in fresh
        needs_eval = args.smoke or not has_terminal_result(commit, args.mode)
        if is_new or needs_eval:
            candidates.append(candidate_from_ref(ref))
    return candidates


def main() -> int:
    args = parse_args()
    ensure_harness_repo()
    original_ref = current_ref()
    tasks = DEFAULT_TASKS
    logs_dir = DEFAULT_LOGS_DIR / args.run_name
    logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"run={args.run_name}")
    print(f"tasks={tasks}")
    print(f"mode={args.mode}")
    print(f"logs={logs_dir}")

    try:
        if not args.skip_baselines:
            evaluate_baselines(tasks, logs_dir, args)

        for iteration in range(args.start_iteration, args.iterations + 1):
            print(f"\nIteration {iteration}/{args.iterations}")

            before = list_candidate_refs()
            proposed = run_proposer(iteration, logs_dir, args)
            if not proposed and not args.no_propose:
                print("  proposer did not complete successfully")
                # Still fall through: it may have committed some branches.

            candidates = discover_new_candidates(before, args)
            if not candidates:
                print("  no new candidate branches to evaluate")
                if not args.no_propose:
                    print("  stopping without advancing past the failed iteration")
                    return 2
                continue

            evaluated, failed = check_or_repair_results(candidates, tasks, logs_dir, args)

            print(f"CANDIDATES: {', '.join(c.name for c in candidates)}")
            print(f"EVALUATED: {', '.join(evaluated)}")
            if failed:
                print(f"FAILED: {', '.join(failed)}")
            if not proposed or len(candidates) != args.candidates_per_round:
                print("  incomplete proposer round; stopping before the next iteration")
                return 2
    finally:
        restore_ref(original_ref)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
