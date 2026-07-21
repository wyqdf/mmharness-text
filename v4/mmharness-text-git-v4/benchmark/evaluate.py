"""Evaluate harness git refs and persist complete benchmark evidence.

Each evaluation is immutable and stored under::

    benchmark/logs/<run>/evaluations/<evaluation_id>/<task>/
        trace.jsonl
        memory.json
        runtime.json
        process.log  # failures only

Scores are returned on stdout for the outer loop to write into git notes. They
are deliberately not duplicated in filesystem summary files.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

try:
    from .data.api import load_dataset_splits_3way
    from .inner_loop import evaluate_memory, make_result, run_inner_loop
except ImportError:
    from data.api import load_dataset_splits_3way
    from inner_loop import evaluate_memory, make_result, run_inner_loop


ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = ROOT / "harness"
sys.path.insert(0, str(ROOT))

from model import build_llm as build_model_llm
from model.client import MODEL_CLIENT_VERSION


OFFICIAL_SPLIT_SIZES = {
    "USPTO": {"num_train": 50, "num_val": 30, "num_test": 100},
    "Symptom2Disease": {"num_train": 200, "num_val": 50, "num_test": 212},
    "LawBench": {"num_train": 200, "num_val": 50, "num_test": 100},
}
DEFAULT_TASKS = ["USPTO", "Symptom2Disease", "LawBench"]


def run_git(args: list[str], check: bool = True) -> str:
    result = subprocess.run(
        ["git", "-C", str(HARNESS_DIR), *args],
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


class HarnessCheckout:
    """Temporarily check out a harness ref and restore the previous ref."""

    def __init__(self, ref: str):
        self.ref = ref
        self.previous = ""

    def __enter__(self) -> str:
        self.previous = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
        if self.previous == "HEAD":
            self.previous = run_git(["rev-parse", "HEAD"])
        run_git(["checkout", "--quiet", self.ref])
        return run_git(["rev-parse", "HEAD"])

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.previous:
            run_git(["checkout", "--quiet", self.previous], check=False)


class ProcessCapture:
    """Collect retry diagnostics without creating a success-path process log."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lines: list[str] = []

    def log(self, message: str) -> None:
        with self._lock:
            self._lines.append(message.rstrip())

    def render(self, stdout: str, stderr: str, error_traceback: str) -> str:
        sections: list[str] = []
        if self._lines:
            sections.append("[retries]\n" + "\n".join(self._lines))
        if stdout.strip():
            sections.append("[stdout]\n" + stdout.rstrip())
        if stderr.strip():
            sections.append("[stderr]\n" + stderr.rstrip())
        sections.append("[exception]\n" + error_traceback.rstrip())
        return "\n\n".join(sections) + "\n"


def load_candidate_module():
    candidate_path = HARNESS_DIR / "candidate.py"
    if not candidate_path.exists():
        raise FileNotFoundError(
            f"{candidate_path} not found. The selected harness ref must contain candidate.py"
        )

    for name in ["candidate", "memory_system", "llm"]:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(HARNESS_DIR))
    try:
        spec = importlib.util.spec_from_file_location("candidate", candidate_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {candidate_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["candidate"] = module
        spec.loader.exec_module(module)
        return module
    finally:
        try:
            sys.path.remove(str(HARNESS_DIR))
        except ValueError:
            pass


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_trace(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_memory(path: Path, state: str) -> None:
    try:
        value: Any = json.loads(state)
    except (json.JSONDecodeError, TypeError):
        value = state
    write_json(path, value)


def safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "evaluation"


def reserve_evaluation_id(
    run_dir: Path,
    resolved_hash: str,
    mode: str,
    requested: str | None = None,
) -> str:
    evaluations_dir = run_dir / "evaluations"
    evaluations_dir.mkdir(parents=True, exist_ok=True)
    if requested:
        evaluation_id = safe_component(requested)
        if evaluation_id != requested:
            raise ValueError(f"invalid evaluation id: {requested!r}")
        path = evaluations_dir / evaluation_id
        if path.exists():
            raise FileExistsError(f"evaluation already exists: {path}")
        path.mkdir()
        return evaluation_id

    base = f"{safe_component(run_dir.name)}_{mode}_{resolved_hash[:8]}"
    for index in range(1, 10000):
        evaluation_id = f"{base}_{index:03d}"
        path = evaluations_dir / evaluation_id
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return evaluation_id
    raise RuntimeError(f"cannot allocate evaluation id under {evaluations_dir}")


def parse_args() -> argparse.Namespace:
    default_config = ROOT / "model" / "config.toml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--harness-ref",
        nargs="+",
        default=["baseline/no_memory"],
        metavar="REF",
        help="One or more harness git branches, tags, or commit hashes.",
    )
    parser.add_argument(
        "--task",
        action="append",
        help="Task name. May be repeated. Defaults to all official tasks.",
    )
    parser.add_argument("--num-train", type=int)
    parser.add_argument("--num-val", type=int)
    parser.add_argument("--num-test", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=3)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=["online", "offline"],
        default="offline",
        help="Training protocol. Online predicts before feedback; offline trains with labels.",
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory containing the immutable evaluations/ tree.",
    )
    parser.add_argument(
        "--evaluation-id",
        help="Explicit id for a single ref. It must not already exist.",
    )
    parser.add_argument(
        "--mock-answer",
        default="diabetes",
        help="Mock LLM answer used only with --smoke.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use 2 train / 2 validation examples with a deterministic mock LLM.",
    )
    parser.add_argument("--model-config", type=Path, default=default_config)
    args = parser.parse_args()
    if args.evaluation_id and len(args.harness_ref) != 1:
        parser.error("--evaluation-id requires exactly one --harness-ref")
    return args


def resolve_split_sizes(args: argparse.Namespace, task: str) -> tuple[int, int, int]:
    if args.smoke:
        return (
            args.num_train if args.num_train is not None else 2,
            args.num_val if args.num_val is not None else 2,
            args.num_test if args.num_test is not None else 2,
        )

    defaults = OFFICIAL_SPLIT_SIZES.get(
        task,
        {"num_train": 200, "num_val": 50, "num_test": 100},
    )
    return (
        args.num_train if args.num_train is not None else defaults["num_train"],
        args.num_val if args.num_val is not None else defaults["num_val"],
        args.num_test if args.num_test is not None else defaults["num_test"],
    )


def llm_usage(llm: Any) -> dict[str, int]:
    getter = getattr(llm, "get_usage", None)
    if not callable(getter):
        return {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "retries": 0,
        }
    usage = getter()
    return {
        "calls": int(usage.get("calls", 0) or 0),
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "retries": int(usage.get("retries", 0) or 0),
    }


def model_name(llm: Any, smoke: bool) -> str:
    if smoke:
        return "mock"
    if llm is None:
        return "unavailable"
    return str(getattr(llm, "default_model", type(llm).__name__))


def runtime_record(
    args: argparse.Namespace,
    llm: Any,
    sample_counts: dict[str, int],
    duration_seconds: float,
    error: BaseException | None,
) -> dict[str, Any]:
    usage = llm_usage(llm)
    return {
        "model": model_name(llm, args.smoke),
        "model_client_version": MODEL_CLIENT_VERSION,
        "seed": args.seed,
        "run_mode": f"{args.mode}_train_then_{args.split}",
        "samples": sample_counts,
        "duration_seconds": round(duration_seconds, 2),
        "tokens": {
            "calls": usage["calls"],
            "input": usage["input_tokens"],
            "output": usage["output_tokens"],
            "total": usage["total_tokens"],
        },
        "retries": usage["retries"],
        "exit_code": 1 if error else 0,
        "error": (
            {"type": type(error).__name__, "message": str(error)} if error else None
        ),
    }


def evaluate_task(
    args: argparse.Namespace,
    evaluation_id: str,
    task: str,
) -> dict[str, Any]:
    task_start = time.time()
    task_dir = args.run_dir / "evaluations" / evaluation_id / task
    task_dir.mkdir(parents=True, exist_ok=True)
    capture = ProcessCapture()
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    llm: Any = None
    counts = {"train": 0, args.split: 0, "predictions": 0}

    try:
        with contextlib.redirect_stdout(stdout_buffer), contextlib.redirect_stderr(
            stderr_buffer
        ):
            candidate = load_candidate_module()
            if not hasattr(candidate, "build_harness"):
                raise AttributeError("candidate.py must define build_harness(llm)")

            llm = build_model_llm(
                smoke=args.smoke,
                mock_answer=args.mock_answer,
                config_path=args.model_config,
                event_logger=capture.log,
            )
            harness = candidate.build_harness(llm)
            num_train, num_val, num_test = resolve_split_sizes(args, task)
            train, val, test, evaluator = load_dataset_splits_3way(
                task,
                num_train=num_train,
                num_val=num_val,
                num_test=max(num_test, 1),
                shuffle_seed=args.seed,
            )
            examples = val if args.split == "val" else test
            counts["train"] = len(train)
            counts[args.split] = len(examples)

            train_result = run_inner_loop(
                harness,
                train,
                evaluator,
                batch_size=args.batch_size,
                max_workers=args.max_workers,
                logger=None,
                mode=args.mode,
                num_epochs=args.num_epochs,
                collect_trajectory=args.mode == "online",
                skip_train_eval=args.mode == "offline",
            )
            write_memory(task_dir / "memory.json", harness.get_state())

            evaluation = evaluate_memory(
                harness,
                examples,
                evaluator,
                max_workers=args.max_workers,
                eval_samples=args.eval_samples,
                phase=args.split,
            )
            predictions = evaluation["predictions"]
            training_predictions = train_result.get("trajectory") or []
            trace_records = [*training_predictions, *predictions]
            counts["predictions"] = len(trace_records)
            write_trace(task_dir / "trace.jsonl", trace_records)

        metrics = make_result(predictions)
        write_json(
            task_dir / "runtime.json",
            runtime_record(
                args,
                llm,
                counts,
                time.time() - task_start,
                error=None,
            ),
        )
        return {
            "task": task,
            "status": "ok",
            "accuracy": metrics["accuracy"],
            "correct": metrics["correct"],
            "total": metrics["total"],
            "avg_context_len": evaluation["avg_context_len"],
        }
    except Exception as exc:
        error_traceback = traceback.format_exc()
        (task_dir / "process.log").write_text(
            capture.render(
                stdout_buffer.getvalue(),
                stderr_buffer.getvalue(),
                error_traceback,
            ),
            encoding="utf-8",
        )
        write_json(
            task_dir / "runtime.json",
            runtime_record(
                args,
                llm,
                counts,
                time.time() - task_start,
                error=exc,
            ),
        )
        return {
            "task": task,
            "status": "failed",
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }


def evaluate_ref(
    args: argparse.Namespace,
    harness_ref: str,
    tasks: list[str],
) -> dict[str, Any]:
    resolved_hash = run_git(["rev-parse", harness_ref])
    evaluation_id = reserve_evaluation_id(
        args.run_dir,
        resolved_hash,
        args.mode,
        requested=args.evaluation_id,
    )

    with HarnessCheckout(harness_ref):
        results = [evaluate_task(args, evaluation_id, task) for task in tasks]

    complete = all(result.get("status") == "ok" for result in results)
    by_task = {str(result.get("task")): result for result in results}
    r_vec = (
        [float(by_task[task]["accuracy"]) for task in tasks] if complete else []
    )
    ctx_vec = (
        [int(by_task[task]["avg_context_len"]) for task in tasks] if complete else []
    )
    return {
        "status": "ok" if complete else "failed",
        "mode": args.mode,
        "evaluation_id": evaluation_id,
        "harness_hash": resolved_hash,
        "r_vec": r_vec,
        "ctx_vec": ctx_vec,
        "results": results,
    }


def write_setup_failure(
    args: argparse.Namespace,
    tasks: list[str],
    error: BaseException,
    error_traceback: str,
) -> None:
    if not args.evaluation_id:
        return
    counts = {"train": 0, args.split: 0, "predictions": 0}
    for task in tasks:
        task_dir = args.run_dir / "evaluations" / args.evaluation_id / task
        task_dir.mkdir(parents=True, exist_ok=True)
        process_log = task_dir / "process.log"
        if not process_log.exists():
            process_log.write_text(
                "[exception]\n" + error_traceback.rstrip() + "\n",
                encoding="utf-8",
            )
        runtime_path = task_dir / "runtime.json"
        if not runtime_path.exists():
            write_json(
                runtime_path,
                runtime_record(args, None, counts, 0.0, error=error),
            )


def main() -> int:
    args = parse_args()
    tasks = args.task or DEFAULT_TASKS
    evaluations: list[dict[str, Any]] = []
    for harness_ref in args.harness_ref:
        try:
            evaluations.append(evaluate_ref(args, harness_ref, tasks))
        except Exception as exc:
            write_setup_failure(args, tasks, exc, traceback.format_exc())
            evaluations.append(
                {
                    "status": "failed",
                    "mode": args.mode,
                    "evaluation_id": args.evaluation_id,
                    "harness_hash": None,
                    "r_vec": [],
                    "ctx_vec": [],
                    "results": [],
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                }
            )

    payload: dict[str, Any]
    if len(evaluations) == 1:
        payload = evaluations[0]
    else:
        payload = {"evaluations": evaluations}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if all(item.get("status") == "ok" for item in evaluations) else 1


if __name__ == "__main__":
    raise SystemExit(main())
