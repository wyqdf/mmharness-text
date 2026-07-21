"""Inner Loop: Online and offline training with memory systems."""

import json
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from .memory_system import MemorySystem


class JSONLLogger:
    """Append-only JSONL logger. Thread-safe."""

    def __init__(
        self, path: str | None = None, checkpoint_steps: set[int] | None = None
    ):
        self.path = Path(path) if path else None
        self.start_time = time.time()
        self.checkpoint_steps = checkpoint_steps or set()
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, type: str, **data):
        """Write a log entry. All logging goes through this method."""
        if not self.path:
            return
        entry = {"type": type, "t": round(time.time() - self.start_time, 2), **data}
        with self._lock:
            with open(self.path, "a") as f:
                f.write(json.dumps(entry) + "\n")

    def checkpoint(self, step: int, memory_state: str):
        if step in self.checkpoint_steps:
            self.log("checkpoint", step=step, memory_state=memory_state)


def trace_path_for_result(result_path: str | Path) -> Path:
    """Return the default JSONL trace path beside a result JSON file."""
    path = Path(result_path)
    return path.with_name(f"{path.stem}_trace.jsonl")


def write_prediction_trace(path: str | Path, predictions: list[dict]) -> None:
    """Atomically write one complete prediction trace per JSONL line."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(f"{output.suffix}.tmp")
    with open(tmp, "w") as f:
        for prediction in predictions:
            f.write(
                json.dumps(prediction, ensure_ascii=False, default=str) + "\n"
            )
    tmp.replace(output)


def _get_eval_kwargs(ex: dict[str, Any]) -> dict[str, Any]:
    """Extract evaluation kwargs from example, handling raw_input -> input_nums mapping."""
    kwargs = {k: v for k, v in ex.items() if k not in ("input", "target")}
    if "raw_input" in ex:
        kwargs["input_nums"] = ex["raw_input"]
    return kwargs


def _unpack_eval_result(raw) -> tuple[bool, dict]:
    """Normalize evaluator output to (ok, metrics).

    Evaluators return either:
    - bool: simple correct/incorrect
    - dict: {"was_correct": bool, "metrics": {...}}
    """
    if isinstance(raw, dict):
        return raw["was_correct"], raw.get("metrics", {})
    return bool(raw), {}


def compute_micro_f1(predictions: list[dict]) -> float:
    """Compute Micro-F1 from predictions with tp/fp/fn metrics.

    Sums tp/fp/fn across all predictions that have them, computes global F1.
    Returns 0.0 if no tp/fp/fn data found.
    """
    total_tp = total_fp = total_fn = 0
    has_data = False
    for p in predictions:
        m = p.get("metrics", {})
        if "tp" in m:
            total_tp += m["tp"]
            total_fp += m["fp"]
            total_fn += m["fn"]
            has_data = True
    if not has_data:
        return 0.0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def make_result(preds: list[dict], aggregation: str = "majority") -> dict:
    """Build metrics from majority answers or all independent samples."""
    if aggregation not in {"majority", "sample_mean"}:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    scored_preds = preds
    if aggregation == "sample_mean":
        scored_preds = [sample for pred in preds for sample in pred.get("samples", [])]

    correct = sum(1 for p in scored_preds if p["was_correct"])
    result = {
        "accuracy": correct / len(scored_preds) if scored_preds else 0.0,
        "correct": correct,
        "total": len(scored_preds),
        "num_examples": len(preds),
        "aggregation": aggregation,
    }
    # Compute rich metrics if any prediction has them
    f1_values = [
        p["metrics"]["f1"]
        for p in scored_preds
        if p.get("metrics", {}).get("f1") is not None
    ]
    if f1_values:
        result["avg_f1"] = sum(f1_values) / len(f1_values)
        result["micro_f1"] = compute_micro_f1(scored_preds)
    else:
        result["avg_f1"] = None
        result["micro_f1"] = None
    return result


def _run_offline_loop(
    memory: MemorySystem,
    examples: list[dict[str, Any]],
    check_answer: Callable[..., bool],
    num_epochs: int = 1,
    batch_size: int = 1,
    max_workers: int = 32,
    logger: JSONLLogger | None = None,
    step_offset: int = 0,
    collect_trajectory: bool = True,
    val_examples: list[dict[str, Any]] | None = None,
    val_samples_per_example: int = 1,
    val_aggregation: str = "majority",
    skip_train_eval: bool = False,
) -> dict[str, Any]:
    """Run offline training: train with ground truth visible, then evaluate.

    In offline mode:
    1. Train phase: batch examples → learn_from_batch, multiple epochs
    2. If val_examples provided: eval on val after each epoch, keep best checkpoint
    3. Eval phase: predict on all examples to measure final accuracy (no updates)
       (skipped when skip_train_eval=True, e.g. val-only evolve runs)

    Returns accuracy measured AFTER training (not during).
    """
    trajectory = [] if collect_trajectory else None
    total_steps = num_epochs * len(examples)

    # Early stopping state
    best_val_acc = -1.0
    best_state = None
    best_epoch = 0
    best_val_result = None

    # Training phase: batch-based learning with ground truth visible
    step = 0
    for epoch in range(num_epochs):
        for batch_start in range(0, len(examples), batch_size):
            batch = examples[batch_start : batch_start + batch_size]

            # Create batch_results with ground truth as "prediction"
            batch_results = []
            for ex in batch:
                r = {
                    "input": ex["input"],
                    "prediction": ex["target"],  # Ground truth visible
                    "ground_truth": ex["target"],
                    "was_correct": True,
                }
                # Forward extra fields (e.g. raw_question) for memory systems
                for k, v in ex.items():
                    if k not in ("input", "target") and k not in r:
                        r[k] = v
                batch_results.append(r)

            t0 = time.time()
            memory.learn_from_batch(batch_results)
            train_ms = int((time.time() - t0) * 1000)

            if logger:
                global_idx = step_offset + step
                logger.log(
                    "train_batch",
                    step=global_idx,
                    epoch=epoch,
                    batch_size=len(batch),
                    train_ms=train_ms,
                )
                logger.checkpoint(global_idx, memory.get_state())

            step += len(batch)

        # Val eval after each epoch for early stopping
        if val_examples:
            val_result = evaluate_memory(
                memory,
                val_examples,
                check_answer,
                max_workers,
                samples_per_example=val_samples_per_example,
                cache_namespace="val",
                aggregation=val_aggregation,
            )
            val_acc = val_result["accuracy"]
            if logger:
                logger.log(
                    "val_epoch",
                    epoch=epoch,
                    val_acc=round(val_acc, 4),
                    val_correct=val_result["correct"],
                    val_total=val_result["total"],
                )
            print(
                f"  epoch {epoch}: val={val_acc:.1%} ({val_result['correct']}/{val_result['total']})",
                flush=True,
            )
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = memory.get_state()
                best_epoch = epoch
                best_val_result = val_result

    # Restore best checkpoint if we did early stopping
    if best_state is not None and best_epoch < num_epochs - 1:
        print(
            f"  early stopping: restoring epoch {best_epoch} (val={best_val_acc:.1%})",
            flush=True,
        )
        memory.set_state(best_state)
        if logger:
            logger.log(
                "early_stop", best_epoch=best_epoch, best_val_acc=round(best_val_acc, 4)
            )

    # Evaluation phase: predict on all examples (no updates)
    # Skip when skip_train_eval=True (val-only mode — saves ~15 min per system)
    if skip_train_eval:
        return {
            "accuracy": 0.0,
            "correct": 0,
            "total": len(examples),
            "trajectory": trajectory,
            "num_epochs": num_epochs,
            "val_result": best_val_result,
        }

    def predict_one(idx: int, ex: dict[str, Any]) -> tuple:
        pred, meta = memory.predict(ex["input"])
        prompt_info = memory.get_last_prompt_info()
        raw = check_answer(pred, ex["target"], **_get_eval_kwargs(ex))
        ok, metrics = _unpack_eval_result(raw)
        return idx, ex, pred, meta, ok, metrics, prompt_info

    results = [None] * len(examples)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(examples))) as exe:
        futures = {exe.submit(predict_one, i, ex): i for i, ex in enumerate(examples)}
        for future in as_completed(futures):
            idx, ex, pred, meta, ok, metrics, prompt_info = future.result()
            results[idx] = (ex, pred, meta, ok, metrics, prompt_info)

    correct = 0
    for idx, (ex, pred, meta, ok, metrics, prompt_info) in enumerate(results):
        global_idx = step_offset + total_steps + idx
        correct += int(ok)

        if logger:
            logger.log(
                "eval_step",
                step=global_idx,
                input_preview=ex["input"][:200],
                pred=pred,
                tgt=ex["target"],
                ok=ok,
                prompt_len=prompt_info["prompt_len"],
                prompt_hash=prompt_info["prompt_hash"],
            )

        if trajectory is not None:
            trajectory.append(
                {
                    "step": global_idx,
                    "input": ex["input"],
                    "prediction": pred,
                    "target": ex["target"],
                    "was_correct": ok,
                    "metrics": metrics,
                    "metadata": meta,
                }
            )

    return {
        "accuracy": correct / len(examples) if examples else 0.0,
        "correct": correct,
        "total": len(examples),
        "trajectory": trajectory,
        "num_epochs": num_epochs,
        "val_result": best_val_result,
    }


def run_inner_loop(
    memory: MemorySystem,
    examples: list[dict[str, Any]],
    check_answer: Callable[..., bool],
    batch_size: int = 1,
    max_workers: int = 32,
    logger: JSONLLogger | None = None,
    step_offset: int = 0,
    collect_trajectory: bool = True,
    mode: str = "online",
    num_epochs: int = 1,
    val_examples: list[dict[str, Any]] | None = None,
    val_samples_per_example: int = 1,
    val_aggregation: str = "majority",
    skip_train_eval: bool = False,
) -> dict[str, Any]:
    """Run training with memory system.

    Args:
        memory: Memory system to train. Must have thread-safe predict() if batch_size > 1.
        examples: List of examples with {input, target} (and optional raw_input)
        check_answer: Function (prediction, target, **kwargs) -> bool
        batch_size: Number of examples to predict before updating (1=fully online)
        max_workers: Max parallel workers for batch predictions
        logger: JSONLLogger for structured logging
        step_offset: Starting step number (for chunked training)
        collect_trajectory: Whether to collect full trajectory (disable for memory efficiency)
        mode: "online" or "offline"
            - online: predict first, then update with feedback (single pass)
            - offline: train with ground truth visible, can run multiple epochs
        num_epochs: Number of epochs for offline mode (ignored in online mode)
        val_examples: Validation examples for early stopping in offline mode
        val_samples_per_example: Independent predictions per validation example
        val_aggregation: "majority" or "sample_mean"
        skip_train_eval: Skip final train eval in offline mode (val-only evolve runs)
    """
    if mode == "offline":
        return _run_offline_loop(
            memory=memory,
            examples=examples,
            check_answer=check_answer,
            num_epochs=num_epochs,
            batch_size=batch_size,
            max_workers=max_workers,
            logger=logger,
            step_offset=step_offset,
            collect_trajectory=collect_trajectory,
            val_examples=val_examples,
            val_samples_per_example=val_samples_per_example,
            val_aggregation=val_aggregation,
            skip_train_eval=skip_train_eval,
        )
    # Online mode (default): predict batch → learn from batch
    correct = 0
    trajectory = [] if collect_trajectory else None

    def predict_one(idx: int, ex: dict[str, Any]) -> tuple:
        t0 = time.time()
        pred, meta = memory.predict(ex["input"])
        prompt_info = memory.get_last_prompt_info()
        return idx, ex, pred, meta, prompt_info, time.time() - t0

    for batch_start in range(0, len(examples), batch_size):
        batch = examples[batch_start : batch_start + batch_size]

        # PHASE 1: PREDICT (parallel within batch)
        if batch_size == 1:
            pred_results = [predict_one(0, batch[0])]
        else:
            pred_results = []
            with ThreadPoolExecutor(max_workers=min(max_workers, len(batch))) as exe:
                futures = {
                    exe.submit(predict_one, i, ex): i for i, ex in enumerate(batch)
                }
                for future in as_completed(futures):
                    pred_results.append(future.result())
            pred_results.sort(key=lambda x: x[0])

        # Build batch_results for learn_from_batch
        batch_results = []
        for idx, ex, pred, meta, prompt_info, _predict_s in pred_results:
            global_idx = step_offset + batch_start + idx
            inp, tgt = ex["input"], ex["target"]
            raw = check_answer(pred, tgt, **_get_eval_kwargs(ex))
            ok, metrics = _unpack_eval_result(raw)
            correct += int(ok)

            result = {
                "input": inp,
                "prediction": pred,
                "ground_truth": tgt,
                "was_correct": ok,
                "metadata": meta,
            }
            if metrics:
                result["metrics"] = metrics
            # Forward extra fields (e.g. raw_question) for memory systems
            for k, v in ex.items():
                if k not in ("input", "target") and k not in result:
                    result[k] = v
            batch_results.append(result)

            # Log individual step
            if logger:
                logger.log(
                    "step",
                    step=global_idx,
                    input_preview=inp[:200],
                    pred=pred,
                    tgt=tgt,
                    ok=ok,
                    prompt_len=prompt_info["prompt_len"],
                    prompt_hash=prompt_info["prompt_hash"],
                )

            if trajectory is not None:
                trajectory.append(
                    {
                        "step": global_idx,
                        "input": inp,
                        "prediction": pred,
                        "target": tgt,
                        "was_correct": ok,
                        "metrics": metrics,
                        "metadata": meta,
                    }
                )

        # PHASE 2: LEARN FROM BATCH
        t0 = time.time()
        memory.learn_from_batch(batch_results)
        learn_ms = int((time.time() - t0) * 1000)

        if logger:
            batch_idx = batch_start // batch_size
            logger.log(
                "learn_batch",
                batch_idx=batch_idx,
                batch_size=len(batch_results),
                learn_ms=learn_ms,
            )
            logger.checkpoint(
                step_offset + batch_start + len(batch) - 1, memory.get_state()
            )

    return {
        "accuracy": correct / len(examples) if examples else 0.0,
        "correct": correct,
        "total": len(examples),
        "trajectory": trajectory,
    }


def evaluate_memory(
    memory: MemorySystem,
    examples: list[dict[str, Any]],
    check_answer: Callable[..., bool],
    max_workers: int = 32,
    samples_per_example: int = 1,
    cache_namespace: str = "eval",
    aggregation: str = "majority",
) -> dict[str, Any]:
    """Evaluate without updating across one or more independent samples."""
    if samples_per_example < 1:
        raise ValueError("samples_per_example must be at least 1")
    if aggregation not in {"majority", "sample_mean"}:
        raise ValueError("aggregation must be 'majority' or 'sample_mean'")
    if not examples:
        return {
            "accuracy": 0.0,
            "correct": 0,
            "total": 0,
            "predictions": [],
            "avg_prompt_len": 0,
            "samples_per_example": samples_per_example,
            "aggregation": aggregation,
        }

    def predict_sample(idx: int, sample_idx: int, ex: dict[str, Any]) -> tuple:
        memory.set_llm_cache_namespace(f"{cache_namespace}:sample:{sample_idx}")
        memory.begin_call_trace()
        try:
            pred, metadata = memory.predict(ex["input"])
            prompt_info = memory.get_last_prompt_info()
        finally:
            llm_calls = memory.end_call_trace()
            memory.set_llm_cache_namespace(None)

        prompt_len = prompt_info.get("prompt_len") or 0
        prompt_text = prompt_info.get("prompt_text") or ""
        context_len = max(0, prompt_len - len(ex["input"])) if prompt_len else 0
        raw = check_answer(pred, ex["target"], **_get_eval_kwargs(ex))
        ok, metrics = _unpack_eval_result(raw)
        sample = {
            "sample_index": sample_idx,
            "prediction": pred,
            "was_correct": ok,
            "metadata": metadata,
            "prompt_len": prompt_len,
            "context_len": context_len,
            "prompt_text": prompt_text,
            "response_text": prompt_info.get("response_text") or "",
            "llm_calls": llm_calls,
        }
        if metrics:
            sample["metrics"] = metrics
        return idx, sample_idx, sample

    def build_result(idx: int, ex: dict[str, Any], samples: list[dict]) -> tuple:
        normalized_predictions = [s["prediction"].strip() for s in samples]
        vote_counts = Counter(normalized_predictions)
        winning_prediction = max(
            vote_counts,
            key=lambda prediction: (
                vote_counts[prediction],
                -normalized_predictions.index(prediction),
            ),
        )
        selected_idx = normalized_predictions.index(winning_prediction)
        selected = samples[selected_idx]

        result = {
            "trace_version": 2,
            "index": idx,
            "input": ex["input"],
            "prediction": selected["prediction"],
            "target": ex["target"],
            "was_correct": selected["was_correct"],
            "metadata": selected["metadata"],
            "prompt_len": selected["prompt_len"],
            "context_len": selected["context_len"],
            "prompt_text": selected["prompt_text"],
            "response_text": selected["response_text"],
            "llm_calls": selected["llm_calls"],
            "samples_per_example": samples_per_example,
            "selected_sample_index": selected_idx,
            "vote_counts": dict(vote_counts),
            "samples": samples,
        }
        if selected.get("metrics"):
            result["metrics"] = selected["metrics"]
        return idx, result

    # Samples are independent. Submit every (example, sample) pair at once so
    # a slow first sample cannot hold back the remaining samples for that item.
    samples_by_example = [
        [None] * samples_per_example for _ in range(len(examples))
    ]
    with ThreadPoolExecutor(
        max_workers=min(max_workers, len(examples) * samples_per_example)
    ) as exe:
        futures = {
            exe.submit(predict_sample, idx, sample_idx, ex): (idx, sample_idx)
            for idx, ex in enumerate(examples)
            for sample_idx in range(samples_per_example)
        }
        for future in as_completed(futures):
            idx, sample_idx, sample = future.result()
            samples_by_example[idx][sample_idx] = sample

    results = []
    for idx, ex in enumerate(examples):
        samples = samples_by_example[idx]
        if any(sample is None for sample in samples):
            raise RuntimeError(f"Missing sample result for example {idx}")
        _, result = build_result(idx, ex, samples)
        results.append(result)

    metrics = make_result(results, aggregation=aggregation)
    context_lens = [r["context_len"] for r in results]
    avg_context_len = int(sum(context_lens) / len(context_lens)) if context_lens else 0
    return {
        **metrics,
        "predictions": results,
        "avg_context_len": avg_context_len,
        "samples_per_example": samples_per_example,
    }


def load_memory_system(path: str, llm) -> MemorySystem:
    """Load a memory system from a file path.

    Accepts paths like:
    - 'agents/no_memory.py'
    - 'agents/my_candidate.py'
    - 'no_memory' (searches built-in and generated agents)
    """
    import importlib
    import inspect

    # Handle short names (without directory)
    if "/" not in path and not path.endswith(".py"):
        try:
            return load_memory_system(f"agents/{path}.py", llm)
        except (ModuleNotFoundError, ValueError):
            raise ValueError(f"Memory system '{path}' not found in agents") from None

    module_path = path.replace("/", ".").replace(".py", "")
    module = importlib.import_module(f".{module_path}", package="text_classification")

    for _, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, MemorySystem) and obj is not MemorySystem:
            return obj(llm=llm)

    raise ValueError(f"No MemorySystem subclass found in {path}")


def load_config() -> dict:
    """Load config from config.yaml."""
    import yaml

    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    import argparse

    from .data import ALL_TASKS, load_dataset_splits, load_dataset_splits_3way

    # Load config from YAML
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Run inner loop with memory system")
    parser.add_argument("--memory", default="agents/no_memory.py")
    parser.add_argument("--dataset", required=True, help=f"Options: {ALL_TASKS}")
    parser.add_argument("--seed", type=int, default=cfg["inner_loop"]["seed"])
    parser.add_argument("--model", default=None, help="Model to use (overrides config)")
    parser.add_argument(
        "--api-base", default=None, help="API base URL (overrides config)"
    )
    parser.add_argument(
        "--mode",
        default=cfg["inner_loop"].get("mode", "online"),
        choices=["online", "offline"],
        help="Training mode: online (predict->feedback->update) or offline (train with labels->eval)",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=cfg["inner_loop"].get("num_epochs", 1),
        help="Number of epochs for offline mode (ignored in online mode)",
    )
    parser.add_argument(
        "--num-train", type=int, default=None, help="Override num_train from config"
    )
    parser.add_argument(
        "--num-val", type=int, default=None, help="Override num_val from config"
    )
    parser.add_argument(
        "--num-test", type=int, default=None, help="Override num_test from config"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="LLM temperature (overrides model default)",
    )
    parser.add_argument(
        "--val-samples-per-example",
        type=int,
        default=cfg["inner_loop"].get("val_samples_per_example", 1),
        help="Independent predictions captured per validation item",
    )
    parser.add_argument(
        "--val-aggregation",
        choices=["majority", "sample_mean"],
        default=cfg["inner_loop"].get("val_aggregation", "majority"),
        help="Score the plurality answer or all independent val samples",
    )
    parser.add_argument(
        "--test-samples-per-example",
        type=int,
        default=1,
        help="Independent predictions per test item (default 1 = official protocol)",
    )
    parser.add_argument(
        "--test-aggregation",
        choices=["majority", "sample_mean"],
        default="majority",
        help="Score the plurality answer or all independent test samples",
    )
    # New output args: split val/test into separate files
    parser.add_argument(
        "--save-memory",
        default=None,
        help="Write memory state to this path after training",
    )
    parser.add_argument(
        "--load-memory",
        default=None,
        help="Load memory state from this path (skip training)",
    )
    parser.add_argument(
        "--val-output", default=None, help="Write val results JSON here"
    )
    parser.add_argument(
        "--test-output", default=None, help="Write test results JSON here"
    )
    parser.add_argument(
        "--val-trace-output",
        default=None,
        help="Write val prediction traces as JSONL (defaults beside --val-output)",
    )
    parser.add_argument(
        "--test-trace-output",
        default=None,
        help="Write test prediction traces as JSONL (defaults beside --test-output)",
    )
    parser.add_argument("--log", default=None, help="Path for JSONL training log")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.val_trace_output and not args.val_output:
        parser.error("--val-trace-output requires --val-output")
    if args.test_trace_output and not args.test_output:
        parser.error("--test-trace-output requires --test-output")
    if args.val_samples_per_example < 1:
        parser.error("--val-samples-per-example must be at least 1")
    if args.val_output and not args.val_trace_output:
        args.val_trace_output = str(trace_path_for_result(args.val_output))
    if args.test_output and not args.test_trace_output:
        args.test_trace_output = str(trace_path_for_result(args.test_output))

    # Skip if all requested outputs already exist
    outputs_to_check = [
        p
        for p in [
            args.val_output,
            args.val_trace_output,
            args.test_output,
            args.test_trace_output,
        ]
        if p
    ]
    if (
        outputs_to_check
        and all(Path(p).exists() for p in outputs_to_check)
        and not args.force
    ):
        print(f"Already complete, skipping: {outputs_to_check}")
        exit(0)

    # Resolve dataset sizes: CLI args > per-dataset overrides > defaults
    ds = cfg["dataset"]
    ds_overrides = ds.get("overrides", {}).get(args.dataset, {})
    num_train = (
        args.num_train
        if args.num_train is not None
        else ds_overrides.get("num_train", ds["num_train"])
    )
    num_val = (
        args.num_val
        if args.num_val is not None
        else ds_overrides.get("num_val", ds["num_val"])
    )
    num_test = (
        args.num_test
        if args.num_test is not None
        else ds_overrides.get("num_test", ds["num_test"])
    )

    eval_val = args.val_output is not None
    eval_test = args.test_output is not None

    print(f"Loading dataset: {args.dataset}", flush=True)
    if num_val > 0:
        train_examples, val_examples, test_examples, evaluator = (
            load_dataset_splits_3way(
                args.dataset,
                num_train=num_train,
                num_val=num_val,
                num_test=num_test,
                shuffle_seed=args.seed,
            )
        )
        print(
            f"Train: {len(train_examples)}, Val: {len(val_examples)}, Test: {len(test_examples)}",
            flush=True,
        )
    else:
        train_examples, test_examples, evaluator = load_dataset_splits(
            args.dataset,
            num_train=num_train,
            num_test=num_test,
            shuffle_seed=args.seed,
        )
        val_examples = []
        print(f"Train: {len(train_examples)}, Test: {len(test_examples)}", flush=True)

    from .llm import LLM

    # Resolve model/api_base: CLI args > first entry in config models list
    if args.model:
        model = args.model
    elif cfg.get("models"):
        model = cfg["models"][0]["model"]
    else:
        raise ValueError(
            "No model specified. Use --model or set 'models' in config.yaml"
        )
    # Cloud models (gemini/, openrouter/) don't use api_base
    _is_cloud = model.startswith(("gemini/", "openrouter/"))
    if args.api_base:
        api_base = args.api_base
    elif _is_cloud:
        api_base = None
    elif cfg.get("models"):
        api_base = cfg["models"][0].get("api_base")
    else:
        api_base = None
    llm = LLM(model=model, api_base=api_base, temperature=args.temperature)
    memory = load_memory_system(path=args.memory, llm=llm)
    memory_name = Path(args.memory).stem

    il = cfg["inner_loop"]
    max_workers = int(il.get("max_workers", 32))
    eval_interval = (
        il["eval_interval"] if il["eval_interval"] > 0 else len(train_examples) + 1
    )
    checkpoint_steps = set(range(0, len(train_examples) + 1, eval_interval))
    checkpoint_steps.add(len(train_examples) - 1)
    logger = JSONLLogger(args.log, checkpoint_steps=checkpoint_steps)
    logger.log(
        "meta",
        dataset=args.dataset,
        memory=memory_name,
        model=model,
        seed=args.seed,
        mode=args.mode,
        num_epochs=args.num_epochs if args.mode == "offline" else None,
        val_samples_per_example=args.val_samples_per_example,
        val_aggregation=args.val_aggregation,
        start_time=datetime.now().isoformat(),
    )

    train_correct = 0
    trained_val_result = None
    run_start = time.time()

    if args.load_memory:
        # Skip training — load saved memory state
        state = Path(args.load_memory).read_text()
        memory.set_state(state)
        print(f"Loaded memory state from {args.load_memory}", flush=True)
        train_acc = 0.0
    else:
        # Training loop
        mode_str = f"mode={args.mode}" + (
            f" epochs={args.num_epochs}" if args.mode == "offline" else ""
        )
        print(
            f"[0/{len(train_examples)}] {mode_str} {time.time() - run_start:.1f}s",
            flush=True,
        )

        if args.mode == "offline":
            chunk_results = run_inner_loop(
                memory,
                train_examples,
                evaluator,
                batch_size=il["batch_size"],
                max_workers=max_workers,
                logger=logger,
                step_offset=0,
                mode="offline",
                num_epochs=args.num_epochs,
                val_examples=val_examples if val_examples else None,
                val_samples_per_example=args.val_samples_per_example,
                val_aggregation=args.val_aggregation,
                skip_train_eval=not eval_test,
            )
            train_correct = chunk_results["correct"]
            trained_val_result = chunk_results.get("val_result")
            print(
                f"[{len(train_examples)}/{len(train_examples)}] {time.time() - run_start:.1f}s",
                flush=True,
            )
        else:
            for chunk_start in range(0, len(train_examples), eval_interval):
                chunk_end = min(chunk_start + eval_interval, len(train_examples))
                chunk_results = run_inner_loop(
                    memory,
                    train_examples[chunk_start:chunk_end],
                    evaluator,
                    batch_size=il["batch_size"],
                    max_workers=max_workers,
                    logger=logger,
                    step_offset=chunk_start,
                    mode="online",
                )
                train_correct += chunk_results["correct"]
                print(
                    f"[{chunk_end}/{len(train_examples)}] {time.time() - run_start:.1f}s",
                    flush=True,
                )

        train_acc = train_correct / len(train_examples) if train_examples else 0.0

        # Save memory state after training
        if args.save_memory:
            Path(args.save_memory).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_memory).write_text(memory.get_state())
            print(f"Saved memory state to {args.save_memory}", flush=True)

    # Eval: only run what's requested
    val_preds = []
    test_preds = []
    avg_context_len = 0

    context_lengths = []
    if eval_val:
        if trained_val_result is not None:
            result = trained_val_result
            print("Reusing offline validation predictions", flush=True)
        else:
            result = evaluate_memory(
                memory,
                val_examples,
                evaluator,
                max_workers=max_workers,
                samples_per_example=args.val_samples_per_example,
                cache_namespace="val",
                aggregation=args.val_aggregation,
            )
        context_lengths.append(result["avg_context_len"])
        val_preds = result["predictions"]
    if eval_test:
        result = evaluate_memory(
            memory,
            test_examples,
            evaluator,
            max_workers=max_workers,
            samples_per_example=args.test_samples_per_example,
            cache_namespace="test",
            aggregation=args.test_aggregation,
        )
        context_lengths.append(result["avg_context_len"])
        test_preds = result["predictions"]
    if context_lengths:
        avg_context_len = int(sum(context_lengths) / len(context_lengths))

    val_result = (
        make_result(val_preds, aggregation=args.val_aggregation)
        if val_preds
        else None
    )
    test_result = (
        make_result(test_preds, aggregation=args.test_aggregation)
        if test_preds
        else None
    )

    val_acc = val_result["accuracy"] if val_result else None
    test_acc = test_result["accuracy"] if test_result else None

    runtime = time.time() - run_start
    llm_usage = llm.get_usage()

    logger.log(
        "done",
        train_acc=round(train_acc, 4),
        train_correct=train_correct,
        train_total=len(train_examples),
        val_acc=round(val_acc, 4) if val_acc is not None else None,
        test_acc=round(test_acc, 4) if test_acc is not None else None,
        val_samples_per_example=(
            args.val_samples_per_example if val_acc is not None else None
        ),
        val_aggregation=args.val_aggregation if val_acc is not None else None,
        runtime_seconds=round(runtime, 2),
        memory_context_chars=avg_context_len,
        llm_calls=llm.total_calls,
        llm_input_tokens=llm.total_input_tokens,
        llm_output_tokens=llm.total_output_tokens,
    )

    # Print summary
    summary = f"Done: train={train_acc:.0%}"
    if val_acc is not None:
        summary += f" val={val_acc:.0%}"
    if test_acc is not None:
        summary += f" test={test_acc:.0%}"
    summary += f" time={runtime:.1f}s"
    print(summary, flush=True)

    # Build common metadata for output JSON
    def _build_output(
        result_dict: dict, samples_per_example: int, aggregation: str
    ) -> dict:
        return {
            "accuracy": result_dict["accuracy"],
            "correct": result_dict["correct"],
            "total": result_dict["total"],
            "dataset": args.dataset,
            "memory": args.memory,
            "model": model,
            "seed": args.seed,
            "mode": args.mode,
            "num_epochs": args.num_epochs if args.mode == "offline" else None,
            "samples_per_example": samples_per_example,
            "aggregation": aggregation,
            "num_examples": result_dict["num_examples"],
            "timestamp": datetime.now().isoformat(),
            "runtime_seconds": round(runtime, 2),
            "memory_context_chars": avg_context_len,
            "llm_calls": llm_usage["calls"],
            "llm_input_tokens": llm_usage["input_tokens"],
            "llm_output_tokens": llm_usage["output_tokens"],
            "llm_total_tokens": llm_usage["total_tokens"],
        }

    if args.val_output and val_result:
        write_prediction_trace(args.val_trace_output, val_preds)
        Path(args.val_output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.val_output, "w") as f:
            json.dump(
                _build_output(
                    val_result,
                    args.val_samples_per_example,
                    args.val_aggregation,
                ),
                f,
                indent=2,
            )
        print(f"Saved val results to {args.val_output}", flush=True)
        print(f"Saved val traces to {args.val_trace_output}", flush=True)

    if args.test_output and test_result:
        write_prediction_trace(args.test_trace_output, test_preds)
        Path(args.test_output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.test_output, "w") as f:
            json.dump(_build_output(test_result, 1, "majority"), f, indent=2)
        print(f"Saved test results to {args.test_output}", flush=True)
        print(f"Saved test traces to {args.test_trace_output}", flush=True)
