"""Train policies, calibrate on development runs, and compare on held-out runs."""

import argparse
import csv
import hashlib
import json
import logging
import os
import signal
import statistics
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from openevolve.adaptive_sampling import ACTION_NAMES, SamplingExperiment
from openevolve.api import run_evolution
from openevolve.config import Config, DatabaseConfig, EvaluatorConfig, LLMConfig, LLMModelConfig
from openevolve.controller import EvolutionFailedError

from .policies import load_policy, stagnation_policy, train
from .tasks import INITIAL_PROGRAMS, PROMPTS, TASKS, ScriptedLLM

METHODS = ("stock", "fixed", "stagnation", "tabular", "dqn", "dqn-myopic")
DEV_METHODS = ("stock", "fixed-exploit", "fixed-explore")
LEARNED = ("tabular", "dqn", "dqn-myopic")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def model_signature(model, api_base):
    return hashlib.sha256(f"{model}\n{api_base}".encode()).hexdigest()


def weights_signature(models):
    digest = hashlib.sha256()
    for filename in ("policies.json", "dqn.npz", "dqn-myopic.npz"):
        digest.update((models / filename).read_bytes())
    return digest.hexdigest()


def create_config(task, seed, model, api_base, api_key, scripted=False):
    model_config = LLMModelConfig(name=model, init_client=ScriptedLLM if scripted else None)
    config = Config(
        llm=LLMConfig(
            models=[model_config], api_base=api_base, api_key=api_key, retries=0, timeout=60,
        ),
        evaluator=EvaluatorConfig(
            timeout=10, max_retries=0, cascade_evaluation=False, parallel_evaluations=1,
        ),
        database=DatabaseConfig(num_islands=1, population_size=50, archive_size=20),
        language="python",
        diff_based_evolution=False,
        random_seed=seed,
        log_level="WARNING",
    )
    config.prompt.system_message = PROMPTS[task]
    return config


@contextmanager
def restore_run_environment():
    """The library installs process-wide log handlers and signal handlers per run."""
    logger = logging.getLogger()
    handlers, level = logger.handlers[:], logger.level
    signals = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for handler in logger.handlers[:]:
            if handler not in handlers:
                logger.removeHandler(handler)
                handler.close()
        logger.setLevel(level)
        for sig, handler in signals.items():
            signal.signal(sig, handler)


def make_evaluator(path, task, split):
    task_file = Path(__file__).with_name("tasks.py").resolve()
    path.write_text(
        f'''import json
import subprocess
import sys


def evaluate(program_path):
    try:
        result = subprocess.run(
            [sys.executable, "-B", {str(task_file)!r}, {task!r}, {split!r}, program_path],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {{"combined_score": 0.0, "error": "Solver exceeded the five-second timeout"}}
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip().splitlines()
        return {{"combined_score": 0.0, "error": detail[-1][:300] if detail else "Solver failed"}}
    except (OSError, ValueError) as exc:
        return {{"combined_score": 0.0, "error": str(exc)}}
'''
    )


def delayed_reward_ancestors(records):
    """Count zero-reward explore-mix children on later new-best lineages."""
    children = {}
    ancestors = set()
    for step in records:
        if step["reward"] > 0:
            parent_id = step["parent_id"]
            while parent_id in children:
                parent = children[parent_id]
                if parent["action"] == 2 and parent["reward"] == 0:
                    ancestors.add(parent_id)
                parent_id = parent["parent_id"]
        if step["child_id"] is not None:
            children[step["child_id"]] = step
    return len(ancestors)


def run_one(base, task, split, method, seed, args, endpoint, policy, target=None,
            scripted=False, policy_signature=None):
    directory = base / task / method / str(seed)
    directory.mkdir(parents=True, exist_ok=False)
    program = directory / "initial_program.py"
    program.write_text(INITIAL_PROGRAMS[task])
    evaluator = directory / "evaluator.py"
    make_evaluator(evaluator, task, split)
    model, api_base, api_key = endpoint
    config = create_config(task, seed, model, api_base, api_key, scripted)
    experiment = SamplingExperiment(args.budget, policy)
    started = time.perf_counter()
    error = None
    unexpected = None
    try:
        with restore_run_environment():
            run_evolution(
                program, evaluator, config=config, iterations=args.attempt_cap,
                output_dir=str(directory), sampling_experiment=experiment,
            )
    except EvolutionFailedError as exc:
        error = str(exc)
    except Exception as exc:
        # Persist partial trajectories and then let unexpected failures surface to the caller.
        error = str(exc)
        unexpected = exc

    elapsed = time.perf_counter() - started
    records = experiment.records()
    with (directory / "steps.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, allow_nan=False) + "\n")

    budget_complete = experiment.evaluations == args.budget
    status = "complete" if budget_complete else "attempt_cap"
    if error:
        status = "error"
    elif not budget_complete and len(records) < args.attempt_cap:
        status = "interrupted"
    initial = experiment.initial_score
    evaluated_steps = [step for step in records if step["evaluated"]]
    hit = None
    if target is not None and initial is not None:
        hit = 0 if initial >= target else next(
            (step["evaluations"] for step in evaluated_steps if step["best_score"] >= target), None
        )

    summary = {
        "task": task, "split": split, "method": method, "seed": seed,
        "model": model, "model_signature": model_signature(model, api_base),
        "policy_signature": policy_signature, "status": status, "error": error,
        "budget": args.budget, "attempt_cap": args.attempt_cap,
        "attempts": len(records), "evaluations": experiment.evaluations,
        "initial_score": initial, "final_score": records[-1]["best_score"] if records else initial,
        "mean_best_score": statistics.mean(s["best_score"] for s in evaluated_steps)
        if evaluated_steps else None,
        "target": target, "target_evaluation": hit,
        "generation_requests": sum(step["generation_requested"] for step in records),
        "reported_tokens": sum(step["tokens"] or 0 for step in records),
        "requests_with_token_counts": sum(step["tokens"] is not None for step in records),
        "failed_generations": sum(not step["evaluated"] for step in records),
        "failed_evaluations": sum(step["child_score"] is None for step in evaluated_steps),
        "positive_rewards": sum(step["reward"] > 0 for step in evaluated_steps),
        "zero_reward_explore_mix_ancestors": delayed_reward_ancestors(records),
        "actions": dict(Counter(ACTION_NAMES[s["action"]] for s in records if s["action"] is not None)),
        "occupied_cells": records[-1]["occupied_cells"] if records else None,
        "code_diversity": records[-1]["code_diversity"] if records else None,
        "controller_seconds": sum(step["controller_seconds"] for step in records),
        "wall_seconds": elapsed,
    }
    write_json(directory / "summary.json", summary)
    print(f"{split}/{task}/{method}/{seed}: {status}, {experiment.evaluations} evaluations, "
          f"best={summary['final_score']}, target evaluation={hit}", flush=True)
    if unexpected is not None:
        raise unexpected
    if status == "interrupted":
        raise KeyboardInterrupt
    return summary


def read_runs(directory):
    return [json.loads(path.read_text()) for path in sorted(directory.glob("*/*/*/summary.json"))]


def calibrate(args):
    runs = read_runs(args.output / "dev")
    if not runs:
        raise ValueError("No development results found")
    if any(run["status"] != "complete" for run in runs):
        raise ValueError("Development runs must complete before calibration")
    first = runs[0]
    settings = ("budget", "attempt_cap", "model_signature")
    if any(any(run[key] != first[key] for key in settings) for run in runs):
        raise ValueError("Development runs must use the same model and budgets")

    manual_targets = dict(args.target or [])
    tasks = {}
    for task in sorted({run["task"] for run in runs}):
        task_runs = [run for run in runs if run["task"] == task]
        by_method = {m: [run for run in task_runs if run["method"] == m] for m in DEV_METHODS}
        stock = by_method["stock"]
        seeds = sorted(run["seed"] for run in stock)
        if not seeds or any(sorted(r["seed"] for r in group) != seeds for group in by_method.values()):
            raise ValueError(f"Run all development methods with matched seeds for {task}")
        options = (("fixed-exploit", 0), ("fixed-explore", 2))
        fixed = max(options, key=lambda option: statistics.mean(
            r["mean_best_score"] for r in by_method[option[0]]
        ))[1]
        target = manual_targets.pop(task, statistics.median(r["final_score"] for r in stock))
        if not max(r["initial_score"] for r in stock) < target <= 1:
            raise ValueError(f"{task}: choose --target {task}=VALUE above the seed and at most 1")
        tasks[task] = {"target": target, "fixed_action": fixed, "development_seeds": seeds}
    if manual_targets:
        raise ValueError(f"No development runs for {', '.join(manual_targets)}")

    path = args.output / "calibration.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists; use a new output directory for another study")
    data = {key: first[key] for key in settings}
    data.update(tasks=tasks, policy_signature=weights_signature(args.models))
    write_json(path, data)
    print(f"Frozen calibration saved to {path}")


def summarize(base):
    runs = read_runs(base)
    if not runs:
        raise ValueError(f"No runs found in {base}")
    groups = defaultdict(list)
    for run in runs:
        groups[(run["task"], run["method"])].append(run)
    rows = []
    for (task, method), group in sorted(groups.items()):
        hits = [r["target_evaluation"] for r in group if r["target_evaluation"] is not None]
        scores = [r["final_score"] for r in group if r["final_score"] is not None]
        complete = [r for r in group if r["status"] == "complete"]
        # A miss after a full horizon receives budget + 1. Incomplete runs are
        # reported separately because their outcome at the horizon is unknown.
        penalized = [
            r["target_evaluation"] if r["target_evaluation"] is not None else r["budget"] + 1
            for r in complete if r["target"] is not None
        ]
        rows.append({
            "task": task, "method": method, "runs": len(group), "complete_runs": len(complete),
            "target_hits": len(hits) if group[0]["target"] is not None else None,
            "median_evaluations_on_hits": statistics.median(hits) if hits else None,
            "mean_evaluations_with_miss_penalty": statistics.mean(penalized) if penalized else None,
            "mean_final_score": statistics.mean(scores) if scores else None,
            "failed_generations": sum(r["failed_generations"] for r in group),
            "failed_evaluations": sum(r["failed_evaluations"] for r in group),
            "generation_requests": sum(r["generation_requests"] for r in group),
            "reported_tokens": sum(r["reported_tokens"] for r in group),
            "mean_wall_seconds": statistics.mean(r["wall_seconds"] for r in group),
        })
    write_json(base / "summary.json", rows)
    with (base / "curves.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("task", "method", "seed", "evaluation", "best_score", "target", "status"))
        for run in runs:
            task, method, seed = run["task"], run["method"], run["seed"]
            if run["initial_score"] is not None:
                writer.writerow((task, method, seed, 0, run["initial_score"], run["target"], run["status"]))
            trace = base / task / method / str(seed) / "steps.jsonl"
            with trace.open() as steps:
                for line in steps:
                    step = json.loads(line)
                    if step["evaluated"]:
                        writer.writerow((
                            task, method, seed, step["evaluations"], step["best_score"],
                            run["target"], run["status"],
                        ))
    print(f"Comparison saved to {base / 'summary.json'}")


def run_matrix(args, scripted=False):
    split = "smoke" if scripted else args.split
    base = args.output / split
    seeds = args.seeds or ([11, 12] if split == "dev" else [21, 22, 23])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique")
    methods = args.methods or (DEV_METHODS if split == "dev" else METHODS)
    if len(set(methods)) != len(methods):
        raise ValueError("Methods must be unique")
    if len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Tasks must be unique")
    if split == "dev" and set(methods) - set(DEV_METHODS):
        raise ValueError("Development supports stock, fixed-exploit, and fixed-explore")
    if split == "test" and set(methods) - set(METHODS):
        raise ValueError("Test supports stock, fixed, stagnation, tabular, dqn, and dqn-myopic")

    api_base = os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1")
    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL")
    if not scripted and (not api_key or not model):
        raise ValueError("Set OPENAI_API_KEY and OPENAI_MODEL before using a live model")

    calibration = None
    signature = weights_signature(args.models) if split != "dev" else None
    if split != "dev":
        metadata = json.loads((args.models / "policies.json").read_text())
        if metadata["budget"] != args.budget:
            raise ValueError("The simulated training budget must match the experiment budget")
    if split == "test":
        calibration = json.loads((args.output / "calibration.json").read_text())
        if calibration["model_signature"] != model_signature(model, api_base):
            raise ValueError("Use the same model and endpoint as calibration")
        if calibration["budget"] != args.budget or calibration["attempt_cap"] != args.attempt_cap:
            raise ValueError("Use the same candidate budget and attempt cap as calibration")
        if calibration["policy_signature"] != signature:
            raise ValueError("Learned policy files changed since calibration")
        for task in args.tasks:
            if task not in calibration["tasks"]:
                raise ValueError(f"Missing calibration for {task}")
            if set(seeds) & set(calibration["tasks"][task]["development_seeds"]):
                raise ValueError(f"Test seeds overlap development seeds for {task}")

    base.mkdir(parents=True, exist_ok=True)
    incomplete = False
    for task in args.tasks:
        settings = calibration["tasks"][task] if calibration else {}
        fixed_action = settings.get("fixed_action", 2)
        endpoint = ("scripted-" + task, "", "") if scripted else (model, api_base, api_key)
        policies = {
            "stock": None, "fixed": lambda _: fixed_action,
            "fixed-exploit": lambda _: 0, "fixed-explore": lambda _: 2,
            "stagnation": stagnation_policy,
        }
        for method in methods:
            if method in LEARNED:
                policies[method] = load_policy(method, args.models)
            for seed in seeds:
                directory = base / task / method / str(seed)
                if (directory / "summary.json").exists():
                    previous = json.loads((directory / "summary.json").read_text())
                    required = {
                        "budget": args.budget, "attempt_cap": args.attempt_cap,
                        "model_signature": model_signature(*endpoint[:2]),
                        "policy_signature": signature, "target": settings.get("target"),
                    }
                    if any(previous.get(key) != value for key, value in required.items()):
                        raise ValueError(f"Existing run settings differ in {directory}")
                    if args.retry_errors and previous["status"] in {"error", "interrupted"}:
                        history = directory.parent / ".retry_history"
                        history.mkdir(exist_ok=True)
                        directory.rename(history / f"{seed}-{time.time_ns()}")
                    else:
                        incomplete |= previous["status"] != "complete"
                        continue
                result = run_one(
                    base, task, split, method, seed, args, endpoint, policies[method],
                    settings.get("target"), scripted, signature,
                )
                if scripted and (
                    result["failed_generations"] != 1 or result["failed_evaluations"] != 1
                    or result["attempts"] != args.budget + 1
                ):
                    raise RuntimeError(f"Scripted failure accounting failed for {task}/{method}")
                incomplete |= result["status"] != "complete"
    summarize(base)
    return int(incomplete)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parse_target(value):
    try:
        task, score = value.split("=", 1)
        score = float(score)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected TASK=SCORE") from exc
    if task not in TASKS or not 0 < score <= 1:
        raise argparse.ArgumentTypeError("Expected a known task and a score in (0, 1]")
    return task, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train and freeze simulated policies")
    training.add_argument("--models", type=Path, required=True)
    training.add_argument("--seed", type=int, default=73)
    training.add_argument("--episodes", type=positive, default=500)
    training.add_argument("--budget", type=positive, default=100)

    runner = commands.add_parser("run", help="Run experiments with a live model")
    runner.add_argument("--split", choices=("dev", "test"), required=True)
    runner.add_argument("--output", type=Path, required=True)
    runner.add_argument("--models", type=Path)
    runner.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    runner.add_argument("--methods", choices=sorted(set(METHODS + DEV_METHODS)), nargs="+")
    runner.add_argument("--seeds", type=int, nargs="+")
    runner.add_argument("--budget", type=positive, default=100)
    runner.add_argument("--attempt-cap", type=positive)
    runner.add_argument("--retry-errors", action="store_true")

    calibration = commands.add_parser("calibrate", help="Freeze development targets and fixed mixes")
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--models", type=Path, required=True)
    calibration.add_argument("--target", type=parse_target, action="append")

    smoke = commands.add_parser("smoke", help="Run both benchmarks without network or API keys")
    smoke.add_argument("--output", type=Path, required=True)

    summary = commands.add_parser("summarize", help="Rebuild a comparison from run summaries")
    summary.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "train":
            train(args.models, args.seed, args.episodes, args.budget)
        elif args.command == "calibrate":
            calibrate(args)
        elif args.command == "summarize":
            summarize(args.directory)
        elif args.command == "smoke":
            args.budget, args.attempt_cap, args.seeds = 4, 6, [21]
            args.tasks, args.methods = TASKS, METHODS
            args.retry_errors = False
            args.models = args.output / "smoke-models"
            if not (args.models / "policies.json").exists():
                train(args.models, 73, 30, args.budget)
            return run_matrix(args, scripted=True)
        else:
            args.attempt_cap = args.attempt_cap or 3 * args.budget
            if args.attempt_cap < args.budget:
                raise ValueError("--attempt-cap must be at least --budget")
            if args.split == "test" and args.models is None:
                raise ValueError("--models is required for held-out testing")
            return run_matrix(args)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Experiment interrupted\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
