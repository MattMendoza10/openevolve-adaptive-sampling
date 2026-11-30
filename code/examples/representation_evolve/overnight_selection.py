"""Supervise the frozen Stage 2 runner and its analyzer in a local process."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from .run_pilot import read, save
from .run_selection import DEFAULT_SPEND_CUTOFF_USD, spend_cutoff, validate_state

DEFAULT_OUTPUT = Path("results/representation-evolve/stage2-selection")
PROGRESS_INTERVAL = 15
MODULE = "examples.representation_evolve."


def duration(seconds):
    if seconds is None:
        return "pending"
    hours, remaining = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(remaining, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


def count_attempts(output, artifact):
    return sum(1 for _ in (output / "attempts").glob(f"*/{artifact}.json"))


def progress(output, planned, stage, started, initial_count):
    elapsed = time.monotonic() - started
    completed = count_attempts(output, "record")
    new = completed - initial_count
    remaining = max(0, planned - completed)
    eta = (elapsed * remaining / new if new > 0 else None) if remaining else 0
    holdouts = sum(1 for _ in (output / "heldout").glob("*.json"))
    return {
        "stage": stage, "completed_attempts": completed, "planned_attempts": planned,
        "heldout_scores": holdouts, "elapsed_seconds": round(elapsed), "eta_seconds": eta,
    }


def display(state):
    print(
        f'{state["stage"]}: {state["completed_attempts"]}/{state["planned_attempts"]} attempts saved'
        f' | {state["heldout_scores"]}/72 held-out scores'
        f' | elapsed {duration(state["elapsed_seconds"])}'
        f' | estimated generation remaining {duration(state["eta_seconds"])}',
        flush=True,
    )


def run_child(command, report):
    with subprocess.Popen(command, stdin=subprocess.DEVNULL) as child:
        while True:
            report()
            try:
                return child.wait(timeout=PROGRESS_INTERVAL)
            except subprocess.TimeoutExpired:
                continue


def supervise(output, key_path, cutoff=DEFAULT_SPEND_CUTOFF_USD):
    protocol, _ = validate_state(output)
    planned = protocol["total_attempts"]
    launcher_lock = output / ".overnight.lock"
    with launcher_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        initial_count = count_attempts(output, "record")

        def report(stage, code=None):
            state = progress(output, planned, stage, started, initial_count)
            if code is not None:
                state["exit_code"] = code
            save(output / "overnight-status.json", state)
            display(state)

        if not (output / "completed.json").is_file():
            command = [sys.executable, "-u", "-B", "-m", MODULE + "run_selection",
                       "run", "--output", str(output)]
            command += ["--spend-cutoff-usd", str(cutoff)]
            if key_path and count_attempts(output, "request") < planned:
                command += ["--api-key-file", str(key_path)]
            result = run_child(command, lambda: report("running"))
            if result:
                report("stopped: runner exit", result)
                return result

        command = [sys.executable, "-u", "-B", "-m", MODULE + "analyze_selection", str(output)]
        result = run_child(command, lambda: report("analyzing"))
        report("stopped: analysis exit" if result else "complete", result)
        if result == 0:
            print(f"Results and figures: {output / 'analysis'}", flush=True)
        return result


def status(output):
    path = output / "overnight-status.json"
    if not path.exists():
        print("No overnight launch has been recorded for this run.")
        return
    with (output / ".overnight.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
        print("Supervisor process is active." if active else "Supervisor process is idle.")
    display(read(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--spend-cutoff-usd", type=spend_cutoff, default=DEFAULT_SPEND_CUTOFF_USD)
    parser.add_argument("--api-key-file", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "status":
            status(args.output)
        else:
            return supervise(args.output, args.api_key_file, args.spend_cutoff_usd)
    except BlockingIOError:
        parser.exit(1, "A supervisor is already active for this output directory. Use the status subcommand.\n")
    except (OSError, ValueError, EOFError, json.JSONDecodeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
