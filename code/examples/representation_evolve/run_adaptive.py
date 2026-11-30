"""Frozen, isolated A-ERS follow-up with fresh attempts and historical baselines."""

import argparse
import asyncio
from collections import defaultdict
from contextlib import nullcontext
from decimal import Decimal
import fcntl
import json
import math
from pathlib import Path
import shutil
import sys
import time

from .overnight_selection import count_attempts, duration, progress, run_child
from .run_pilot import credential, digest, read, save
from . import run_selection as shared
from .variants import GRID_BINDINGS, VARIANTS

ROOT = Path("results/representation-evolve")
OUTPUT = ROOT / "stage3-adaptive"
BASELINE = ROOT / "stage2-selection"
ARM = "aers"
RUNS = len(GRID_BINDINGS) * shared.REPETITIONS
PLANNED = RUNS * shared.CALLS
COEFFICIENT = .02
CUTOFF = Decimal("3")
MODULE = "examples.representation_evolve."


def hashes():
    here = Path(__file__).resolve().parent
    return shared.implementation_hashes() | {
        name: digest((here / name).read_text())
        for name in ("run_adaptive.py", "analyze_adaptive.py", "overnight_selection.py")
    }


def allocate(records, order):
    counts = dict.fromkeys(VARIANTS, 0)
    sums = dict.fromkeys(VARIANTS, .0)
    for record in records:
        variant = record["representation"]
        counts[variant] += 1
        sums[variant] += record["positive_gain"]
    if any(n < shared.PROBES_PER_VARIANT for n in counts.values()):
        raise ValueError("UCB requires all nine scheduled probe attempts")
    mean = {v: sums[v] / counts[v] for v in VARIANTS}
    scores = {v: mean[v] + COEFFICIENT * math.sqrt(math.log(len(records)) / counts[v]) for v in VARIANTS}
    return {"representation": max(order, key=scores.__getitem__), "attempts_completed": len(records),
            "counts": counts, "mean_positive_gain": mean, "ucb": scores}


def contained(output, baseline):
    for original in (baseline, ROOT / "stage1-pilot", ROOT / "stage2-selection", ROOT / "stage2-review"):
        if output.resolve().is_relative_to(original.resolve()):
            raise ValueError("Use a separate A-ERS output directory")


def prepare(output, baseline):
    contained(output, baseline)
    if (output / "protocol.json").exists() or count_attempts(output, "request"):
        raise ValueError("A-ERS output already has a protocol or attempts")
    past, _ = shared.validate_state(baseline)
    finished = read(baseline / "completed.json")
    if finished["attempts"] != shared.PLANNED or finished["winners"] != 72:
        raise ValueError("Historical baseline is incomplete")
    schedule, orders = [], {}
    for entry in read(baseline / "schedule.json"):
        if entry["arm"] == "ers":
            block = shared.block_id(entry["parent"], entry["repetition"], ARM)
            orders[block] = past["ers_tie_order_by_block"][entry["block"]]
            schedule.append(dict(entry, arm=ARM, block=block, position=len(schedule)+1))
    if len(schedule) != PLANNED or len(orders) != RUNS:
        raise ValueError("Historical ERS schedule does not match the required design")
    parents = read(baseline / "parents.json")
    for p, item in parents.items():
        for variant, meta in item["variants"].items():
            if not meta["equivalence"]["passed"] or meta["equivalence"]["cases"] != 36:
                raise ValueError(f"Unverified historical source {p}/{variant}")
            dest = output / "parents" / p
            dest.mkdir(parents=True, exist_ok=True)
            for filename in (f"{variant}.py", f"{variant}.equivalence.json"):
                shutil.copyfile(baseline / "parents" / p / filename, dest / filename)
    save(output / "parents.json", parents)
    save(output / "schedule.json", schedule)
    protocol = {
        "frozen_utc": shared.utc_now(), "exploratory": True, "primary": "A-ERS minus historical ERS held-out fitness",
        "arms": [ARM], "repetitions": shared.REPETITIONS, "calls_per_block": shared.CALLS,
        "total_attempts": PLANNED, "runs": RUNS, "probes_per_representation": shared.PROBES_PER_VARIANT,
        "ucb_coefficient": COEFFICIENT, "tie_order_by_block": orders,
        "decision_inputs": "Completed search outcomes within this block only; invalid and provider failures are zero gain",
        "coefficient_rationale": (
            "Stage 2 search outcomes averaged 0.03086 positive gain per attempt, with 0.06155 median among improvements. "
            "At t=9, n=3 the bonus is 0.01712. At t=29 it is 0.02119 for n=3 and 0.01059 for n=12, "
            "giving lightly sampled representations a meaningful but bounded preference. Fixed before fresh calls."
        ),
        "default_estimated_spend_cutoff_usd": str(CUTOFF),
        "historical_baseline": str(baseline.resolve()),
        "historical_hashes": {name: digest((baseline / name).read_text()) for name in (
            "analysis/runs.csv", "analysis/search-curves.csv", "completed.json", "protocol.json", "locked-winners.json",
        )},
        "implementation_sha256": hashes(),
        "schedule_sha256": digest((output / "schedule.json").read_text()),
        "parents_sha256": digest((output / "parents.json").read_text()),
    }
    for key in ("model", "temperature", "max_tokens", "endpoint", "model_seed", "provenance", "provider_policy",
                "parent_variant_sha256", "heldout_count", "heldout_solver_seed", "heldout_scoring",
                "heldout_invalid_or_missing", "query_budget", "prompt_sha256", "winner",
                "standard_list_price_usd_per_million", "timeout_per_eight_landscapes"):
        protocol[key] = past[key]
    save(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(digest((output / "protocol.json").read_text()) + "\n")
    print(f"Frozen A-ERS protocol and {PLANNED} fresh attempt slots in {output}.")


def state(output, historical=False):
    source = (output / "protocol.json").read_text()
    protocol = json.loads(source)
    baseline = Path(protocol["historical_baseline"])
    contained(output, baseline)
    if digest(source) != (output / "protocol.sha256").read_text().strip() or hashes() != protocol["implementation_sha256"]:
        raise ValueError("Frozen protocol or implementation changed")
    for name in ("parents", "schedule"):
        if digest((output / f"{name}.json").read_text()) != protocol[f"{name}_sha256"]:
            raise ValueError(f"Frozen {name} changed")
    if historical:
        for name, expected in protocol["historical_hashes"].items():
            if digest((baseline / name).read_text()) != expected:
                raise ValueError(f"Historical baseline changed: {name}")
    sources = {}
    for parent, variants in protocol["parent_variant_sha256"].items():
        for variant, fingerprint in variants.items():
            text = (output / "parents" / parent / f"{variant}.py").read_text()
            if digest(text) != fingerprint:
                raise ValueError(f"Prepared source changed: {parent}/{variant}")
            sources[parent, variant] = text
    schedule = read(output / "schedule.json")
    if [slot["position"] for slot in schedule] != list(range(1, PLANNED+1)):
        raise ValueError("A-ERS journal schedule is not exactly 540 positions")
    return protocol, sources, schedule


async def execute(output, key=None, cutoff=CUTOFF):
    protocol, sources, schedule = state(output)
    parents = read(output / "parents.json")
    blocks = defaultdict(list)
    estimated = Decimal(0)
    cooldown, last_started = 0, 0
    context = (shared.AsyncOpenAI(api_key=key, base_url=shared.GEMINI_ENDPOINT, max_retries=0,
                                timeout=shared.API_TIMEOUT) if key else nullcontext())
    async with context as client:
        for slot in schedule:
            block, parent, position = (slot[k] for k in ("block", "parent", "position"))
            representation = slot["planned_representation"]
            if representation is None:
                decision = allocate(blocks[block], protocol["tie_order_by_block"][block])
                choice = output / "decisions" / f"{position:04d}.json"
                if choice.exists():
                    if read(choice) != decision:
                        raise ValueError(f"Replay UCB decision differs at {position}")
                else:
                    save(choice, decision)
                representation = decision["representation"]
            path = output / "attempts" / f"{position:04d}"
            fresh = not (path / "request.json").exists()
            if fresh:
                if not key:
                    raise ValueError("Gemini key required before sending a new request")
                if estimated + shared.ATTEMPT_RESERVE_USD > cutoff:
                    raise ValueError(f"Estimated spending cutoff ${cutoff:.2f} reached. Progress saved.")
                await asyncio.sleep(max(0, cooldown-time.time(), last_started+shared.MIN_CALL_INTERVAL-time.time()))
            record = await shared.run_slot(path, slot, representation, sources[parent, representation],
                                           parents[parent]["search_fitness"], client)
            blocks[block].append(record)
            last_started = record["started_at"]
            estimated += shared.estimated_attempt_cost(read(path / "response.json"))
            error = record["provider_error"] or {}
            status = error.get("status_code")
            if status in (429, 503):
                cooldown = max(cooldown, record["finished_at"] + max(shared.COOLDOWN, error.get("retry_after_seconds", 0)))
            if fresh:
                print(f"[{position}/{PLANNED}] {block} call {slot['call']}: {representation} {record['status']} | est. ${estimated:.4f}", flush=True)
                if status in (401, 403) or error.get("quota_exhausted"):
                    raise ValueError(f"Gemini authorization or quota stop (HTTP {status}). Progress saved.")
    if len(blocks) != RUNS or any(len(group) != shared.CALLS for group in blocks.values()):
        raise ValueError("Incomplete A-ERS blocks")
    shared.lock_and_evaluate(output, blocks)
    save(output / "completed.json", {"completed_utc": shared.utc_now(), "attempts": PLANNED, "winners": RUNS,
                                     "estimated_spend_with_reserves_usd": float(estimated)})


def supervise(output, key_path, cutoff):
    state(output)
    with (output / ".overnight.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started, initial = time.monotonic(), count_attempts(output, "record")
        def report(stage, result=None):
            snapshot = progress(output, PLANNED, stage, started, initial)
            if result is not None:
                snapshot["exit_code"] = result
            save(output / "overnight-status.json", snapshot)
            display(snapshot)
        if not (output / "completed.json").exists():
            cmd = [sys.executable, "-u", "-B", "-m", MODULE+"run_adaptive", "worker", "--output", str(output),
                   "--spend-cutoff-usd", str(cutoff)]
            if key_path:
                cmd.extend(["--api-key-file", str(key_path)])
            rc = run_child(cmd, lambda: report("running"))
            if rc:
                report("stopped: runner exit", rc)
                return rc
        rc = run_child([sys.executable, "-u", "-B", "-m", MODULE+"analyze_adaptive", str(output)],
                       lambda: report("analyzing"))
        report("stopped: analysis exit" if rc else "complete", rc)
        return rc


def display(snapshot):
    print(f"{snapshot['stage']} | {snapshot['completed_attempts']}/{PLANNED} attempts | "
          f"{snapshot['heldout_scores']}/{RUNS} held-out scores | elapsed {duration(snapshot['elapsed_seconds'])} | "
          f"estimated generation remaining {duration(snapshot['eta_seconds'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "worker", "status"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--spend-cutoff-usd", type=shared.spend_cutoff, default=CUTOFF)
    args = parser.parse_args()
    output = args.output
    try:
        if args.action == "status":
            if not (output / "overnight-status.json").exists():
                print("No A-ERS launch has been recorded.")
                return 0
            with (output / ".overnight.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    print("Supervisor process is idle.")
                except BlockingIOError:
                    print("Supervisor process is active.")
                display(read(output / "overnight-status.json"))
        elif args.action == "run":
            return supervise(output, args.api_key_file, args.spend_cutoff_usd)
        else:
            contained(output, args.baseline)
            output.mkdir(parents=True, exist_ok=True)
            with (output / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.action == "prepare":
                    prepare(output, args.baseline)
                else:
                    key = credential(args.api_key_file) if count_attempts(output, "request") < PLANNED else None
                    asyncio.run(execute(output, key, args.spend_cutoff_usd))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
