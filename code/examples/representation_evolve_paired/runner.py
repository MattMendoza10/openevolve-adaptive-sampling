"""Experiment 6: paired fixed-parent continuations after a single shared probe phase."""

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from examples.representation_evolve import run_adaptive as adaptive, run_selection as shared
from examples.representation_evolve.run_evolution import lock
from examples.representation_evolve.run_pilot import credential, digest, parse_full_rewrite, read, save

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HISTORICAL = ROOT / "results/representation-evolve/stage2-selection"
HOLDOUT = (860601, 860602)
ARMS = ("ers", "aers")
SEED = 601204
CUTOFF = Decimal("5")


def fingerprints():
    return adaptive.hashes() | {
        f"paired/{p.name}": digest(p.read_text())
        for p in HERE.glob("*.py") if not p.name.startswith("test_")
    }


def schedule(smoke=False):
    blocks = [(p, r) for p in sorted(shared.GRID_BINDINGS) for r in range(1, 4)]
    if smoke:
        blocks = blocks[:1]
    rng = random.Random(SEED)
    probes, ties = {}, {}
    for p, r in blocks:
        block = f"{p}__r{r}"
        probes[block] = list(shared.VARIANTS) * 3
        rng.shuffle(probes[block])
        ties[block] = rng.sample(shared.VARIANTS, 3)
    slots = []
    for call in range(1, (12 if smoke else 30) + 1):
        rng.shuffle(blocks)
        for parent, repetition in blocks:
            block = f"{parent}__r{repetition}"
            arms = ["shared"] if call <= 9 else list(ARMS)
            if call > 9:
                rng.shuffle(arms)
            for arm in arms:
                slots.append(dict(position=len(slots)+1, block=block, parent=parent,
                                  repetition=repetition, call=call, arm=arm,
                                  phase="probe" if arm == "shared" else "followup",
                                  planned_representation=probes[block][call-1] if arm == "shared" else None))
    return slots, ties


def destination(output):
    output = output.resolve()
    allowed = (ROOT / "results/representation-evolve-paired").resolve()
    if output == allowed or output.is_relative_to(allowed):
        if output == allowed:
            raise ValueError("Use a run-specific subdirectory")
        return output
    if output.is_relative_to(ROOT):
        raise ValueError("Use results/representation-evolve-paired/<run> or a scratch path outside the repository")
    return output


def historical_sources(root):
    protocol, sources = shared.validate_state(root)
    parents = read(root / "parents.json")
    if (set(parents) != set(shared.GRID_BINDINGS)
            or read(root / "completed.json")["attempts"] != shared.PLANNED):
        raise ValueError("Expected the completed Experiment 2 source archive")
    for (parent, variant), source in sources.items():
        info = parents[parent]["variants"][variant]
        fixture = read(root / "parents" / parent / f"{variant}.equivalence.json")
        if info["sha256"] != digest(source) or not fixture["checks"]["passed"] or fixture["checks"]["cases"] != 36:
            raise ValueError(f"Unverified source {parent}/{variant}")
    if len(sources) != 18 or any(protocol[k] != v for k, v in generation().items()):
        raise ValueError("Historical sources or generation settings differ from Experiment 3")
    return protocol, parents, sources


def generation():
    return dict(model=shared.MODEL, temperature=shared.TEMPERATURE, max_tokens=shared.MAX_TOKENS,
                endpoint=shared.GEMINI_ENDPOINT, prompt_sha256=digest(json.dumps(shared.request(""))))


def historical_probe_audit(root):
    protocol, parents, sources = historical_sources(root)
    blocks, status, provider_ids = defaultdict(list), Counter(), set()
    cost = Decimal(0)
    seconds = 0
    for slot in read(root / "schedule.json"):
        if slot["arm"] != "ers" or slot["call"] > 9:
            continue
        path = root / "attempts" / f'{slot["position"]:04d}'
        request, response, record = (read(path / f"{kind}.json") for kind in ("request", "response", "record"))
        variant = slot["planned_representation"]
        source = sources[slot["parent"], variant]
        if (request["slot"] != slot or any(record[k] != v for k, v in slot.items())
                or request["representation"] != variant or record["representation"] != variant
                or request["parameters"]["messages"] != shared.request(source)
                or record["source_sha256"] != digest(source)
                or record["parent_fitness"] != parents[slot["parent"]]["search_fitness"]):
            raise ValueError(f"Historical probe mismatch at {slot['position']}")
        response_id = (response.get("raw_response") or {}).get("id")
        if response_id:
            if response_id in provider_ids:
                raise ValueError("Duplicate historical response ID")
            provider_ids.add(response_id)
        if record["status"] == "valid" and not (path / "offspring.py").is_file():
            raise ValueError(f"Missing historical offspring at {slot['position']}")
        blocks[slot["block"]].append(record)
        status[record["status"]] += 1
        cost += shared.estimated_attempt_cost(response)
        seconds += response["seconds"]
    if len(blocks) != 18 or sum(status.values()) != 162:
        raise ValueError("Historical ERS probes are incomplete")
    for block, trials in blocks.items():
        shared.select_representation(trials, protocol["ers_tie_order_by_block"][block])
    return dict(blocks=len(blocks), requests=sum(status.values()), statuses=dict(status),
                unique_response_ids=len(provider_ids), estimated_cost=str(cost), provider_seconds=seconds)


def prepare(output, baseline, smoke=False):
    if any(p.name != ".lock" for p in output.iterdir()):
        raise ValueError("Prepare requires an empty directory")
    _, parents, sources = historical_sources(baseline)
    slots, ties = schedule(smoke)
    fixture_hashes = {}
    for (parent, form), source in sources.items():
        folder = output / "parents" / parent
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{form}.py").write_text(source)
        fixture = folder / f"{form}.equivalence.json"
        shutil.copyfile(baseline / "parents" / parent / fixture.name, fixture)
        fixture_hashes[str(fixture.relative_to(output))] = digest(fixture.read_text())
    save(output / "parents.json", parents)
    save(output / "schedule.json", slots)
    protocol = generation() | {
        "experiment": 6, "profile": "offline-smoke" if smoke else "fresh-shared", "frozen_utc": shared.utc_now(),
        "scheduler_seed": SEED, "tie_orders": ties, "repetitions": 1 if smoke else 3,
        "shared_attempts": sum(s["arm"] == "shared" for s in slots), "total_attempts": len(slots),
        "calls_per_arm": 12 if smoke else 30, "shared_per_pair": 9, "ucb_coefficient": adaptive.COEFFICIENT,
        "holdout_seeds": list(HOLDOUT), "heldout_cases": 16, "search_seed": shared.SEARCH_LANDSCAPE,
        "heldout_solver_seed": shared.PRNG_SEEDS[0], "query_budget": shared.QUERY_LIMIT,
        "primary": "A-ERS minus ERS final held-out fitness",
        "secondary": "A-ERS minus ERS change in best search fitness from call 9 to final call",
        "statistics": "Mean differences across repetitions within each parent; enumerate all parent bootstrap samples for percentile 95% intervals",
        "winner": "Highest valid offspring search fitness; earliest call breaks ties; no winner contributes zero",
        "provider_policy": "No retries; invalid and failed attempts receive zero positive gain; unconfirmed request consumes slot; stop on auth or exhausted quota",
        "estimated_cutoff_usd": str(CUTOFF), "reference_protocol_sha256": digest((baseline / "protocol.json").read_text()),
        "fixture_hashes": fixture_hashes, "implementation_sha256": fingerprints(),
        **{f"{name}_sha256": digest((output / f"{name}.json").read_text()) for name in ("parents", "schedule")},
    }
    save(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(digest((output / "protocol.json").read_text()) + "\n")
    return protocol


def load(output):
    data = (output / "protocol.json").read_text()
    p = json.loads(data)
    slots, ties = schedule(p["profile"] == "offline-smoke")
    parents = read(output / "parents.json")
    if (digest(data) != (output / "protocol.sha256").read_text().strip()
            or p["implementation_sha256"] != fingerprints() or slots != read(output / "schedule.json")
            or ties != p["tie_orders"]
            or any(p[f"{n}_sha256"] != digest((output / f"{n}.json").read_text()) for n in ("parents", "schedule"))
            or any(digest((output / path).read_text()) != h for path, h in p["fixture_hashes"].items())):
        raise ValueError("Frozen protocol, inputs, or implementation differ")
    sources = {}
    for name, item in parents.items():
        for form, meta in item["variants"].items():
            source = (output / "parents" / name / f"{form}.py").read_text()
            if digest(source) != meta["sha256"]:
                raise ValueError(f"Source changed: {name}/{form}")
            sources[name, form] = source
    return p, slots, parents, sources


def check_journal(output, slots):
    envelope = output / "attempts"
    saved = {p.name for p in envelope.iterdir() if p.is_dir()} if envelope.exists() else set()
    requests = {p.parent.name for p in envelope.glob("*/request.json")}
    records = {p.parent.name for p in envelope.glob("*/record.json")}
    responses = {p.parent.name for p in envelope.glob("*/response.json")}
    if (saved - {f'{slot["position"]:04d}' for slot in slots}
            or requests != {f"{i:04d}" for i in range(1, len(requests)+1)}
            or records != {f"{i:04d}" for i in range(1, len(records)+1)}
            or not records <= responses <= requests or len(requests)-len(records)>1):
        raise ValueError("Attempt journal is outside the schedule or has a missing reservation")


def initial_state(probes, order):
    selected, means = shared.select_representation(probes, order)
    aers = adaptive.allocate(probes, order)
    if means != aers["mean_positive_gain"]:
        raise ValueError("Call-9 gain statistics do not match")
    return dict(call=9, probe_positions=[r["position"] for r in probes],
                probe_sha256=[digest(json.dumps(r, sort_keys=True)) for r in probes],
                counts=aers["counts"], mean_positive_gain=means, best=shared.winner(probes),
                first_followup=selected)


def same_or_save(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Journal replay disagrees: {path}")
    else:
        save(path, payload)


def checked_record(path, slot, variant, source, baseline):
    record = read(path / "record.json")
    intent = read(path / "request.json")
    response = read(path / "response.json")
    expected_params = {k: generation()[k] for k in ("model", "temperature", "max_tokens")}
    expected_params["messages"] = shared.request(source)
    fitness = record["offspring_fitness"]
    if (any(record[k] != v for k, v in slot.items()) or record["source_sha256"] != digest(source)
            or record["representation"] != variant or record["parent_fitness"] != baseline
            or record["positive_gain"] != (max(0, fitness - baseline) if fitness is not None else 0)
            or intent["slot"] != slot or intent["representation"] != variant or intent["parameters"] != expected_params
            or (record["status"] == "valid" and not (path / "offspring.py").is_file())):
        raise ValueError(f"Request or score differs at slot {slot['position']}")
    if (path / "offspring.py").is_file():
        if (path / "offspring.py").read_text() != (parse_full_rewrite(response.get("text") or "") or ""):
            raise ValueError(f"Offspring differs from saved response at slot {slot['position']}")
    return record, response


def spool(output, slots, sources, parents, protocol, *, audit=False):
    """Yield each scheduled choice. Replay decisions from committed records on restart."""
    probes, arms, initial = defaultdict(list), {}, {}
    for slot in slots:
        block, arm = slot["block"], slot["arm"]
        order = protocol["tie_orders"][block]
        if arm == "shared":
            records = probes[block]
            form = slot["planned_representation"]
        else:
            if block not in initial:
                for strategy in ARMS:
                    arms[block, strategy] = deepcopy(probes[block])
                snapshots = {strategy: initial_state(arms[block, strategy], order) for strategy in ARMS}
                if snapshots["ers"] != snapshots["aers"]:
                    raise ValueError(f"Call-9 states differ: {block}")
                initial[block] = snapshots["ers"]
                state_file = output / "initial-states" / f"{block}.json"
                if audit and not state_file.is_file():
                    raise ValueError(f"Missing call-9 snapshot: {block}")
                same_or_save(state_file, snapshots)
            records = arms[block, arm]
            # At call 10 every form has three probes. The common UCB bonus
            # cancels, so compare the unrounded means with the same tie order.
            form = (initial[block]["first_followup"] if arm == "ers" or slot["call"] == 10
                    else adaptive.allocate(records, order)["representation"])
        source = sources[slot["parent"], form]
        baseline = parents[slot["parent"]]["search_fitness"]
        yield slot, form, source, baseline, records, arms


def evaluate_holdout(source, seeds):
    with tempfile.TemporaryDirectory(prefix="paired-holdout-") as tmp:
        candidate = Path(tmp) / "candidate.py"
        candidate.write_text(source)
        batches = []
        for seed in seeds:
            try:
                call = subprocess.run([sys.executable, "-I", "-B", str(HERE / "holdout.py"), str(candidate), str(seed)],
                                      capture_output=True, check=True, timeout=shared.TIMEOUT,
                                      env={"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8"}, cwd=tmp)
                result = json.loads(call.stdout)
            except (ValueError, subprocess.SubprocessError) as exc:
                result = dict(valid=False, cases=[], error=type(exc).__name__)
            batches.append(dict(landscape_seed=seed, **result))
    valid = all(b["valid"] and len(b["cases"]) == 8 for b in batches)
    values = [c["objective_value"] for b in batches for c in b["cases"]] if valid else []
    return dict(valid=valid, fitness=1 / (1 + sum(values) / (4 * len(values))) if valid else 0,
                batches=batches)


def finish(output, arms, protocol):
    winners = {}
    for (block, arm), records in sorted(arms.items()):
        top = shared.winner(records)
        winner = None
        if top:
            source = f'attempts/{top["position"]:04d}/offspring.py'
            winner = dict(source=source, sha256=digest((output / source).read_text()), call=top["call"],
                          search_fitness=top["offspring_fitness"], representation=top["representation"])
        winners[f"{block}__{arm}"] = winner
    lock_file = output / "locked-winners.json"
    if not lock_file.exists():
        save(lock_file, dict(locked_utc=shared.utc_now(), winners=winners))
    if read(lock_file)["winners"] != winners:
        raise ValueError("Replayed winners differ from lock")
    cache = {}
    for block, winner in winners.items():
        target = output / "heldout" / f"{block}.json"
        if target.exists():
            existing = read(target)
            if existing["winner"] != winner or existing["seeds"] != protocol["holdout_seeds"]:
                raise ValueError(f"Existing held-out record differs: {block}")
            if winner:
                if winner["sha256"] in cache and cache[winner["sha256"]] != existing["evaluation"]:
                    raise ValueError("Same winner has inconsistent held-out scores")
                cache[winner["sha256"]] = existing["evaluation"]
            continue
        if winner is None:
            score = dict(valid=False, fitness=0, batches=[], error="No valid search winner")
        else:
            key = winner["sha256"]
            if key not in cache:
                cache[key] = evaluate_holdout((output / winner["source"]).read_text(), protocol["holdout_seeds"])
            score = cache[key]
        save(target, dict(winner=winner, seeds=protocol["holdout_seeds"], evaluation=score))


async def mock_reply(client, parameters):
    return dict(text="def solve(objective):\n    return (0.0, 0.0)\n",
                usage=None, seconds=0, finished_at=time.time())


async def execute(output, key_file=None, stop_after=None):
    protocol, slots, parents, sources = load(output)
    check_journal(output, slots)
    if (output / "completed.json").exists():
        return
    smoke = protocol["profile"] == "offline-smoke"
    client_context = nullcontext()
    if not smoke and any(not (output / "attempts" / f'{s["position"]:04d}' / "request.json").exists() for s in slots):
        client_context = shared.AsyncOpenAI(api_key=credential(key_file), base_url=shared.GEMINI_ENDPOINT,
                                           max_retries=0, timeout=shared.API_TIMEOUT)
    async with client_context as client:
        spent, last, cooldown = Decimal(0), 0, 0
        for slot, form, source, baseline, records, arms in spool(output, slots, sources, parents, protocol):
            pos = slot["position"]
            if stop_after is not None and pos > stop_after:
                return
            path = output / "attempts" / f"{pos:04d}"
            fresh = not (path / "request.json").exists()
            if fresh and not smoke:
                if client is None or spent + shared.ATTEMPT_RESERVE_USD > CUTOFF:
                    raise ValueError(f"Estimated cutoff reached at ${spent:.4f}; no request sent")
                await asyncio.sleep(max(0, cooldown-time.time(), last+shared.MIN_CALL_INTERVAL-time.time()))
            context = patch.object(shared, "generate_once", mock_reply) if smoke else nullcontext()
            with context:
                await shared.run_slot(path, slot, form, source, baseline, client)
            record, reply = checked_record(path, slot, form, source, baseline)
            records.append(record)
            last = record["started_at"]
            if not smoke:
                spent += shared.estimated_attempt_cost(reply)
            error = record["provider_error"] or {}
            status = error.get("status_code")
            if status in (429, 503):
                cooldown = max(cooldown, record["finished_at"] + max(shared.COOLDOWN, error.get("retry_after_seconds", 0)))
            if fresh:
                print(f'[{pos}/{len(slots)}] {slot["block"]} {slot["arm"]} call {slot["call"]}: {form}, {record["status"]} | ${spent:.4f}', flush=True)
                if status in (401, 403) or error.get("quota_exhausted") or error.get("daily_quota"):
                    raise ValueError("Provider access or quota error. Reserved slot and progress saved.")
    if len(arms) != len(protocol["tie_orders"]) * 2 or any(len(rows) != protocol["calls_per_arm"] for rows in arms.values()):
        raise ValueError("Incomplete paired arms")
    finish(output, arms, protocol)
    save(output / "completed.json", dict(completed_utc=shared.utc_now(), attempts=len(slots), winners=len(arms),
                                        estimated_usd=str(spent)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("historical-audit", "prepare", "smoke", "run", "status", "analyze"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, default=HISTORICAL)
    parser.add_argument("--api-key-file", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "historical-audit":
            print(json.dumps(historical_probe_audit(args.baseline), indent=2))
            return
        if args.output is None:
            parser.error("--output is required")
        output = destination(args.output)
        with lock(output):
            if args.action == "prepare":
                print(json.dumps(prepare(output, args.baseline), indent=2))
                return
            if args.action == "smoke" and not (output / "protocol.json").exists():
                prepare(output, args.baseline, smoke=True)
            protocol, slots, _, _ = load(output)
            if args.action == "status":
                count = sum(1 for _ in output.glob("attempts/*/record.json"))
                print(f"{count}/{len(slots)} committed; complete={(output/'completed.json').exists()}")
                return
            if args.action in ("smoke", "run"):
                if (args.action == "smoke") != (protocol["profile"] == "offline-smoke"):
                    raise ValueError("Choose the runner matching the prepared profile")
                asyncio.run(execute(output, args.api_key_file))
            from .analysis import analyze
            analyze(output)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
