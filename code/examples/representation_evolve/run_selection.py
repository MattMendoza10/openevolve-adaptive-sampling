"""Freeze and execute the isolated fixed-budget Stage 2 experiment."""

import argparse
import ast
import asyncio
import fcntl
import hashlib
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from .evaluate import EQUIVALENCE_LANDSCAPES, HELD_OUT_LANDSCAPES, PRNG_SEEDS, QUERY_LIMIT, SEARCH_LANDSCAPE
from .run_pilot import (
    GEMINI_ENDPOINT, MODEL, PARENT_FIXTURES, TIMEOUT, credential, digest, equivalence, grade, prepare, read, request, save,
)
from .variants import GRID_BINDINGS, VARIANTS

ARMS = ("original-only", "modular-only", "random", "ers")
CALLS, REPETITIONS, PROBES_PER_VARIANT = 30, 3, 3
PROBES = PROBES_PER_VARIANT * len(VARIANTS)
SEED = 261128
TEMPERATURE, MAX_TOKENS, API_TIMEOUT = 0.7, 4096, 60
COOLDOWN = 60
INPUT_USD, OUTPUT_USD = 0.30, 2.50
PLANNED = len(GRID_BINDINGS) * len(ARMS) * REPETITIONS * CALLS
DEFAULT_SPEND_CUTOFF_USD = Decimal("10")
# Rounded up from the largest observed fixed prompt and the configured output limit.
ATTEMPT_RESERVE_USD = Decimal("0.0106")
MIN_CALL_INTERVAL = 60 / (0.9 * min(4000, 4_000_000 / 1145))
QUOTA_STOP_POLICY = "Pause on provider-reported daily, billing or exhausted quota; no calendar-day stop"
HERE = Path(__file__).resolve().parent


def overnight_operations():
    return {
        "verified_model_limits": {"requests_per_minute": 4000, "input_tokens_per_minute": 4_000_000,
                                  "requests_per_day": 150_000},
        "limits_source": "Operator verified Tier 1 AI Studio limits",
        "mandatory_manual_quota_check": False,
        "minimum_spacing_seconds": MIN_CALL_INTERVAL,
        "default_estimated_spending_cutoff_usd": str(DEFAULT_SPEND_CUTOFF_USD),
        "estimated_attempt_reserve_usd": str(ATTEMPT_RESERVE_USD),
        "spending_accounting": "Cumulative journal usage at list rates; reserve on missing usage",
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def block_id(parent, repetition, arm):
    return f"{parent}__r{repetition}__{arm}"


def build_schedule():
    blocks = list(itertools.product(GRID_BINDINGS, range(1, REPETITIONS + 1), ARMS))
    choices = {}
    ties = {}
    for parent, repetition, arm in blocks:
        block = block_id(parent, repetition, arm)
        rng = random.Random(f"{SEED}/{block}/allocation")
        if arm == "random":
            choices[block] = [rng.choice(VARIANTS) for _ in range(CALLS)]
        elif arm == "ers":
            choices[block] = list(VARIANTS) * PROBES_PER_VARIANT
            rng.shuffle(choices[block])
            ties[block] = rng.sample(VARIANTS, len(VARIANTS))
        else:
            choices[block] = [arm.removesuffix("-only")] * CALLS
    order = random.Random(f"{SEED}/interleave")
    schedule = []
    for call in range(1, CALLS + 1):
        order.shuffle(blocks)
        for parent, repetition, arm in blocks:
            block = block_id(parent, repetition, arm)
            allocated = choices[block][call - 1] if call <= len(choices[block]) else None
            schedule.append({
                "position": len(schedule) + 1, "block": block, "parent": parent, "repetition": repetition,
                "arm": arm, "call": call, "planned_representation": allocated,
                "phase": ("probe" if call <= PROBES else "followup") if arm == "ers" else "baseline",
            })
    return schedule, ties


def select_representation(records, tie_order):
    by_variant = Counter()
    sums = Counter()
    for record in records:
        variant = record["representation"]
        by_variant[variant] += 1
        sums[variant] += record["positive_gain"] or 0
    if by_variant != Counter(dict.fromkeys(VARIANTS, PROBES_PER_VARIANT)):
        raise ValueError("ERS requires three recorded attempts per representation")
    means = {variant: sums[variant] / PROBES_PER_VARIANT for variant in VARIANTS}
    selected = max(tie_order, key=means.__getitem__)
    return selected, means


def winner(records):
    # Input is in call order. On equal fitness max keeps the first candidate.
    return max((r for r in records if r["status"] == "valid"),
               key=lambda r: r["offspring_fitness"], default=None)


def check_provenance(stage1):
    baseline = read(stage1 / "manifest.json")
    settings = baseline["settings"]
    fixture = read(PARENT_FIXTURES / "manifest.json")
    archived = HERE.parents[1] / "course-repository/code/examples/adaptive_sampling/tasks.py"
    tree = ast.parse(archived.read_text())
    past_seeds = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "CASES" for t in n.targets))
    used = set(past_seeds.values()) | set(EQUIVALENCE_LANDSCAPES) | {SEARCH_LANDSCAPE}
    if set(HELD_OUT_LANDSCAPES) & used:
        raise ValueError("Held-out seeds overlap development, Stage 1 or equivalence cases")
    if (
        tuple(settings["reserved_held_out_landscapes"]) != HELD_OUT_LANDSCAPES
        or settings["search_landscape"] != SEARCH_LANDSCAPE
        or tuple(settings["equivalence_landscapes"]) != EQUIVALENCE_LANDSCAPES
        or settings["prompt_sha256"] != digest(json.dumps(request("")))
        or settings["model"] != MODEL or settings["temperature"] != TEMPERATURE
        or settings["max_tokens"] != MAX_TOKENS
    ):
        raise ValueError("Stage 2 settings differ from the approved Stage 1 settings")
    traces = [read(p) for p in (stage1 / "trials").glob("*/record.json")]
    if len(traces) != 180:
        raise ValueError("Expected all 180 archived Stage 1 trial records")
    for trace in traces:
        if trace["landscape_seed"] != SEARCH_LANDSCAPE:
            raise ValueError("Unexpected Stage 1 landscape seed")
        for case in (trace["evaluation"] or {}).get("cases", []):
            if case["landscape"].split("/")[0] != str(SEARCH_LANDSCAPE):
                raise ValueError("Unexpected Stage 1 landscape in trace")
    for parent, metadata in fixture.items():
        path = HERE.parents[1] / metadata["source"]
        archived_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if archived_hash != metadata["sha256"] or archived_hash != baseline["parents"][parent]["sha256"]:
            raise ValueError(f"Archived parent differs from frozen fixture: {parent}")
    return baseline, {
        "archived_task_case_seeds": past_seeds, "representation_equivalence_seeds": EQUIVALENCE_LANDSCAPES,
        "stage1_search_seed": SEARCH_LANDSCAPE, "stage1_records_checked": len(traces),
        "reserved_seeds": HELD_OUT_LANDSCAPES, "scope": "Repository history, saved manifests and recorded traces",
    }


def implementation_hashes():
    return {name: digest((HERE / name).read_text()) for name in (
        "run_selection.py", "selection_holdout.py", "run_pilot.py", "evaluate.py", "variants.py",
        "analyze_selection.py", "plot_selection.py", "analyze.py", "analyze_full_pilot.py", "plot_stage1_poster.py",
    )}


def freeze(output, stage1):
    if (output / "protocol.json").exists():
        raise ValueError("The protocol is already frozen. Use the existing output or choose a new path.")
    baseline, provenance = check_provenance(stage1)
    parents = prepare(output)
    expected = set(GRID_BINDINGS)
    if set(parents) != expected:
        raise ValueError("Six specified parents are required")
    verified = {}
    for parent, item in parents.items():
        if not item.get("eligible") or set(item["variants"]) != set(VARIANTS):
            raise ValueError(f"Ineligible parent: {parent}")
        verified[parent] = {}
        for variant, setting in item["variants"].items():
            checked = setting["equivalence"]
            reference = baseline["parents"][parent]["variants"][variant]
            if (
                not checked["passed"] or checked["cases"] != 36
                or not reference["equivalence"]["passed"]
                or setting["sha256"] != reference["sha256"]
            ):
                raise ValueError(f"Source or equivalence mismatch for {parent}/{variant}")
            current_trace = read(output / "parents" / parent / f"{variant}.equivalence.json")["evaluation"]
            archived_trace = read(stage1 / "parents" / parent / f"{variant}.equivalence.json")["evaluation"]
            if not equivalence(archived_trace, current_trace)["passed"]:
                raise ValueError(f"Replayed equivalence fixture differs from Stage 1: {parent}/{variant}")
            verified[parent][variant] = setting["sha256"]
    schedule, ties = build_schedule()
    assert len(schedule) == PLANNED
    save(output / "parents.json", parents)
    save(output / "schedule.json", schedule)
    protocol = {
        "frozen_utc": utc_now(), "primary": "ERS minus modular-only on locked held-out fitness",
        "additional_comparisons": ["original-only", "random"],
        "unit_of_uncertainty": "parent; average matched repetitions before resampling",
        "calls_per_block": CALLS, "repetitions": REPETITIONS, "arms": ARMS, "total_attempts": PLANNED,
        "probes_per_representation": PROBES_PER_VARIANT, "ers_followup_attempts": CALLS - PROBES,
        "scheduler_seed": SEED, "ers_tie_order_by_block": ties,
        "probe_metric": "Mean positive gain per attempt; invalid and provider failures contribute zero",
        "winner": "Maximum valid search score; earliest attempt breaks ties; probes eligible",
        "heldout_invalid_or_missing": 0, "heldout_count": 16, "heldout_solver_seed": PRNG_SEEDS[0],
        "heldout_scoring": "Average all 16 objective values before applying the fixed fitness transform",
        "provider_policy": {
            "automatic_retries": 0, "replacement_attempts": 0, "timeout_seconds": API_TIMEOUT,
            "429_and_503_global_cooldown_minimum_seconds": COOLDOWN,
            "respect_longer_retry_after": True, "stop_status": [401, 403],
            "unconfirmed_journaled_attempt": "Count once as provider failure and continue",
            "quota_exhaustion": QUOTA_STOP_POLICY,
        },
        "model": MODEL, "endpoint": GEMINI_ENDPOINT, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
        "model_seed": None, "query_budget": QUERY_LIMIT, "timeout_per_eight_landscapes": TIMEOUT,
        "prompt_sha256": digest(json.dumps(request(""))), "parent_variant_sha256": verified,
        "schedule_sha256": digest((output / "schedule.json").read_text()),
        "parents_sha256": digest((output / "parents.json").read_text()),
        "provenance": provenance, "implementation_sha256": implementation_hashes(),
        "stage1_manifest_sha256": digest((stage1 / "manifest.json").read_text()),
        "standard_list_price_usd_per_million": {"input": INPUT_USD, "output": OUTPUT_USD},
        "overnight_operations": overnight_operations(),
    }
    save(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(digest((output / "protocol.json").read_text()) + "\n")
    print(f"Frozen protocol. Verified 18 variants with 36 checks each; {PLANNED} scheduled attempts.")


def validate_state(output):
    source = (output / "protocol.json").read_text()
    if (output / "protocol.sha256").read_text().strip() != digest(source):
        raise ValueError("Frozen protocol changed")
    protocol = json.loads(source)
    if protocol["implementation_sha256"] != implementation_hashes():
        raise ValueError("Frozen implementation hashes differ")
    for name in ("schedule", "parents"):
        if protocol[f"{name}_sha256"] != digest((output / f"{name}.json").read_text()):
            raise ValueError(f"Frozen {name} changed")
    sources = {}
    for parent, variants in protocol["parent_variant_sha256"].items():
        for variant, expected in variants.items():
            source = (output / "parents" / parent / f"{variant}.py").read_text()
            if digest(source) != expected:
                raise ValueError(f"Prepared source changed: {parent}/{variant}")
            sources[parent, variant] = source
    return protocol, sources


def spend_cutoff(value):
    try:
        cutoff = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("Use a positive dollar amount for the estimated cutoff") from exc
    if not cutoff.is_finite() or cutoff <= 0:
        raise argparse.ArgumentTypeError("Use a positive dollar amount for the estimated cutoff")
    return cutoff


def estimated_attempt_cost(response):
    usage = response.get("usage") or {}
    inputs, outputs, total = (usage.get(key) for key in (
        "prompt_tokens", "completion_tokens", "total_tokens"
    ))
    if any(type(v) is not int or v < 0 for v in (inputs, outputs, total)):
        return ATTEMPT_RESERVE_USD
    # Price any unattributed reported tokens at the more expensive output rate.
    outputs += max(0, total - inputs - outputs)
    return (inputs * Decimal(str(INPUT_USD)) + outputs * Decimal(str(OUTPUT_USD))) / 1_000_000


def quota_exhausted(status, detail):
    if status != 429:
        return False
    detail = detail.lower()
    if any(term in detail for term in (
        "perday", "per_day", "per day", "daily", "monthly", "permonth",
        "insufficient_quota", "spend cap", "billing limit",
        "balance depleted", "limit: 0", "limit is zero",
    )):
        return True
    rolling = any(term in detail for term in (
        "perminute", "per_minute", "per minute", "rpm", "tpm", "rate limit",
    ))
    return "quota exhausted" in detail and not rolling


def retry_after(headers):
    value = headers.get("retry-after") if headers else None
    if not value:
        return 0
    try:
        result = float(value)
    except ValueError:
        try:
            result = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return 0
    return result if math.isfinite(result) and result > 0 else 0


async def generate_once(client, parameters):
    started = time.perf_counter()
    try:
        response = await client.chat.completions.create(**parameters)
        choice = response.choices[0] if response.choices else None
        result = {
            "raw_response": response.model_dump(mode="json"),
            "text": choice.message.content if choice else None,
            "finish_reason": choice.finish_reason if choice else None,
            "usage": response.usage.model_dump(mode="json") if response.usage else None,
        }
    except (APIStatusError, APIConnectionError) as exc:
        status = getattr(exc, "status_code", None)
        headers = getattr(getattr(exc, "response", None), "headers", None)
        # Preserve the sanitized provider detail used to classify the stop.
        detail = str(getattr(exc, "body", ""))
        detail = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[redacted]", detail)
        result = {"provider_error": {
            "type": type(exc).__name__, "status_code": status, "request_id": getattr(exc, "request_id", None),
            "retry_after_seconds": retry_after(headers), "quota_exhausted": quota_exhausted(status, detail), "response_detail": detail[:6000],
        }}
    result.update(seconds=time.perf_counter() - started, finished_at=time.time())
    return result


async def run_slot(path, slot, variant, source, baseline, client):
    parameters = {"model": MODEL, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "messages": request(source)}
    intent, response, result = (path / f"{name}.json" for name in ("request", "response", "record"))
    if intent.exists():
        journal = read(intent)
        if journal["parameters"] != parameters or journal["slot"] != slot or journal["representation"] != variant:
            raise ValueError(f"Request journal changed: {path}")
    else:
        if response.exists() or result.exists():
            raise ValueError(f"Missing request journal: {path}")
        journal = {"slot": slot, "representation": variant, "parameters": parameters, "started_at": time.time()}
        save(intent, journal)
        reply = await generate_once(client, parameters)
        save(response, reply)
    if result.exists():
        return read(result)
    if not response.exists():
        save(response, {"provider_error": {"type": "UnconfirmedRequest", "status_code": None},
                        "seconds": 0, "finished_at": journal["started_at"]})
    reply = read(response)
    scored = grade(path, baseline, source, reply)
    scored.update(slot, representation=variant, source_sha256=digest(source),
                  started_at=journal["started_at"], finished_at=reply["finished_at"],
                  response_seconds=reply["seconds"], provider_error=reply.get("provider_error"),
                  positive_gain=scored["positive_gain"] or 0)
    save(result, scored)
    return scored


def holdout(source):
    batches = []
    with tempfile.TemporaryDirectory(prefix="representation-heldout-") as tmp:
        directory = Path(tmp)
        candidate = directory / "candidate.py"
        candidate.write_text(source)
        for seed in HELD_OUT_LANDSCAPES:
            try:
                completed = subprocess.run(
                    [sys.executable, "-I", "-B", str(HERE / "selection_holdout.py"), str(candidate), str(seed)],
                    cwd=directory, env={"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8"},
                    capture_output=True, timeout=TIMEOUT, check=True,
                )
                result = json.loads(completed.stdout)
            except (subprocess.SubprocessError, ValueError) as exc:
                result = {"valid": False, "error": type(exc).__name__, "cases": []}
            batches.append({"landscape_seed": seed, **result})
    valid = all(batch["valid"] and len(batch["cases"]) == 8 for batch in batches)
    values = [case["objective_value"] for batch in batches for case in batch["cases"] if "objective_value" in case]
    fitness = 1 / (1 + sum(values) / (4 * len(values))) if valid else 0
    return {"valid": valid, "fitness": fitness, "batches": batches}


def lock_and_evaluate(output, blocks):
    winners = {}
    for block, records in blocks.items():
        top = winner(records)
        selected = None
        if top is not None:
            source_path = output / "attempts" / f'{top["position"]:04d}' / "offspring.py"
            selected = {
                "source": str(source_path.relative_to(output)), "sha256": digest(source_path.read_text()),
                "search_fitness": top["offspring_fitness"], "call": top["call"],
                "phase": top["phase"], "representation": top["representation"],
            }
        winners[block] = selected
    lock = output / "locked-winners.json"
    if lock.exists() and read(lock)["winners"] != winners:
        raise ValueError("Locked winners would change")
    if not lock.exists():
        save(lock, {"locked_utc": utc_now(), "winners": winners})
    for block, chosen in winners.items():
        path = output / "heldout" / f"{block}.json"
        if path.exists():
            continue
        result = holdout((output / chosen["source"]).read_text()) if chosen else {
            "valid": False, "fitness": 0, "batches": [], "error": "No valid search winner",
        }
        save(path, result)


async def execute(output, key, cutoff=DEFAULT_SPEND_CUTOFF_USD):
    protocol, sources = validate_state(output)
    schedule = read(output / "schedule.json")
    parents = read(output / "parents.json")
    blocks = {}
    allocations = {}
    cooldown_until = last_started = 0
    estimated_spend = Decimal(0)
    context = (AsyncOpenAI(api_key=key, base_url=GEMINI_ENDPOINT, max_retries=0, timeout=API_TIMEOUT)
               if key else nullcontext())
    async with context as client:
        for slot in schedule:
            block = slot["block"]
            records = blocks.setdefault(block, [])
            variant = slot["planned_representation"]
            if variant is None:
                if block not in allocations:
                    selected, means = select_representation(records, protocol["ers_tie_order_by_block"][block])
                    decision = {"representation": selected, "probe_means": means}
                    path = output / "decisions" / f"{block}.json"
                    if path.exists() and read(path) != decision:
                        raise ValueError("Stored ERS selection differs from the frozen rule")
                    if not path.exists():
                        save(path, decision)
                    allocations[block] = selected
                variant = allocations[block]
            parent = slot["parent"]
            path = output / "attempts" / f'{slot["position"]:04d}'
            is_new = not (path / "request.json").exists()
            if is_new:
                if not key:
                    raise ValueError("A Gemini API key is required before a live request")
                if estimated_spend + ATTEMPT_RESERVE_USD > cutoff:
                    raise ValueError(
                        f"Estimated spending cutoff ${cutoff:.2f} reached. "
                        f"Estimated spend so far ${estimated_spend:.4f}; no further attempt sent."
                    )
                await asyncio.sleep(max(0, cooldown_until - time.time(),
                                        last_started + MIN_CALL_INTERVAL - time.time()))
            record = await run_slot(path, slot, variant, sources[parent, variant],
                                    parents[parent]["search_fitness"], client)
            records.append(record)
            last_started = record["started_at"]
            estimated_spend += estimated_attempt_cost(read(path / "response.json"))
            error = record["provider_error"] or {}
            status = error.get("status_code")
            if status in (429, 503):
                cooldown_until = max(cooldown_until, record["finished_at"] + max(
                    COOLDOWN, error.get("retry_after_seconds", 0)
                ))
            if is_new:
                print(f'[{slot["position"]}/{PLANNED}] {block} call {slot["call"]}: {record["status"]} | est. ${estimated_spend:.4f}', flush=True)
                if status in (401, 403) or error.get("quota_exhausted") or error.get("daily_quota"):
                    reason = "authorization failed" if status in (401, 403) else "quota exhausted"
                    raise ValueError(f"Gemini reported {reason} (HTTP {status}). Progress saved.")
    if len(blocks) != len(GRID_BINDINGS) * REPETITIONS * len(ARMS) or any(
        len(records) != CALLS for records in blocks.values()
    ):
        raise ValueError("Run did not complete the scheduled blocks")
    lock_and_evaluate(output, blocks)
    save(output / "completed.json", {"completed_utc": utc_now(), "attempts": PLANNED, "winners": len(blocks)})
    print(f"Completed {PLANNED} attempts and held-out scoring for {len(blocks)} blocks.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, default=Path("results/representation-evolve/stage1-pilot"))
    parser.add_argument("--spend-cutoff-usd", type=spend_cutoff, default=DEFAULT_SPEND_CUTOFF_USD)
    parser.add_argument("--api-key-file", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with (args.output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.mode == "prepare":
                freeze(args.output, args.stage1)
            else:
                journaled = sum(1 for _ in (args.output / "attempts").glob("*/request.json"))
                key = credential(args.api_key_file) if journaled < PLANNED else None
                asyncio.run(execute(args.output, key, args.spend_cutoff_usd))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
