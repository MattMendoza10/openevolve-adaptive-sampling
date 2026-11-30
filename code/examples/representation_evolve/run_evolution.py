"""Run the frozen Experiment 4 protocol with OpenEvolve and a request journal."""

import argparse
import fcntl
import math
import os
import random
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import AsyncOpenAI

from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.process_parallel import (EVOLUTION_MODE_FULL_REWRITE, MutationContext,
                                         _run_iteration, _run_worker_async)
from openevolve.prompt.sampler import PromptSampler

from . import evolution_evaluator, evolution_variants, run_selection as shared
from .evaluate import EQUIVALENCE_LANDSCAPES, PRNG_SEEDS, QUERY_LIMIT, SEARCH_LANDSCAPE
from .run_pilot import (GEMINI_ENDPOINT, MINIMIZE_PROMPT, MODEL, PARENT_FIXTURES, credential,
                       digest, read, save)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ("standard", "random", "adaptive")
SEEDS = (1901, 1902, 1903)
CALLS = 40
COEFFICIENT = .02
CUTOFF = Decimal("4")
BASE_REVISION = "4c0fa22bf285edef43484b2fa470d095757e1110"
MAX_INPUT_BYTES = 24000
MOCK_WIDTHS = (1.75, 1.7, 1.65, 1.6)


def configuration():
    config = Config()
    config.language = "python"
    config.diff_based_evolution = False
    config.evaluator.cascade_evaluation = False
    config.evaluator.max_retries = 0
    config.evaluator.timeout = 10
    config.evaluator.parallel_evaluations = 1
    config.database.num_islands = 1
    config.database.population_size = 50
    config.database.archive_size = 20
    config.database.random_seed = None
    config.database.embedding_model = None
    config.prompt.system_message = MINIMIZE_PROMPT
    config.prompt.include_artifacts = False
    config.prompt.num_top_programs = 1
    config.prompt.num_diverse_programs = 1
    config.max_code_length = 12000
    return config


def fingerprints():
    paths = sorted(HERE.glob("*.py"))
    paths += [ROOT / p for p in (
        "openevolve/process_parallel.py", "openevolve/config.py", "openevolve/database.py",
        "openevolve/evaluator.py", "openevolve/prompt/sampler.py", "openevolve/prompt/templates.py",
    )]
    return {str(p.relative_to(ROOT)): digest(p.read_text()) for p in paths
            if not p.name.startswith("test_")}


def schedule(smoke):
    arms = [(seed, arm) for seed in (SEEDS[:1] if smoke else SEEDS) for arm in ARMS]
    order = random.Random("representation-evolve/experiment-4/interleave/v1")
    slots = []
    for call in range(1, (4 if smoke else CALLS) + 1):
        order.shuffle(arms)
        for seed, arm in arms:
            slots.append({"position": len(slots) + 1, "seed": seed, "arm": arm, "call": call})
    return slots


def protect(output):
    base = ROOT / "results" / "representation-evolve"
    originals = ("stage1-pilot", "stage1-poster-figures", "stage2-selection", "stage2-review",
                 "stage3-adaptive")
    if any(output.resolve().is_relative_to((base / name).resolve()) for name in originals):
        raise ValueError("Choose an output directory outside the original research artifacts")


def prepare(output, smoke):
    if (output / "protocol.json").exists() or any((output / "attempts").glob("*")):
        raise ValueError("Protocol already exists. Use run to continue it.")
    statuses = {}
    sources = {}
    for fixture in sorted(PARENT_FIXTURES.glob("*.py")):
        source = fixture.read_text()
        if digest(source) != read(PARENT_FIXTURES / "manifest.json")[fixture.stem]["sha256"]:
            raise ValueError(f"Archived source changed: {fixture.name}")
        statuses[fixture.stem], eligible = evolution_variants.verified(
            source, output / f"representations-v{evolution_variants.VERSION}")
        if len(eligible) == 3:
            sources[fixture.stem] = source
    if not sources:
        raise ValueError("No starting fixture passed with all three representations")
    start = min(sources)
    (output / "starting.py").write_text(sources[start])
    save(output / "archived-applicability.json", statuses)
    plan = schedule(smoke)
    save(output / "schedule.json", plan)
    protocol = {
        "open_evolve_base_revision": BASE_REVISION,
        "experiment": 4, "profile": "offline-mock" if smoke else "full",
        "frozen_utc": shared.utc_now(), "starting_parent": start,
        "starting_rule": "Lexicographically first archived ID with three verified representations",
        "starting_sha256": digest(sources[start]), "schedule_sha256": digest((output / "schedule.json").read_text()),
        "implementation_sha256": fingerprints(), "transform_version": evolution_variants.VERSION,
        "arms": list(ARMS), "slots": len(plan), "calls_per_run": 4 if smoke else CALLS,
        "seeds": sorted({s["seed"] for s in plan}), "python": sys.version.split()[0], "pythonhashseed": "0",
        "model": MODEL, "temperature": shared.TEMPERATURE, "max_tokens": shared.MAX_TOKENS,
        "max_prompt_bytes": MAX_INPUT_BYTES, "endpoint": GEMINI_ENDPOINT,
        "evaluator": {"search_landscape_seed": SEARCH_LANDSCAPE,
                      "verification_landscape_seeds": list(EQUIVALENCE_LANDSCAPES),
                      "heldout_landscape_seeds": list(evolution_evaluator.RESERVED),
                      "solver_seeds": list(PRNG_SEEDS), "query_limit": QUERY_LIMIT},
        "openevolve": {"one_outstanding_per_run": True, "full_rewrites": True,
                       "database": asdict(configuration().database), "prompt": asdict(configuration().prompt),
                       "evaluator": asdict(configuration().evaluator)},
        "ucb_c": COEFFICIENT, "primary_comparison": "adaptive minus random on held-out fitness",
        "reward": "positive search fitness gain over the archived parent; forced original excluded",
        "provider_policy": "Zero retries; pause on auth/quota, cool down on 429/503; consume unconfirmed slots",
        "analysis": "Report all paired seed differences and their arithmetic mean; exploratory",
        "heldout_provenance": "6201 and 6202 are disjoint from archived development, search, and prior holdout seeds",
        "default_estimated_cutoff_usd": str(CUTOFF),
        "pricing_usd_per_million": [shared.INPUT_USD, shared.OUTPUT_USD],
    }
    save(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(digest((output / "protocol.json").read_text()) + "\n")
    return protocol


def load(output):
    path = output / "protocol.json"
    protocol = read(path)
    if (digest(path.read_text()) != (output / "protocol.sha256").read_text().strip()
            or protocol["implementation_sha256"] != fingerprints()):
        raise ValueError("Frozen Experiment 4 protocol or implementation changed")
    plan = read(output / "schedule.json")
    source = (output / "starting.py").read_text()
    if (digest(source) != protocol["starting_sha256"]
            or digest((output / "schedule.json").read_text()) != protocol["schedule_sha256"]
            or plan != schedule(protocol["profile"] == "offline-mock")):
        raise ValueError("Starting source or schedule changed")
    return protocol, plan, source


def select(arm, available, outcomes, seed, call):
    options = sorted(available)
    if len(options) == 1:
        return options[0], {}
    rng = random.Random(f"{seed}/{call}/representations")
    rng.shuffle(options)
    if arm == "random":
        return options[0], {}
    counts = {v: [r["gain"] for r in outcomes if not r["forced"] and r["representation"] == v]
              for v in available}
    unseen = next((v for v in options if not counts[v]), None)
    if unseen is not None:
        return unseen, {}
    total = sum(not r["forced"] for r in outcomes)
    scores = {v: sum(counts[v]) / len(counts[v])
              + COEFFICIENT * math.sqrt(math.log(total) / len(counts[v])) for v in options}
    return max(options, key=scores.get), scores


@contextmanager
def lock(output):
    protect(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class BoundedSampler(PromptSampler):
    def build_prompt(self, **kwargs):
        state = random.getstate()
        prompt = super().build_prompt(**kwargs)
        if sum(len(text.encode()) for text in prompt.values()) <= MAX_INPUT_BYTES:
            return prompt
        random.setstate(state)
        for name in ("previous_programs", "top_programs", "inspirations"):
            kwargs[name] = []
        return super().build_prompt(**kwargs)


def database_summary(database):
    return {"best_id": database.best_program_id,
            "coverage_cells": len(database.island_feature_maps[0]),
            "cells": dict(database.island_feature_maps[0]),
            "archive": sorted(database.archive),
            "retained": sorted(database.programs),
            "best_search": database.programs[database.best_program_id].metrics["combined_score"]}


def commit(database, slot, record):
    random.seed(f"{slot['seed']}/{slot['call']}/admission")
    child = record["child"]
    admitted = False
    if child and record["status"] == "valid":
        admitted = database.add(Program.from_dict(child), iteration=slot["call"], target_island=0) is not None
    database.increment_island_generation(0)
    return {"admitted": admitted, **database_summary(database)}


def mock_reply(source, slot):
    # Known deterministic source edits exercise the real evaluator and archive.
    replacement = {1: "1.75", 2: "1.7", 3: "1.65", 4: "1.6"}[slot["call"]]
    code = source
    for width in ("1.8", *MOCK_WIDTHS):
        if f" * {width}\n" in code:
            code = code.replace(f" * {width}\n", f" * {replacement}\n")
            break
    code += f"\n# Offline trial {slot['call']}\n"
    return {"text": f"```python\n{code}\n```", "usage": None,
            "finished_at": time.time(), "seconds": 0.0}


class Pause(RuntimeError):
    pass


def execute(output, key_file, cutoff, stop_after=None):
    protocol, plan, initial = load(output)
    smoke = protocol["profile"] == "offline-mock"
    completed = output / "completed.json"
    if completed.exists():
        return read(completed)
    config = configuration()
    sampler = BoundedSampler(config.prompt)
    evaluator = Evaluator(config.evaluator, str(HERE / "evolution_evaluator.py"))
    seed_metrics = _run_worker_async(evaluator.evaluate_program(initial, "initial"))
    if "combined_score" not in seed_metrics:
        raise ValueError("The starting solver failed the OpenEvolve evaluator")
    initial_trace = evaluator.get_pending_artifacts("initial") or {}
    if not (output / "starting-search.json").exists():
        save(output / "starting-search.json", initial_trace)
    runs, histories = {}, {}
    for slot in plan:
        block = (slot["seed"], slot["arm"])
        if block not in runs:
            runs[block] = ProgramDatabase(config.database)
            histories[block] = []
            runs[block].add(Program(id="initial", code=initial, language="python",
                                    metrics=seed_metrics, timestamp=0), target_island=0)
    spent = Decimal(0)
    cooldown_until = 0
    for slot in plan:
        folder = output / "attempts" / f"{slot['position']:04}"
        request_path, response_path, record_path = (folder / f"{kind}.json" for kind in ("request", "response", "record"))
        block = (slot["seed"], slot["arm"])
        database = runs[block]
        outcomes = histories[block]
        if not record_path.exists() and stop_after is not None and slot["position"] > stop_after:
            return
        # Inspiration sampling updates feature statistics and diversity caches.
        # Replaying the real draw is part of rebuilding a committed population.
        random.seed(f"{slot['seed']}/{slot['call']}/sample")
        parent, inspirations = database.sample_from_island(0, num_inspirations=config.prompt.num_diverse_programs)
        if record_path.exists():
            record = read(record_path)
            if (record["slot"] != slot or record["parent_id"] != parent.id
                    or record["parent_sha256"] != digest(parent.code)
                    or not request_path.is_file() or not response_path.is_file()
                    or record["request_sha256"] != digest(request_path.read_text())
                    or record["response_sha256"] != digest(response_path.read_text())
                    or commit(database, slot, record) != record["population"]):
                raise ValueError(f"Journal failed verification at slot {slot['position']}")
            outcomes.append(record)
            spent += Decimal(record["estimated_usd"])
            cooldown_until = max(cooldown_until, record.get("cooldown_until", 0))
            continue
        eligibility, sources = evolution_variants.verified(
            parent.code, output / f"representations-v{evolution_variants.VERSION}",
            original_only=slot["arm"] == "standard")
        variant, scores = select(slot["arm"], sources, outcomes, slot["seed"], slot["call"])
        source = sources[variant]
        other = {p.id: p.to_dict() for p in database.programs.values()}
        snapshot = {"programs": other, "islands": [sorted(database.islands[0] - {parent.id})],
                    "current_island": 0, "sampling_island": 0, "artifacts": {},
                    "feature_dimensions": config.database.feature_dimensions}
        decision = {"slot": slot, "parent_id": parent.id, "parent_generation": parent.generation,
                    "parent_fitness": parent.metrics["combined_score"], "parent_sha256": digest(parent.code),
                    "source_sha256": digest(source), "representation": variant, "eligibility": eligibility,
                    "scores": scores, "forced": len(sources) == 1}
        reply = {}
        deferred = []

        def generate(prompt):
            parameters = {"model": MODEL, "temperature": protocol["temperature"],
                          "max_tokens": protocol["max_tokens"],
                          "messages": [{"role": role, "content": prompt[role]}
                                       for role in ("system", "user")]}
            size = sum(len(msg["content"].encode()) for msg in parameters["messages"])
            if size > MAX_INPUT_BYTES:
                deferred.append(f"Prompt exceeds frozen byte limit at slot {slot['position']}")
                return None, None
            reserve = (Decimal(size + 128) * Decimal(str(shared.INPUT_USD))
                       + Decimal(protocol["max_tokens"]) * Decimal(str(shared.OUTPUT_USD))) / 1_000_000
            reserved = {**decision, "parameters": parameters, "prompt_bytes": size,
                        "reserve_usd": str(reserve), "started_at": time.time()}
            if request_path.exists():
                saved = read(request_path)
                if any(saved[k] != v for k, v in reserved.items() if k != "started_at"):
                    deferred.append(f"Request replay mismatch at slot {slot['position']}")
                    return None, None
                returned = read(response_path) if response_path.exists() else {
                    "provider_error": {"type": "UnconfirmedRequest"}, "finished_at": time.time(), "seconds": 0}
            else:
                if not smoke and spent + reserve > cutoff:
                    deferred.append(f"Estimated spending cutoff reached at ${spent:.4f}")
                    return None, None
                key = None if smoke else credential(key_file)
                if not smoke:
                    time.sleep(max(0, cooldown_until - time.time()))
                reserved["started_at"] = time.time()
                save(request_path, reserved)
                if smoke:
                    returned = mock_reply(source, slot)
                else:
                    async def send():
                        async with AsyncOpenAI(api_key=key, base_url=GEMINI_ENDPOINT,
                                               max_retries=0, timeout=shared.API_TIMEOUT) as client:
                            return await shared.generate_once(client, parameters)
                    returned = _run_worker_async(send())
            if not response_path.exists():
                save(response_path, returned)
            reply.update(returned)
            return returned.get("text"), (returned.get("usage") or {}) | {
                "finish_reason": returned.get("finish_reason")}

        child_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"representation-evolve-4/{slot['position']}"))
        random.seed(f"{slot['seed']}/{slot['call']}/prompt")
        result = _run_iteration(slot["call"], snapshot, parent.id,
                                [p.id for p in inspirations if p.id != parent.id],
                                EVOLUTION_MODE_FULL_REWRITE, mutation=MutationContext(
                                    config, sampler, evaluator, generate, child_id, MODEL, source))
        if deferred:
            raise Pause(deferred[0])
        if not response_path.is_file() or not reply:
            raise ValueError(result.error or "No response was journaled")
        error = reply.get("provider_error")
        if error and error.get("status_code") in (429, 503):
            cooldown_until = max(cooldown_until, reply["finished_at"] + max(
                shared.COOLDOWN, error.get("retry_after_seconds", 0)))
        child = result.child_program_dict
        if child is not None:
            child["timestamp"] = slot["position"]
        score = (child or {}).get("metrics", {}).get("combined_score")
        if child and len(child["code"].encode()) > config.max_code_length:
            score = None
        if smoke:
            cost = Decimal(0)
        elif reply.get("usage") is None:
            cost = Decimal(read(request_path)["reserve_usd"])
        else:
            cost = shared.estimated_attempt_cost(reply)
        record = {**decision, "child": child, "status": "provider_error" if error else (
            "valid" if score is not None else "invalid"),
            "gain": max(0, score - parent.metrics["combined_score"]) if score is not None else 0,
            "estimated_usd": str(cost), "worker_error": result.error, "provider_error": error,
            "cooldown_until": cooldown_until, "search_trace": (result.artifacts or {}).get("search_trace"),
            "request_sha256": digest(request_path.read_text()),
            "response_sha256": digest(response_path.read_text())}
        record["population"] = commit(database, slot, record)
        save(record_path, record)
        outcomes.append(record)
        spent += cost
        print(f"[{slot['position']}/{len(plan)}] {block} {variant} {record['status']} "
              f"generation={parent.generation} estimated=${spent:.4f}", flush=True)
        if error and (error.get("status_code") in (401, 403) or error.get("quota_exhausted")):
            raise Pause(f"Gemini access or quota stop after slot {slot['position']}")
    return finish(output, plan, runs, spent)


def finish(output, plan, runs, spent):
    winners = {}
    for (seed, arm), database in runs.items():
        winner = database.programs[database.best_program_id]
        winners[f"{seed}-{arm}"] = {"seed": seed, "arm": arm, "id": winner.id,
                                  "sha256": digest(winner.code), "source": winner.code,
                                  "generation": winner.generation,
                                  "search_fitness": winner.metrics["combined_score"]}
    path = output / "locked-winners.json"
    if path.exists():
        if read(path)["winners"] != winners:
            raise ValueError("Locked search winners changed during resume")
    else:
        save(path, {"locked_utc": shared.utc_now(), "winners": winners})
    for name, value in winners.items():
        result_path = output / "heldout" / f"{name}.json"
        if not result_path.exists():
            save(result_path, evolution_evaluator.holdout(value["source"]))
    result = {"completed_utc": shared.utc_now(), "attempts": len(plan), "winners": len(winners),
              "estimated_usd": str(spent)}
    save(output / "completed.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "smoke", "status", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--spend-cutoff-usd", type=shared.spend_cutoff, default=CUTOFF)
    args = parser.parse_args()
    try:
        if args.action == "status":
            done = len(list(args.output.glob("attempts/*/record.json")))
            print(f"{done}/{read(args.output / 'protocol.json')['slots']} slots committed")
            return
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise ValueError("Run with PYTHONHASHSEED=0 for stable archive ordering")
        with lock(args.output):
            if args.action in {"prepare", "smoke"} and not (args.output / "protocol.json").exists():
                prepare(args.output, args.action == "smoke")
            if args.action == "prepare":
                protocol = read(args.output / "protocol.json")
                print(f"Frozen {protocol['profile']} protocol. {protocol['slots']} slots. Starting solver {protocol['starting_parent']}.")
                return
            if args.action != "analyze":
                protocol = read(args.output / "protocol.json")
                if args.action == "smoke" and protocol["profile"] != "offline-mock":
                    raise ValueError("Smoke requires an offline-mock output directory")
                execute(args.output, args.api_key_file, args.spend_cutoff_usd)
            from .analyze_evolution import analyze
            destination = args.analysis_output or args.output / "analysis"
            protect(destination)
            if destination.exists():
                if args.action == "analyze":
                    raise ValueError("Use a new analysis output directory")
                if not (destination / "completion-audit.json").is_file():
                    raise ValueError("Existing analysis directory is incomplete. Set --analysis-output to a new path.")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".stage4-analysis-", dir=destination.parent) as scratch:
                    fresh = Path(scratch) / "analysis"
                    analyze(args.output, fresh)
                    fresh.rename(destination)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
