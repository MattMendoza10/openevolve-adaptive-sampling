"""Experiment 5, bounded representation selection for 26-circle packing."""

import argparse
import fcntl
import json
import os
import platform
import random
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from openai import AsyncOpenAI

from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.process_parallel import (
    EVOLUTION_MODE_FULL_REWRITE, MutationContext, _run_iteration, _run_worker_async,
)
from examples.representation_evolve import run_evolution as engine, run_selection as shared
from examples.representation_evolve.run_pilot import GEMINI_ENDPOINT, MODEL, credential, digest, read, save
from . import packing, variants

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STARTER = ROOT / "examples/circle_packing/initial_program.py"
STARTER_SHA256 = "9d87e817e4039a01c79362a133f1f057f315517be98996e27cfd9d90d2189188"
ARMS = engine.ARMS
SEEDS = (2601, 2602, 2603)
CALLS = 20
CUTOFF = Decimal("2")
PROMPT = (
    "Improve this Python constructor for packing 26 disjoint circles with positive radii "
    "in a unit square. Maximize the sum of radii. Keep run_packing() with no arguments "
    "and a return value of (26 centers, 26 radii, sum of radii). The evaluator recomputes "
    "the sum and independently checks containment and pairwise non-overlap. The result "
    "must repeat under a fixed environment and seed. Only use Python's standard library, "
    "NumPy and SciPy. Do not read external data, use other programs, or access the network. "
    "The entire constructor must finish in 15 seconds on one CPU thread."
)


def configuration():
    cfg = engine.configuration()
    cfg.evaluator.timeout = packing.TIMEOUT * 2 + 8
    cfg.prompt.system_message = PROMPT
    return cfg


def environment():
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "system": platform.system(),
            "machine": platform.machine(), "parent_hashseed": "0"}


def fingerprints():
    inherited = engine.fingerprints()
    new = {str(p.relative_to(ROOT)): digest(p.read_text()) for p in HERE.glob("*.py")
           if not p.name.startswith("test_")}
    return inherited | new


def schedule(smoke):
    blocks = [(seed, arm) for seed in (SEEDS[:1] if smoke else SEEDS) for arm in ARMS]
    order = random.Random("representation-evolve/experiment-5/interleave/v1")
    slots = []
    for call in range(1, (4 if smoke else CALLS)+1):
        order.shuffle(blocks)
        for seed, arm in blocks:
            slots.append({"position": len(slots)+1, "seed": seed, "arm": arm, "call": call})
    return slots


def protect(path):
    path = path.resolve()
    for base in (ROOT / "results/representation-evolve", ROOT / "course-repository"):
        if path.is_relative_to(base) or base.is_relative_to(path):
            raise ValueError("Choose an Experiment 5 directory outside the earlier research artifacts")


@contextmanager
def lock(output):
    protect(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(output, smoke=False):
    if any(p.name != ".lock" for p in output.iterdir()):
        raise ValueError("Prepare requires an empty Experiment 5 output directory")
    source = STARTER.read_text()
    if digest(source) != STARTER_SHA256:
        raise ValueError("The upstream starter has changed")
    (output/"starting.py").write_text(source)
    info, eligible = variants.verified(source, output/"representations", allow_uncertified_seed=True)
    if set(eligible) != {"original", "explicit", "modular"}:
        raise ValueError(f"All three starting representations must pass: {info}")
    initial = read(output/"representations"/STARTER_SHA256/"original.json")
    if (initial.get("status")!="invalid" or not initial.get("deterministic")
            or initial["layout"]["radii"].count(0)!=2):
        raise ValueError("Unexpected raw upstream starter geometry")
    save(output/"starting-certificate.json", initial)
    slots = schedule(smoke)
    save(output/"schedule.json", slots)
    cfg = configuration()
    protocol = {
        "experiment": 5, "profile": "offline-mock" if smoke else "full",
        "open_evolve_base_revision": engine.BASE_REVISION, "frozen_utc": shared.utc_now(),
        "implementation_sha256": fingerprints(), "environment": environment(),
        "starting_parent": str(STARTER.relative_to(ROOT)), "starting_sha256": STARTER_SHA256,
        "starting_certificate_sha256": digest((output/"starting-certificate.json").read_text()),
        "starting_variants_sha256": {k: digest(v) for k, v in eligible.items()},
        "schedule_sha256": digest((output/"schedule.json").read_text()), "slots": len(slots),
        "calls_per_run": max(s["call"] for s in slots), "seeds": sorted({s["seed"] for s in slots}),
        "arms": list(ARMS), "model": MODEL, "endpoint": GEMINI_ENDPOINT,
        "temperature": shared.TEMPERATURE, "max_tokens": shared.MAX_TOKENS,
        "max_prompt_bytes": engine.MAX_INPUT_BYTES, "estimated_cutoff_usd": str(CUTOFF),
        "constructor_timeout_seconds": packing.TIMEOUT, "constructor_seed": packing.SEED,
        "decimal_trim_per_radius": str(packing.TRIM), "paper_bound": str(packing.BOUND),
        "determinism": "Exact ordered numeric layouts across two fresh fixed-seed processes",
        "fitness": "Certified radius sum divided by 2.635; invalid candidates excluded",
        "starter_policy": "Unchanged deterministic upstream source has two zero radii. It seeds all populations at zero fitness; it cannot be a certified winner.",
        "no_feasible_offspring": "No certified result; score zero only for fixed-budget intention-to-treat summaries",
        "primary": "Final certified sum and paired adaptive minus random difference",
        "evaluation": "One geometric instance; no held-out set; lock best candidate before fresh certification",
        "ucb_c": engine.COEFFICIENT, "adaptive_policy": "Experiment 4 pooled UCB with forced original excluded",
        "transform_version": variants.VERSION, "one_outstanding_mutation": True,
        "full_rewrites": True, "database": asdict(cfg.database), "evaluator": asdict(cfg.evaluator),
        "prompt": asdict(cfg.prompt),
        "provider_policy": "No retries; consume unconfirmed reservations; cool down on 429/503; stop on access/quota",
        "pricing_usd_per_million": [shared.INPUT_USD, shared.OUTPUT_USD],
    }
    save(output/"protocol.json", protocol)
    (output/"protocol.sha256").write_text(digest((output/"protocol.json").read_text())+"\n")
    return protocol


def load(output):
    path=output/"protocol.json"
    req=read(path)
    if (digest(path.read_text())!=(output/"protocol.sha256").read_text().strip()
            or req["implementation_sha256"]!=fingerprints() or req["environment"]!=environment()):
        raise ValueError("Frozen Experiment 5 protocol, implementation, or runtime changed")
    slots=read(output/"schedule.json")
    start=(output/"starting.py").read_text()
    if (digest(start)!=STARTER_SHA256 or req["starting_sha256"]!=STARTER_SHA256
            or req["starting_certificate_sha256"]!=digest((output/"starting-certificate.json").read_text())
            or req["schedule_sha256"]!=digest((output/"schedule.json").read_text())
            or slots!=schedule(req["profile"]=="offline-mock")):
        raise ValueError("Frozen packing starter, certificate, or schedule changed")
    if not (output/"representations"/STARTER_SHA256/"verification.json").is_file():
        raise ValueError("Frozen starter verification is missing")
    _, verified = variants.verified(start, output/"representations", allow_uncertified_seed=True)
    if req["starting_variants_sha256"] != {k: digest(v) for k,v in verified.items()}:
        raise ValueError("Frozen starter variants changed")
    return req, slots, start


def mock_reply(source, slot):
    # Deterministic edits to the upstream ring parameters, for offline validation only.
    import re

    source = re.sub(r"0\.(?:3|28|26|24|22) \* np\.(cos|sin)",
                    lambda m: f"{.30-.02*slot['call']:.2f} * np.{m[1]}", source)
    if "centers[25] = [0.11, 0.12]" not in source:
        source = source.replace("    # Additional positioning adjustment",
                                "    centers[25] = [0.11, 0.12]\n    # Additional positioning adjustment")
    source += f"\n# Offline test candidate {slot['position']}\n"
    return {"text": f"```python\n{source}\n```", "seconds": 0, "finished_at": time.time()}


def reserve_amount(size, output_tokens):
    return (Decimal(size+128)*Decimal(str(shared.INPUT_USD))
            + Decimal(output_tokens)*Decimal(str(shared.OUTPUT_USD)))/1_000_000


def execute(output, key_file=None, cutoff=CUTOFF, stop_after=None, transport=None):
    if not Decimal(0) < cutoff <= CUTOFF:
        raise ValueError("Spending cutoff must be positive and at most $2")
    protocol, plan, initial = load(output)
    smoke = protocol["profile"] == "offline-mock"
    completed = output / "completed.json"
    if completed.exists():
        return read(completed)
    check_journal(output, plan)
    config = configuration()
    sampler = engine.BoundedSampler(config.prompt)
    evaluator = Evaluator(config.evaluator, str(HERE / "packing.py"))
    seed_metrics = _run_worker_async(evaluator.evaluate_program(initial, "initial"))
    if "combined_score" in seed_metrics:
        raise ValueError("Unexpectedly certified the pristine upstream starter")
    seed_metrics = {"combined_score": 0.0}
    initial_trace = evaluator.get_pending_artifacts("initial") or {}
    if (not initial_trace or
            read(output / "starting-certificate.json") != json.loads(initial_trace["search_trace"])):
        raise ValueError("OpenEvolve starter evaluation differs from the frozen certificate")
    runs, histories = {}, {}
    for slot in plan:
        block = (slot["seed"], slot["arm"])
        if block not in runs:
            runs[block] = ProgramDatabase(config.database)
            histories[block] = []
            runs[block].add(Program(id="initial", code=initial, language="python",
                                    metrics=seed_metrics, timestamp=0), target_island=0)
    seen = set()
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
            identity = (read(response_path).get("raw_response") or {}).get("id") if response_path.exists() else None
            if identity and identity in seen:
                raise ValueError("Duplicate provider response ID")
            if identity:
                seen.add(identity)
            if (record["slot"] != slot or record["parent_id"] != parent.id
                    or record["parent_sha256"] != digest(parent.code)
                    or not request_path.is_file() or not response_path.is_file()
                    or record["request_sha256"] != digest(request_path.read_text())
                    or record["response_sha256"] != digest(response_path.read_text())
                    or engine.commit(database, slot, record) != record["population"]):
                raise ValueError(f"Journal failed verification at slot {slot['position']}")
            outcomes.append(record)
            spent += Decimal(record["estimated_usd"])
            cooldown_until = max(cooldown_until, record.get("cooldown_until", 0))
            continue
        eligibility, sources = variants.verified(
            parent.code, output / "representations",
            original_only=slot["arm"] == "standard", allow_uncertified_seed=parent.id=="initial")
        variant, scores = engine.select(slot["arm"], sources, outcomes, slot["seed"], slot["call"])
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
            if size > engine.MAX_INPUT_BYTES:
                deferred.append(f"Prompt exceeds frozen byte limit at slot {slot['position']}")
                return None, None
            reserve = reserve_amount(size, protocol["max_tokens"])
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
                key = None if smoke or transport is not None else credential(key_file)
                if not smoke:
                    time.sleep(max(0, cooldown_until - time.time()))
                reserved["started_at"] = time.time()
                save(request_path, reserved)
                if transport is not None:
                    returned = transport(source, slot)
                elif smoke:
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

        child_id = str(uuid.uuid5(uuid.NAMESPACE_OID, f"representation-evolve-5/{slot['position']}"))
        random.seed(f"{slot['seed']}/{slot['call']}/prompt")
        result = _run_iteration(slot["call"], snapshot, parent.id,
                                [p.id for p in inspirations if p.id != parent.id],
                                EVOLUTION_MODE_FULL_REWRITE, mutation=MutationContext(
                                    config, sampler, evaluator, generate, child_id, MODEL, source))
        if deferred:
            raise engine.Pause(deferred[0])
        if not response_path.is_file() or not reply:
            raise ValueError(result.error or "No response was journaled")
        identity = (reply.get("raw_response") or {}).get("id")
        if identity and identity in seen:
            raise ValueError("Duplicate provider response ID")
        if identity:
            seen.add(identity)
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
        status = "provider_error" if error else ("valid" if score is not None else "invalid")
        trace = (result.artifacts or {}).get("search_trace")
        if status == "invalid" and trace and json.loads(trace).get("status")=="timeout":
            status = "timeout"
        record = {**decision, "child": child, "status": status,
            "gain": max(0, score - parent.metrics["combined_score"]) if score is not None else 0,
            "estimated_usd": str(cost), "worker_error": result.error, "provider_error": error,
            "cooldown_until": cooldown_until, "search_trace": trace,
            "request_sha256": digest(request_path.read_text()),
            "response_sha256": digest(response_path.read_text())}
        record["population"] = engine.commit(database, slot, record)
        save(record_path, record)
        outcomes.append(record)
        spent += cost
        print(f"[{slot['position']}/{len(plan)}] {block} {variant} {record['status']} "
              f"generation={parent.generation} estimated=${spent:.4f}", flush=True)
        if error and (error.get("status_code") in (401, 403) or error.get("quota_exhausted")):
            raise engine.Pause(f"Gemini access or quota stop after slot {slot['position']}")
    return finish(output, plan, runs, spent)

def check_journal(output, plan):
    base=output/"attempts"
    if not base.exists():
        return
    locations={p.name:p for p in base.iterdir() if p.is_dir()}
    expected={f"{s['position']:04}" for s in plan}
    if set(locations)-expected:
        raise ValueError("Attempt directory outside the frozen schedule")
    committed=[s["position"] for s in plan
               if (base/f"{s['position']:04}"/"record.json").is_file()]
    if committed!=list(range(1,len(committed)+1)):
        raise ValueError("Committed slots are not a contiguous schedule prefix")
    for name, folder in locations.items():
        has_request=(folder/"request.json").is_file()
        if (folder/"response.json").exists() and not has_request:
            raise ValueError("Saved response without a reserved slot")
        if int(name)>len(committed)+1 and has_request:
            raise ValueError("Uncommitted request beyond the next slot")


def finish(output, plan, runs, spent):
    winners={}
    for (seed,arm), database in runs.items():
        program=database.programs[database.best_program_id]
        winners[f"{seed}-{arm}"]={"seed":seed,"arm":arm,"id":program.id,
                                 "source":program.code,"sha256":digest(program.code),
                                 "generation":program.generation,
                                 "fitness":program.metrics["combined_score"],
                                 "position":int(program.timestamp)}
    locked=output/"locked-winners.json"
    if locked.exists():
        if read(locked)["winners"]!=winners:
            raise ValueError("Locked winners changed during resume")
    else:
        save(locked,{"locked_utc":shared.utc_now(),"winners":winners})
    for name, winner in winners.items():
        file=output/"certificates"/f"{name}.json"
        if not winner["position"]:
            if not file.exists():
                save(file,{"source_sha256":winner["sha256"],
                           "evaluation":{"status":"no_certified_winner"}})
            elif read(file) != {"source_sha256":winner["sha256"],
                                "evaluation":{"status":"no_certified_winner"}}:
                raise ValueError(f"Saved no-winner result changed: {name}")
            continue
        recorded = read(output/"attempts"/f"{winner['position']:04}"/"record.json")
        trace = json.loads(recorded["search_trace"])
        if not file.exists():
            cert=packing.inspect(winner["source"])
            if cert != trace or cert["status"]!="valid" or float(Decimal(cert["certified_sum"])/packing.BOUND)!=winner["fitness"]:
                raise ValueError(f"Locked winner failed independent fresh-process certification: {name}")
            save(file,{"source_sha256":winner["sha256"],"evaluation":cert})
        else:
            saved=read(file)
            result=saved["evaluation"]
            if (saved["source_sha256"]!=winner["sha256"] or result != trace or result["status"]!="valid"
                    or any(result[k]!=v for k,v in packing.certify(result["layout"]).items())
                    or float(Decimal(result["certified_sum"])/packing.BOUND)!=winner["fitness"]):
                raise ValueError(f"Saved winner certificate changed: {name}")
    result={"completed_utc":shared.utc_now(),"attempts":len(plan),"winners":len(winners),
            "estimated_usd":str(spent)}
    save(output/"completed.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","run","smoke","status","analyze"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--analysis-output",type=Path)
    parser.add_argument("--api-key-file",type=Path)
    parser.add_argument("--spend-cutoff-usd",type=shared.spend_cutoff,default=CUTOFF)
    args=parser.parse_args()
    output=args.output
    try:
        if args.action=="status":
            req,plan,_=load(output)
            n=len(list(output.glob("attempts/*/record.json")))
            print(f"{req['profile']}: {n}/{len(plan)} slots committed; completed={(output/'completed.json').exists()}")
            return
        if os.environ.get("PYTHONHASHSEED")!="0":
            raise ValueError("Set PYTHONHASHSEED=0 for reproducible OpenEvolve archive order")
        with lock(output):
            if args.action=="prepare":
                req=prepare(output)
                print(f"Frozen Experiment 5: {req['slots']} slots, $2 maximum estimated spend")
                return
            if args.action=="smoke" and not (output/"protocol.json").exists():
                prepare(output,True)
            req,_,_=load(output)
            if args.action=="smoke" and req["profile"]!="offline-mock":
                raise ValueError("Smoke requires a separate offline output directory")
            if args.action=="run" and req["profile"]!="full":
                raise ValueError("Run requires a prepared live output directory")
            if args.action!="analyze":
                execute(output,args.api_key_file,args.spend_cutoff_usd)
            from .analysis import analyze
            destination=args.analysis_output or output/"analysis"
            protect(destination)
            if destination.exists():
                if args.action=="analyze" or not (destination/"audit.json").exists():
                    raise ValueError("Choose a new analysis destination")
                return
            destination.parent.mkdir(parents=True,exist_ok=True)
            with TemporaryDirectory(prefix=".packing-analysis-",dir=destination.parent) as tmp:
                fresh=Path(tmp)/"analysis"
                analyze(output,fresh)
                fresh.rename(destination)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1,f"error: {error}\n")


if __name__=="__main__":
    main()
