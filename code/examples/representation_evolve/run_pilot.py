"""Prepare and run the isolated Stage 1 representation experiment."""

import argparse
import asyncio
import difflib
import fcntl
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from openevolve.utils.code_utils import parse_full_rewrite

from .evaluate import EQUIVALENCE_LANDSCAPES, HELD_OUT_LANDSCAPES, PRNG_SEEDS, QUERY_LIMIT, SEARCH_LANDSCAPE
from .variants import GRID_BINDINGS, VARIANTS, characteristics, representations

PARENT_FIXTURES = Path(__file__).with_name("parents")
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/"
MODEL = "gemini-3.5-flash-lite"
SCHEDULE_SEED = 58031
TIMEOUT = 5
RETRY_DELAYS = (8, 24)
MINIMIZE_PROMPT = """Improve the Python solve(objective) function for bounded two-dimensional
black-box minimization. Return a pair (x, y) in [-5, 5] squared. You may call
objective(x, y) at most 64 times per problem instance. The evaluator tests
several shifted, rotated multimodal functions and rewards low mean regret.
Use only the Python standard library. Treat the objective as a black box."""


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    contents = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(contents)
    temporary.replace(path)


def evaluate(source, mode):
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="representation-evolve-") as workspace:
            directory = Path(workspace)
            program = directory / "candidate.py"
            program.write_text(source)
            # The API key and other parent-process credentials stay out of the child environment.
            environment = {
                "PATH": os.defpath,
                "HOME": workspace,
                "TMPDIR": workspace,
                "LANG": "C.UTF-8",
            }
            completed = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).with_name("evaluate.py").resolve()),
                 str(program), mode],
                cwd=workspace,
                env=environment,
                capture_output=True,
                timeout=TIMEOUT,
            )
        if completed.returncode:
            raise ValueError(f"Evaluator exited with status {completed.returncode}")
        result = json.loads(completed.stdout)
        if completed.stderr:
            result["stderr"] = completed.stderr.decode(errors="replace")[-4000:]
        return result
    except (subprocess.TimeoutExpired, ValueError) as exc:
        return {
            "valid": False, "fitness": None, "cases": [],
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "seconds": time.perf_counter() - started,
        }


def equivalence(original, variant):
    mismatches = []
    if not original["valid"] or not variant["valid"]:
        mismatches.append({"original_error": original["error"], "variant_error": variant["error"]})
    if len(original["cases"]) != len(variant["cases"]):
        mismatches.append({"case_count": [len(original["cases"]), len(variant["cases"])]})
    for expected, actual in zip(original["cases"], variant["cases"]):
        differences = [key for key in expected if expected[key] != actual.get(key)]
        if differences:
            mismatches.append({"landscape": expected["landscape"], "solver_seed": expected["solver_seed"],
                               "fields": differences})
    return {"passed": not mismatches, "cases": len(variant["cases"]), "mismatches": mismatches}


def prepare(output):
    fixtures = read(PARENT_FIXTURES / "manifest.json")
    parents = {}
    for parent in GRID_BINDINGS:
        fixture = fixtures[parent]
        path = PARENT_FIXTURES / f"{parent}.py"
        source = path.read_text()
        if digest(source) != fixture["sha256"]:
            raise ValueError(f"Parent fixture changed: {parent}")
        destination = output / "parents" / parent
        destination.mkdir(parents=True, exist_ok=True)
        parent_record = dict(fixture, fixture=f"parents/{path.name}", search_fitness=None, variants={})
        parents[parent] = parent_record
        (destination / "original.py").write_text(source)
        try:
            versions = representations(source, parent)
        except (ValueError, SyntaxError, StopIteration) as exc:
            parent_record["transformation_error"] = f"{type(exc).__name__}: {exc}"
            continue
        for name, code in versions.items():
            (destination / f"{name}.py").write_text(code)
        baseline = evaluate(source, "equivalence")
        fitness = evaluate(source, "search")
        save(destination / "parent_evaluation.json", fitness)
        parent_record["search_fitness"] = fitness["fitness"]
        for name, code in versions.items():
            observed = baseline if name == "original" else evaluate(code, "equivalence")
            checks = equivalence(baseline, observed)
            save(destination / f"{name}.equivalence.json", {"checks": checks, "evaluation": observed})
            parent_record["variants"][name] = {
                "source": f"{name}.py", "sha256": digest(code),
                "characteristics": characteristics(code), "equivalence": checks,
            }
        parent_record["eligible"] = fitness["valid"] and all(
            v["equivalence"]["passed"] for v in parent_record["variants"].values()
        )
    return parents


def request(source):
    code = source if source.endswith("\n") else source + "\n"
    return [
        {"role": "system", "content": MINIMIZE_PROMPT},
        {"role": "user", "content": (
            "Improve this solver's score. Return the complete Python source in a fenced Python code block.\n\n"
            f"```python\n{code}```"
        )},
    ]


def scheduled(parents, repetitions):
    rng = random.Random(SCHEDULE_SEED)
    for repetition in range(1, repetitions + 1):
        trials = [(parent, variant) for parent in parents for variant in VARIANTS]
        rng.shuffle(trials)
        for parent, variant in trials:
            yield parent, variant, repetition


def scripted_reply(variant):
    responses = {
        "original": "def solve(objective):\n    return (0.0, 0.0)\n",
        "modular": "def solve(objective):\n    return (10.0, 0.0)\n",
        "explicit": "def solve(\n",
    }
    return {"text": responses[variant], "usage": None, "finish_reason": "scripted"}


async def attempt(client, parameters, variant):
    started = time.perf_counter()
    if client is None:
        result = scripted_reply(variant)
    else:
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
            result = {"provider_error": {
                "type": type(exc).__name__, "status_code": status,
                "request_id": getattr(exc, "request_id", None),
                "retryable": status is None or status in {408, 429} or status >= 500,
            }}
    result["seconds"] = time.perf_counter() - started
    return result


def grade(trial, parent_fitness, source, returned):
    text = returned.get("text") or ""
    code = parse_full_rewrite(text) or ""
    diff = list(difflib.unified_diff(
        source.splitlines(), code.splitlines(), fromfile="parent.py", tofile="offspring.py", lineterm=""
    ))
    lines_changed = sum(line.startswith(("+", "-")) for line in diff[2:])
    if "provider_error" in returned:
        evaluation = None
        status = "provider_error"
    elif not code.strip():
        status = "invalid"
        evaluation = {"valid": False, "fitness": None, "seconds": 0, "cases": [],
                      "error": {"type": "EmptyResponse", "message": "No generated Python source"}}
    else:
        (trial / "offspring.py").write_text(code)
        (trial / "changes.diff").write_text("\n".join(diff) + ("\n" if diff else ""))
        evaluation = evaluate(code, "search")
        status = "valid" if evaluation["valid"] else "invalid"
    child_fitness = evaluation["fitness"] if evaluation else None
    gain = None if child_fitness is None else child_fitness - parent_fitness
    return {
        "status": status, "parent_fitness": parent_fitness, "offspring_fitness": child_fitness,
        "raw_gain": gain, "positive_gain": None if status == "provider_error" else max(0, gain or 0),
        "improved": None if status == "provider_error" else gain is not None and gain > 0,
        "modification_lines": lines_changed if code else None,
        "offspring_characteristics": characteristics(code) if code else None,
        "evaluation": evaluation,
    }


async def run_trial(output, profile, parents, parent, variant, repetition, client, retry_count,
                    acknowledge_unconfirmed=False):
    trial = output / "trials" / f"{repetition:02}-{parent}-{variant}"
    if (trial / "record.json").exists():
        return read(trial / "record.json")
    source = (output / "parents" / parent / f"{variant}.py").read_text()
    parameters = {
        "model": profile["model"], "temperature": profile["temperature"],
        "max_tokens": profile["max_tokens"], "messages": request(source),
    }
    for number in range(1, retry_count + 2):
        info = trial / f"attempt-{number:02}.request.json"
        reply = trial / f"attempt-{number:02}.response.json"
        if reply.exists():
            returned = read(reply)
        else:
            if info.exists():
                if not acknowledge_unconfirmed:
                    raise RuntimeError(
                        f"Unconfirmed request at {info}. Resume with --acknowledge-unconfirmed "
                        "to count it as an unknown attempt without sending it again."
                    )
                returned = {
                    "provider_error": {"type": "UnconfirmedRequest", "retryable": True},
                    "seconds": 0.0,
                }
            else:
                save(info, parameters)
                returned = await attempt(client, parameters, variant)
            save(reply, returned)
        error = returned.get("provider_error")
        if not error or not error["retryable"] or number > retry_count:
            break
        await asyncio.sleep(RETRY_DELAYS[number - 1])
    parent_info = parents[parent]
    record = grade(trial, parent_info["search_fitness"], source, returned)
    record.update(parent=parent, representation=variant, repetition=repetition,
                  gemini_calls=number if client is not None else 0,
                  parent_id=parent_info["archived"]["id"], source_sha256=digest(source),
                  representation_characteristics=parent_info["variants"][variant]["characteristics"],
                  solver_seed=PRNG_SEEDS[0], landscape_seed=SEARCH_LANDSCAPE,
                  provider_error=returned.get("provider_error"))
    save(trial / "record.json", record)
    print(f"{parent} {variant} #{repetition}: {record['status']} gain={record['raw_gain']}", flush=True)
    return record


def credential(path):
    if path:
        if not path.is_file() or path.stat().st_mode & 0o077:
            raise ValueError("Use a private key file with permissions set to 600")
        key = path.read_text().strip()
    else:
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key and os.environ.get("OPENAI_API_BASE", "").rstrip("/") == GEMINI_ENDPOINT.rstrip("/"):
            key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY or pass --api-key-file before a live run")
    return key


async def execute(args):
    key = credential(args.api_key_file) if args.mode != "scripted" else None
    impl = Path(__file__).parent
    profile = {
        "mode": args.mode, "model": MODEL if key else "scripted",
        "parents_manifest_sha256": digest((PARENT_FIXTURES / "manifest.json").read_text()),
        "endpoint": GEMINI_ENDPOINT if key else None, "temperature": 0.7, "max_tokens": 4096,
        "timeout_seconds": 60, "evaluator_timeout_seconds": TIMEOUT, "query_limit": QUERY_LIMIT,
        "schedule_seed": SCHEDULE_SEED, "solver_seeds": PRNG_SEEDS,
        "gemini_seed": None, "search_landscape": SEARCH_LANDSCAPE,
        "prompt_sha256": digest(json.dumps(request(""))),
        "equivalence_landscapes": EQUIVALENCE_LANDSCAPES,
        "reserved_held_out_landscapes": HELD_OUT_LANDSCAPES,
        "retry_delays_seconds": RETRY_DELAYS if args.mode == "pilot" else (),
        "python_version": sys.version, "files": {
            name: digest((impl / name).read_text()) for name in ("run_pilot.py", "variants.py", "evaluate.py")
        },
    }
    profile = json.loads(json.dumps(profile))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "manifest.json"
        if manifest.exists():
            prepared = read(manifest)
            if profile != prepared["settings"]:
                raise ValueError("Run settings or implementation changed. Use a new output directory.")
        else:
            parents = prepare(args.output)
            eligible = [name for name, value in parents.items() if value.get("eligible")]
            prepared = {"settings": profile, "parents": parents, "eligible_parents": eligible}
            save(manifest, prepared)
        eligible = prepared["eligible_parents"]
        print(f"Verified parents: {len(eligible)}/{len(GRID_BINDINGS)}", flush=True)
        if not eligible:
            raise ValueError("No eligible parent. See the manifest and equivalence records.")
        if args.mode == "pilot" and len(eligible) != len(GRID_BINDINGS):
            failed = sorted(set(GRID_BINDINGS) - set(eligible))
            raise ValueError(f"Pilot requires all six parents. Ineligible parents: {', '.join(failed)}")
        parents = prepared["parents"]
        for parent in eligible:
            for variant in VARIANTS:
                source = (args.output / "parents" / parent / f"{variant}.py").read_text()
                if digest(source) != parents[parent]["variants"][variant]["sha256"]:
                    raise ValueError(f"Stored source changed: {parent}/{variant}")
        use_parents = eligible if args.mode == "pilot" else eligible[:1]
        repetitions = 10 if args.mode == "pilot" else 1
        retry_count = len(RETRY_DELAYS) if args.mode == "pilot" else 0
        if key:
            async with AsyncOpenAI(api_key=key, base_url=GEMINI_ENDPOINT, max_retries=0, timeout=60) as client:
                for parent, variant, repetition in scheduled(use_parents, repetitions):
                    result = await run_trial(args.output, profile, parents, parent, variant,
                                             repetition, client, retry_count, args.acknowledge_unconfirmed)
                    if (result.get("provider_error") or {}).get("status_code") in {401, 403}:
                        raise ValueError("Gemini authentication or authorization failed. Check the project's key.")
        else:
            for parent, variant, repetition in scheduled(use_parents, repetitions):
                await run_trial(args.output, profile, parents, parent, variant, repetition, None, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("scripted", "smoke", "pilot"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--acknowledge-unconfirmed", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(execute(args))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
