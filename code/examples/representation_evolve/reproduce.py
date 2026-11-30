"""Portable execution and read-only analysis of the three fixed-parent protocols."""

import argparse
import asyncio
from decimal import Decimal
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from . import run_adaptive as adaptive, run_pilot as pilot, run_selection as selection
from .run_evolution import lock, protect
from .run_pilot import digest, read, save

DATA = Path("results/representation-evolve")
NAMES = {1: "stage1-pilot", 2: "stage2-selection", 3: "stage3-adaptive"}
DEVELOPMENT_SEEDS = {"dev": 127, "test": 839, "smoke": 377}


def portable_provenance(stage1):
    baseline = read(stage1 / "manifest.json")
    settings = baseline["settings"]
    expected = {
        "reserved_held_out_landscapes": list(selection.HELD_OUT_LANDSCAPES),
        "search_landscape": selection.SEARCH_LANDSCAPE,
        "equivalence_landscapes": list(selection.EQUIVALENCE_LANDSCAPES),
        "prompt_sha256": digest(json.dumps(pilot.request(""))),
        "model": pilot.MODEL, "temperature": selection.TEMPERATURE, "max_tokens": selection.MAX_TOKENS,
    }
    used = set(DEVELOPMENT_SEEDS.values()) | set(selection.EQUIVALENCE_LANDSCAPES) | {selection.SEARCH_LANDSCAPE}
    if set(selection.HELD_OUT_LANDSCAPES) & used or any(settings.get(key) != v for key, v in expected.items()):
        raise ValueError("Stage 1 provenance or mutation settings do not match the original protocol")
    traces = [read(p) for p in (stage1 / "trials").glob("*/record.json")]
    if len(traces) != 180 or any(t["landscape_seed"] != selection.SEARCH_LANDSCAPE or any(
        case["landscape"].split("/")[0] != str(selection.SEARCH_LANDSCAPE)
        for case in (t["evaluation"] or {}).get("cases", [])) for t in traces):
        raise ValueError("Expected 180 Stage 1 observations on the registered search landscapes")
    fixtures = read(pilot.PARENT_FIXTURES / "manifest.json")
    for name, metadata in fixtures.items():
        actual = digest((pilot.PARENT_FIXTURES / f"{name}.py").read_text())
        if actual != metadata["sha256"] or actual != baseline["parents"][name]["sha256"]:
            raise ValueError(f"Bundled archived fixture changed: {name}")
    return baseline, {
        "archived_task_case_seeds": DEVELOPMENT_SEEDS,
        "representation_equivalence_seeds": selection.EQUIVALENCE_LANDSCAPES,
        "stage1_search_seed": selection.SEARCH_LANDSCAPE, "stage1_records_checked": len(traces),
        "reserved_seeds": selection.HELD_OUT_LANDSCAPES,
        "scope": "Bundled archived fixtures and recorded traces",
    }


def prepare_adaptive(output, baseline):
    adaptive.prepare(output, baseline)
    protocol = read(output / "protocol.json")
    protocol["historical_baseline"] = os.path.relpath(baseline.resolve(), Path.cwd())
    reseal(output, protocol)


def reseal(output, protocol):
    protocol["schedule_sha256"] = digest((output / "schedule.json").read_text())
    save(output / "protocol.json", protocol)
    (output / "protocol.sha256").write_text(digest((output / "protocol.json").read_text()) + "\n")


async def mock_reply(client, parameters):
    import time

    position = len(parameters["messages"][1]["content"])
    point = random.Random(position).uniform(-1, 1)
    return {"text": f"```python\ndef solve(objective):\n    return ({point}, 0.0)\n```",
            "usage": None, "seconds": 0, "finished_at": time.time()}


class MockClient:
    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


def fixed_parent_smoke(stage, output, baseline):
    output.mkdir(parents=True, exist_ok=True)
    parent = "fixed-exploit-11"
    calls = 12
    if not (output / "protocol.json").exists():
        if stage == 2:
            with patch.object(selection, "check_provenance", portable_provenance):
                selection.freeze(output, baseline)
        else:
            prepare_adaptive(output, baseline)
        plan = [s for s in read(output / "schedule.json")
                if s["parent"] == parent and s["repetition"] == 1 and s["call"] <= calls]
        for index, slot in enumerate(plan, 1):
            slot["position"] = index
        save(output / "schedule.json", plan)
        protocol = read(output / "protocol.json")
        protocol["profile"] = "offline-smoke"
        protocol["calls_per_block"] = calls
        protocol["total_attempts"] = len(plan)
        if stage == 2:
            protocol["attempts"] = len(plan)
        else:
            protocol["runs"] = 1
        reseal(output, protocol)
    if read(output / "protocol.json").get("profile") != "offline-smoke":
        raise ValueError("Smoke tests require a dedicated offline output directory")
    if (output / "completed.json").exists():
        return
    with (patch.object(selection, "CALLS", calls),
          patch.object(selection, "AsyncOpenAI", MockClient),
          patch.object(selection, "generate_once", mock_reply),
          patch.object(selection, "MIN_CALL_INTERVAL", 0)):
        if stage == 2:
            with (patch.object(selection, "GRID_BINDINGS", {parent: ()}),
                  patch.object(selection, "REPETITIONS", 1),
                  patch.object(selection, "PLANNED", calls * len(selection.ARMS))):
                asyncio.run(selection.execute(output, "offline", Decimal(100)))
        else:
            with patch.object(adaptive, "RUNS", 1), patch.object(adaptive, "PLANNED", calls):
                asyncio.run(adaptive.execute(output, "offline", Decimal(100)))
    for path in output.glob("attempts/*/record.json"):
        if read(path)["status"] != "valid":
            raise ValueError(f"Offline smoke mutation failed unexpectedly: {path}")


def stage1_run(args):
    native_save = pilot.save
    cutoff = args.spend_cutoff_usd or Decimal(4)

    def guarded_save(path, value):
        if args.action != "smoke" and path.name.endswith(".request.json"):
            existing = list(args.output.glob("trials/*/*.request.json"))
            replies = [item.with_name(item.name.replace(".request.json", ".response.json"))
                       for item in existing]
            spend = sum(selection.estimated_attempt_cost(read(reply)) if reply.exists()
                        else selection.ATTEMPT_RESERVE_USD for reply in replies)
            if spend + selection.ATTEMPT_RESERVE_USD > cutoff:
                raise ValueError(f"Estimated cutoff reached at ${spend:.4f}")
        native_save(path, value)

    args.mode = "scripted" if args.action == "smoke" else "pilot"
    with patch.object(pilot, "save", guarded_save):
        asyncio.run(pilot.execute(args))


def analyze(stage, source, output, baseline):
    resolved = source.resolve()
    if output.resolve().is_relative_to(resolved):
        raise ValueError("Write regenerated analysis outside the source run")
    # A separate view allows existing analyzers to write analysis/ exactly as
    # before while the immutable raw data remain in place.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new analysis output directory")
    for item in source.iterdir():
        if not item.name.startswith(".") and item.name != "analysis":
            (output / item.name).symlink_to(item.resolve(), target_is_directory=item.is_dir())
    if stage == 1:
        from . import analyze_full_pilot as analyzer, plot_stage1_poster
        with patch.object(sys, "argv", ["analyze_full_pilot", str(output)]):
            analyzer.main()
        # Poster rendering should read the source, with figures in an independent directory.
        with patch.object(sys, "argv", ["plot_stage1_poster", str(output),
                                        "--output", str(output.parent / f"{output.name}-poster")]):
            plot_stage1_poster.main()
    elif stage == 2:
        from . import analyze_selection as analyzer, plot_stage2_review, review_stage2
        with patch.object(sys, "argv", ["analyze_selection", str(output)]):
            analyzer.main()
        review = output.parent / f"{output.name}-poster"
        with patch.object(sys, "argv", ["review_stage2", str(output), str(review)]):
            review_stage2.main()
        with patch.object(sys, "argv", ["plot_stage2_review", str(review)]):
            plot_stage2_review.main()
    else:
        from . import analyze_adaptive as analyzer

        def state(path, historical=False):
            protocol, sources, plan = adaptive.state(path)
            for name, fingerprint in protocol["historical_hashes"].items():
                if digest((baseline / name).read_text()) != fingerprint:
                    raise ValueError(f"Historical baseline changed: {name}")
            return protocol | {"historical_baseline": str(baseline)}, sources, plan

        with patch.object(analyzer, "state", state), patch.object(sys, "argv", ["analyze_adaptive", str(output)]):
            analyzer.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=(1, 2, 3))
    parser.add_argument("action", choices=("verify", "prepare", "run", "smoke", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--spend-cutoff-usd", type=selection.spend_cutoff)
    parser.add_argument("--acknowledge-unconfirmed", action="store_true")
    args = parser.parse_args()
    baseline = args.baseline or DATA / NAMES[max(1, args.stage - 1)]
    try:
        if args.action == "analyze":
            protect(args.output)
            analyze(args.stage, args.input or DATA / NAMES[args.stage], args.output, baseline)
        elif args.action == "verify" and args.stage == 1:
            with lock(args.output):
                if any(p.name != ".lock" for p in args.output.iterdir()):
                    raise ValueError("Choose an empty verification output")
                save(args.output / "verified-parents.json", pilot.prepare(args.output))
        elif args.stage == 1 and args.action in ("run", "smoke"):
            protect(args.output)
            stage1_run(args)
        elif args.stage in (2, 3) and args.action in ("prepare", "run", "smoke"):
            with lock(args.output):
                if args.action == "smoke":
                    fixed_parent_smoke(args.stage, args.output, baseline)
                elif args.action == "prepare":
                    if args.stage == 2:
                        with patch.object(selection, "check_provenance", portable_provenance):
                            selection.freeze(args.output, baseline)
                    else:
                        prepare_adaptive(args.output, baseline)
                else:
                    protocol = read(args.output / "protocol.json")
                    if protocol.get("profile") == "offline-smoke":
                        raise ValueError("Choose a frozen full-run directory for live execution")
                    planned = selection.PLANNED if args.stage == 2 else adaptive.PLANNED
                    journaled = len(list(args.output.glob("attempts/*/request.json")))
                    key = pilot.credential(args.api_key_file) if journaled < planned else None
                    native = selection if args.stage == 2 else adaptive
                    cutoff = selection.DEFAULT_SPEND_CUTOFF_USD if args.stage == 2 else adaptive.CUTOFF
                    asyncio.run(native.execute(args.output, key, args.spend_cutoff_usd or cutoff))
        else:
            parser.error("Use stage 1 for verify, and stages 2–3 for prepare")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
