"""Audit and plot the Experiment 4 request and evolution journals."""

from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from statistics import mean

from .analyze import write_csv
from .plot_selection import export, plt
from .run_evolution import ARMS, load
from .run_pilot import digest, read, save


def analyze(root, output):
    protocol, slots, _ = load(root)
    completed = read(root / "completed.json")
    lock = read(root / "locked-winners.json")
    expected_slots = {f"{slot['position']:04}" for slot in slots}
    for kind in ("request", "response", "record"):
        if {p.parent.name for p in root.glob(f"attempts/*/{kind}.json")} != expected_slots:
            raise ValueError(f"Missing or unexpected {kind} files")
    expected_runs = {f"{slot['seed']}-{slot['arm']}" for slot in slots}
    if (set(lock["winners"]) != expected_runs
            or {p.stem for p in root.glob("heldout/*.json")} != expected_runs
            or completed["attempts"] != len(slots) or completed["winners"] != len(expected_runs)):
        raise ValueError("Incomplete run, attempt, or winner count")

    rows, runs = [], defaultdict(list)
    statuses, usage = Counter(), Counter()
    eligibility = defaultdict(Counter)
    ids = set()
    started = None
    last_response = 0
    for slot in slots:
        folder = root / "attempts" / f"{slot['position']:04}"
        record, request, response = (read(folder / f"{name}.json") for name in ("record", "request", "response"))
        if (record["slot"] != slot or request["slot"] != slot
                or record["request_sha256"] != digest((folder / "request.json").read_text())
                or record["response_sha256"] != digest((folder / "response.json").read_text())):
            raise ValueError(f"Journal mismatch at {slot['position']}")
        started = request["started_at"] if started is None else min(started, request["started_at"])
        last_response = max(last_response, response["finished_at"])
        identity = (response.get("raw_response") or {}).get("id")
        if identity is not None:
            if identity in ids:
                raise ValueError(f"Duplicate provider ID at slot {slot['position']}")
            ids.add(identity)
        for key, value in (response.get("usage") or {}).items():
            if key in ("prompt_tokens", "completion_tokens", "total_tokens") and isinstance(value, int):
                usage[key] += value
        status = record["status"]
        statuses[status] += 1
        group = eligibility[slot["arm"], record["parent_generation"]]
        group["attempts"] += 1
        group["forced_original"] += record["forced"]
        group[f"selected_{record['representation']}"] += 1
        for variant, detail in record["eligibility"].items():
            group[f"{variant}_{detail['status']}"] += 1
        child = record["child"] or {}
        row = slot | {"representation": record["representation"], "forced": record["forced"],
                      "parent_id": record["parent_id"], "parent_generation": record["parent_generation"],
                      "child_id": child.get("id"), "child_generation": child.get("generation"),
                      "status": status, "gain": record["gain"], "prompt_bytes": request["prompt_bytes"],
                      "estimated_usd": record["estimated_usd"], **{
                          k: record["population"][k] for k in ("admitted", "coverage_cells", "best_search")
                      }}
        rows.append(row)
        runs[slot["seed"], slot["arm"]].append(row)
    locked = datetime.fromisoformat(lock["locked_utc"]).timestamp()
    if last_response > locked or locked > min(p.stat().st_mtime for p in root.glob("heldout/*.json")):
        raise ValueError("Winner lock is out of order")
    run_rows = []
    for (seed, arm), trials in sorted(runs.items()):
        name = f"{seed}-{arm}"
        winner = lock["winners"][name]
        holdout = read(root / "heldout" / f"{name}.json")
        if (digest(winner["source"]) != winner["sha256"]
                or winner["id"] != read(root / "attempts" / f"{trials[-1]['position']:04}" / "record.json")["population"]["best_id"]
                or winner["search_fitness"] != trials[-1]["best_search"]):
            raise ValueError(f"Winner does not match the search-selected program for {name}")
        if holdout["valid"] and [r["landscape"] for r in holdout["cases"]] != [
            f"{landscape}/{i}" for landscape in protocol["evaluator"]["heldout_landscape_seeds"] for i in range(8)
        ]:
            raise ValueError("Held-out cases do not match the protocol")
        choices = [r["representation"] for r in trials if not r["forced"]]
        run_rows.append({"seed": seed, "arm": arm, "heldout": holdout["fitness"],
                         "heldout_valid": holdout["valid"], "search": winner["search_fitness"],
                         "winner_generation": winner["generation"],
                         "max_admitted_generation": max((r["child_generation"] for r in trials if r["admitted"]), default=0),
                         "coverage_cells": trials[-1]["coverage_cells"],
                         "validity_rate": mean(r["status"] == "valid" for r in trials),
                         "improvement_rate": mean(r["gain"] > 0 for r in trials),
                         "switches_on_choice_attempts": sum(a != b for a, b in zip(choices, choices[1:]))})
    score = {(r["seed"], r["arm"]): r["heldout"] for r in run_rows}
    paired = [{"seed": seed, "comparison": f"{one} minus {two}",
               "heldout_difference": score[seed, one] - score[seed, two]}
              for seed in protocol["seeds"] for one, two in (
                  ("adaptive", "random"), ("adaptive", "standard"), ("random", "standard"))]
    cost = sum(Decimal(r["estimated_usd"]) for r in rows)
    if cost != Decimal(completed["estimated_usd"]):
        raise ValueError("Cost ledger does not match completion record")
    unconfirmed = sum((read(p).get("provider_error") or {}).get("type") == "UnconfirmedRequest"
                      for p in root.glob("attempts/*/response.json"))
    audit = {"profile": protocol["profile"], "slots": len(rows), "runs": len(runs),
             "statuses": dict(statuses), "unconfirmed_reservations": unconfirmed,
             "provider_ids": len(ids), "token_usage": dict(usage), "estimated_usd": str(cost),
             "elapsed_seconds": datetime.fromisoformat(completed["completed_utc"]).timestamp() - started,
             "heldout_valid": sum(r["heldout_valid"] for r in run_rows), "winner_lock_preceded_holdout": True}
    output.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for group in eligibility.values() for key in group})
    by_gen = [{"arm": arm, "parent_generation": gen, **{k: counts[k] for k in columns}}
              for (arm, gen), counts in sorted(eligibility.items())]
    for name, table in (("attempts", rows), ("runs", run_rows), ("paired", paired),
                        ("eligibility-by-generation", by_gen)):
        write_csv(output / f"{name}.csv", table)
    save(output / "completion-audit.json", audit)
    primary = mean(r["heldout_difference"] for r in paired if r["comparison"] == "adaptive minus random")
    (output / "summary.md").write_text(
        f"# Experiment 4 — {protocol['profile']}\n\n{len(rows)} committed slots across {len(runs)} runs.\n\n"
        f"Mean paired held-out difference, adaptive minus random, **{primary:+.6f}**.\n"
        "The paired seed differences are exploratory. Mock outcomes demonstrate integration only.\n"
    )
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for arm, color in zip(ARMS, ("#577590", "#43aa8b", "#ce6231")):
        blocks = [trials for (_, method), trials in runs.items() if method == arm]
        values = [mean(r["best_search"] for r in trials) for trials in zip(*blocks)]
        axes[0].step(range(1, len(values) + 1), values, where="post", label=arm, color=color)
        axis_rows = [r for r in run_rows if r["arm"] == arm]
        axes[1].scatter([arm] * len(axis_rows), [r["heldout"] for r in axis_rows], color=color)
        options = [trial for block in blocks for trial in block]
        selections = Counter(r["representation"] for r in options)
        left = 0
        for representation, shade in zip(("original", "modular", "explicit"), ("#577590", "#6a994e", "#d98a32")):
            count = selections[representation]
            axes[2].barh(arm, count, left=left, color=shade,
                         label=representation if arm == ARMS[0] else None)
            left += count
    axes[0].set(xlabel="Mutation slot", ylabel="Mean best search fitness")
    axes[0].legend(frameon=False)
    axes[1].set(ylabel="Locked winner held-out fitness")
    axes[2].set(xlabel="Number of selections")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Representation Evolve · Experiment 4 · {protocol['profile']}")
    export(fig, output, "stage4-evolution")
