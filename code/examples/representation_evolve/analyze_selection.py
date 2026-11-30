"""Audit a completed Stage 2 experiment and report paired policy comparisons."""

import argparse
import itertools
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from .analyze import write_csv
from .analyze_full_pilot import quantile
from .plot_selection import plot_results
from .run_pilot import digest, read, request, save
from .run_selection import (
    ARMS, CALLS, INPUT_USD, OUTPUT_USD, PLANNED, PROBES, block_id, select_representation, validate_state, winner,
)
from .variants import GRID_BINDINGS, VARIANTS


def gather(output):
    protocol, sources = validate_state(output)
    completed = read(output / "completed.json")
    schedule = read(output / "schedule.json")
    winners = read(output / "locked-winners.json")["winners"]
    settings = {key: protocol[key] for key in ("model", "temperature", "max_tokens")}
    if len(schedule) != PLANNED or completed["attempts"] != PLANNED:
        raise ValueError("Expected the complete frozen attempt budget")
    for name in ("request", "response", "record"):
        if len(list((output / "attempts").glob(f"*/{name}.json"))) != PLANNED:
            raise ValueError(f"Incomplete or excess {name} records")
    blocks = defaultdict(list)
    rows = []
    for expected in schedule:
        path = output / "attempts" / f'{expected["position"]:04d}'
        record, intent, response = (read(path / f"{name}.json") for name in ("record", "request", "response"))
        block, variant = record["block"], record["representation"]
        allocated = expected["planned_representation"]
        if allocated is None:
            allocated, _ = select_representation(blocks[block][:PROBES], protocol["ers_tie_order_by_block"][block])
        if (
            intent["slot"] != expected or any(record[k] != v for k, v in expected.items())
            or intent["representation"] != variant or variant != allocated
            or record["source_sha256"] != digest(sources[record["parent"], variant])
            or intent["parameters"] != {**settings, "messages": request(sources[record["parent"], variant])}
        ):
            raise ValueError(f"Allocation, setting or source mismatch at {path}")
        if record["status"] == "valid":
            cases = record["evaluation"]["cases"]
            labels = [f'{protocol["provenance"]["stage1_search_seed"]}/{i}' for i in range(8)]
            if [c["landscape"] for c in cases] != labels or any(
                len(c["queries"]) != c["query_count"] or c["query_count"] > protocol["query_budget"]
                or c["solver_seed"] != protocol["heldout_solver_seed"] for c in cases
            ):
                raise ValueError(f"Invalid search trace at {path}")
        blocks[block].append(record)
        usage = response.get("usage") or {}
        row = {key: record[key] for key in (
            "position", "block", "parent", "repetition", "arm", "call", "phase", "representation",
            "status", "parent_fitness", "offspring_fitness", "raw_gain", "positive_gain", "started_at",
            "finished_at", "response_seconds",
        )}
        row.update(
            best_so_far=max((r["offspring_fitness"] for r in blocks[block] if r["status"] == "valid"), default=0),
            valid=int(record["status"] == "valid"), improved=int(bool(record["improved"])),
            provider_failure=int(record["status"] == "provider_error"),
            provider_status=(record["provider_error"] or {}).get("status_code"),
            input_tokens=usage.get("prompt_tokens") or 0,
            output_tokens=usage.get("completion_tokens") or 0,
            reported_tokens=usage.get("total_tokens") or 0,
            usage_present=bool(usage), diff_lines=record["modification_lines"],
            record=str((path / "record.json").relative_to(output)),
        )
        rows.append(row)
    if set(blocks) != set(winners) or any(len(r) != CALLS for r in blocks.values()):
        raise ValueError("Expected 72 complete runs of 30 attempts")
    return protocol, completed, rows, blocks, winners


def run_scores(output, protocol, rows, blocks, winners):
    by_block = defaultdict(list)
    for row in rows:
        by_block[row["block"]].append(row)
    result = []
    for block, records in blocks.items():
        top = winner(records)
        locked = winners[block]
        if (top is None) != (locked is None):
            raise ValueError(f"Winner lock mismatch: {block}")
        if top is not None:
            expected = Path("attempts") / f'{top["position"]:04d}' / "offspring.py"
            if (
                locked["source"] != str(expected) or locked["sha256"] != digest((output / expected).read_text())
                or any(locked[k] != top[k] for k in ("call", "phase", "representation"))
                or locked["search_fitness"] != top["offspring_fitness"]
            ):
                raise ValueError(f"Winner lock mismatch: {block}")
        held = read(output / "heldout" / f"{block}.json")
        if held["valid"]:
            values = [case for batch in held["batches"] for case in batch["cases"]]
            labels = [f"{seed}/{i}" for seed in protocol["provenance"]["reserved_seeds"] for i in range(8)]
            if [c["landscape"] for c in values] != labels or any(
                len(c["queries"]) != c["query_count"] or c["query_count"] > protocol["query_budget"]
                or c["solver_seed"] != protocol["heldout_solver_seed"] for c in values
            ):
                raise ValueError(f"Invalid held-out trace for {block}")
            recomputed = 1 / (1 + sum(c["objective_value"] for c in values) / 64)
            if not math.isclose(held["fitness"], recomputed, abs_tol=1e-12):
                raise ValueError(f"Held-out fitness differs from raw evidence for {block}")
        elif held["fitness"] != 0:
            raise ValueError(f"Invalid held-out result should have score zero: {block}")
        sample = by_block[block]
        first, end = sample[PROBES - 1]["best_so_far"], sample[-1]["best_so_far"]
        meta = records[0]
        result.append({
            "block": block, **{k: meta[k] for k in ("parent", "repetition", "arm")},
            "heldout_fitness": held["fitness"], "heldout_valid": int(held["valid"]),
            "search_winner_valid": int(top is not None), "best_search_fitness": end,
            "search_minus_heldout_if_valid": end - held["fitness"] if held["valid"] else None,
            "best_at_9": first, "increment_after_9": end - first,
            "winning_call": locked["call"] if locked else None,
            "winning_phase": locked["phase"] if locked else None,
            "winning_representation": locked["representation"] if locked else None,
            "winning_source": locked["source"] if locked else None,
            "mean_positive_gain_per_attempt": statistics.mean(r["positive_gain"] for r in sample),
            "improvement_rate_per_attempt": statistics.mean(r["improved"] for r in sample),
            "validity_rate_per_attempt": statistics.mean(r["valid"] for r in sample),
            "provider_failures": sum(r["provider_failure"] for r in sample),
        })
    return sorted(result, key=lambda r: (r["parent"], r["repetition"], ARMS.index(r["arm"])))


def paired(run_table):
    by_block = {r["block"]: r for r in run_table}
    evidence, contrasts = [], []
    fields = ("heldout_fitness", "best_search_fitness", "mean_positive_gain_per_attempt",
              "best_at_9", "increment_after_9")
    for metric, reference in itertools.product(fields, ("modular-only", "original-only", "random")):
        differences = []
        for parent in GRID_BINDINGS:
            reps = sorted(r["repetition"] for r in run_table if r["parent"] == parent and r["arm"] == "ers")
            if reps != [1, 2, 3]:
                raise ValueError(f"Incomplete matched repetitions for {parent}")
            pairs = [(by_block[block_id(parent, rep, "ers")][metric],
                      by_block[block_id(parent, rep, reference)][metric]) for rep in reps]
            delta = [a - b for a, b in pairs]
            parent_mean = statistics.mean(delta)
            differences.append(parent_mean)
            evidence.append({
                "metric": metric, "reference": reference, "parent": parent,
                "ers_mean": statistics.mean(a for a, _ in pairs),
                "reference_mean": statistics.mean(b for _, b in pairs),
                **{f"difference_r{rep}": value for rep, value in zip(reps, delta)},
                "mean_difference": parent_mean,
            })
        n = len(differences)
        boot = sorted(sum(sample) / n for sample in itertools.product(differences, repeat=n))
        for row in evidence[-n:]:
            row["estimate_without_this_parent"] = (sum(differences) - row["mean_difference"]) / (n - 1)
        loo = [r["estimate_without_this_parent"] for r in evidence[-n:]]
        contrasts.append({
            "metric": metric, "reference": reference,
            "primary": metric == "heldout_fitness" and reference == "modular-only",
            "mean_ers_minus_reference": statistics.mean(differences),
            "parent_bootstrap_p025": quantile(boot, .025), "parent_bootstrap_p975": quantile(boot, .975),
            "leave_one_parent_out_min": min(loo), "leave_one_parent_out_max": max(loo),
            "parents_improved": sum(d > 1e-12 for d in differences),
            "parents_tied": sum(abs(d) <= 1e-12 for d in differences),
        })
    return evidence, contrasts


def curves(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"], row["call"]].append(row["best_so_far"])
    return [
        {"arm": arm, "call": call, "mean_best_search_fitness": statistics.mean(scores)}
        for (arm, call), scores in sorted(groups.items())
    ]


def selection_diagnostics(output, protocol, blocks):
    choices, summaries = [], []
    for parent in GRID_BINDINGS:
        selections = []
        for repetition in (1, 2, 3):
            block = block_id(parent, repetition, "ers")
            ers = blocks[block]
            chosen, probes = select_representation(ers[:PROBES], protocol["ers_tie_order_by_block"][block])
            if read(output / "decisions" / f"{block}.json") != {"representation": chosen, "probe_means": probes}:
                raise ValueError(f"ERS decision record changed: {block}")
            baseline = [
                r for arm in ARMS if arm != "ers"
                for r in blocks[block_id(parent, repetition, arm)][PROBES:]
            ]
            estimates = {v: [r["positive_gain"] for r in baseline if r["representation"] == v] for v in VARIANTS}
            independent = {v: statistics.mean(g) if g else None for v, g in estimates.items()}
            best = max(independent.values()) if all(v is not None for v in independent.values()) else None
            followup = statistics.mean(r["positive_gain"] for r in ers[PROBES:])
            choices.append({
                "parent": parent, "repetition": repetition, "selected": chosen,
                **{f"probe_mean_{v}": probes[v] for v in VARIANTS},
                "selected_probe_mean": probes[chosen], "selected_followup_mean": followup,
                "followup_minus_probe": followup - probes[chosen],
                **{f"independent_later_mean_{v}": independent[v] for v in VARIANTS},
                **{f"independent_later_count_{v}": len(estimates[v]) for v in VARIANTS},
                "selected_matches_independent_best": None if best is None else abs(independent[chosen] - best) <= 1e-12,
            })
            selections.append(chosen)
        summaries.append({
            "parent": parent, **{f"repetition_{n}": v for n, v in enumerate(selections, 1)},
            "same_all_repetitions": len(set(selections)) == 1, "distinct": len(set(selections)),
        })
    probe_centered, followup_centered = [], []
    for parent in GRID_BINDINGS:
        group = [r for r in choices if r["parent"] == parent]
        x = [r["selected_probe_mean"] for r in group]
        y = [r["selected_followup_mean"] for r in group]
        probe_centered.extend(v - statistics.mean(x) for v in x)
        followup_centered.extend(v - statistics.mean(y) for v in y)
    predictor = (statistics.correlation(probe_centered, followup_centered)
                 if statistics.pvariance(probe_centered) and statistics.pvariance(followup_centered) else None)
    return choices, summaries, {
        "selected_frequencies": Counter(r["selected"] for r in choices),
        "parents_with_same_selection_all_repetitions": sum(r["same_all_repetitions"] for r in summaries),
        "within_parent_probe_followup_correlation": predictor,
        "mean_followup_minus_probe": statistics.mean(r["followup_minus_probe"] for r in choices),
        "independent_baseline_agreement_cases_available": sum(
            r["selected_matches_independent_best"] is not None for r in choices
        ),
        "independent_baseline_agreement_count": sum(bool(r["selected_matches_independent_best"]) for r in choices),
    }


def overall(rows, runs):
    results = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        blocks = [row for row in runs if row["arm"] == arm]
        inputs = sum(r["input_tokens"] for r in group)
        outputs = sum(r["output_tokens"] for r in group)
        tokens = sum(r["reported_tokens"] for r in group)
        providers = sum(r["provider_failure"] for r in group)
        valid = sum(r["valid"] for r in group)
        gaps = [r["search_minus_heldout_if_valid"] for r in blocks if r["heldout_valid"]]
        results.append({
            "arm": arm, "attempts": len(group), "runs": len(blocks), "provider_failures": providers,
            "invalid_returned_offspring": len(group) - providers - valid,
            "validity_rate_per_attempt": valid / len(group),
            "validity_rate_per_response": valid / (len(group) - providers) if len(group) > providers else None,
            "improvement_rate_per_attempt": statistics.mean(r["improved"] for r in group),
            "mean_positive_gain_per_attempt": statistics.mean(r["positive_gain"] for r in group),
            "mean_best_search_fitness": statistics.mean(r["best_search_fitness"] for r in blocks),
            "mean_locked_heldout_fitness": statistics.mean(r["heldout_fitness"] for r in blocks),
            "mean_search_minus_heldout_valid_winners": statistics.mean(gaps) if gaps else None,
            "heldout_valid_winners": len(gaps), "no_valid_search_winner": sum(not r["search_winner_valid"] for r in blocks),
            "best_search_mean_at_9": statistics.mean(r["best_at_9"] for r in blocks),
            "mean_increment_after_9": statistics.mean(r["increment_after_9"] for r in blocks),
            "input_tokens": inputs, "output_tokens": outputs, "reported_tokens": tokens,
            "requests_with_usage": sum(r["usage_present"] for r in group),
            "estimated_api_cost_usd": (inputs * INPUT_USD + outputs * OUTPUT_USD) / 1e6,
            "positive_gain_per_1k_reported_tokens": 1000 * sum(r["positive_gain"] for r in group) / tokens if tokens else None,
        })
    return results


def qualitative_candidates(rows, runs):
    examples = {r["position"]: r for r in rows}
    paths = {str(Path(row["record"]).parent / "offspring.py"): position for position, row in examples.items()}
    selected = []
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm and r["valid"]]
        ordered = sorted((r for r in group if r["improved"]), key=lambda r: r["raw_gain"])
        if ordered:
            selected.append(("middle_success", ordered[len(ordered) // 2]))
        if group:
            selected.append(("largest_valid_regression", min(group, key=lambda r: r["raw_gain"])))
        winning = [r for r in runs if r["arm"] == arm and r["heldout_valid"]]
        if winning:
            best = max(winning, key=lambda r: r["heldout_fitness"])
            selected.append(("best_locked_heldout", examples[paths[best["winning_source"]]]))
        invalid = next((r for r in rows if r["arm"] == arm and r["status"] == "invalid"), None)
        if invalid:
            selected.append(("invalid_example", invalid))
    return [{"reason": reason, **{k: row[k] for k in (
        "arm", "parent", "repetition", "call", "phase", "representation", "status",
        "parent_fitness", "offspring_fitness", "raw_gain", "record",
    )}} for reason, row in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    protocol, completed, rows, blocks, winners = gather(args.run)
    table = run_scores(args.run, protocol, rows, blocks, winners)
    parent, contrasts = paired(table)
    curve_data = curves(rows)
    choices, consistency, diagnostic = selection_diagnostics(args.run, protocol, blocks)
    summary = overall(rows, table)
    examples = qualitative_candidates(rows, table)
    destination = args.run / "analysis"
    destination.mkdir(exist_ok=True)
    for name, values in (
        ("attempts", rows), ("runs", table), ("overall", summary), ("paired-by-parent", parent),
        ("paired-contrasts", contrasts), ("search-curves", curve_data), ("ers-selections", choices),
        ("ers-selection-consistency", consistency), ("qualitative-review-candidates", examples),
    ):
        if values:
            write_csv(destination / f"{name}.csv", values)
    ers_runs = [r for r in table if r["arm"] == "ers"]
    diagnostic.update(
        ers_winning_phase=Counter(r["winning_phase"] or "no_valid_offspring" for r in ers_runs),
        actual_attempts=len(rows),
        project_reported_input_tokens=sum(r["input_tokens"] for r in rows),
        project_reported_output_tokens=sum(r["output_tokens"] for r in rows),
        project_reported_total_tokens=sum(r["reported_tokens"] for r in rows),
        requests_with_token_usage=sum(r["usage_present"] for r in rows),
        estimated_api_cost_usd=sum(r["estimated_api_cost_usd"] for r in summary),
        provider_seconds=sum(r["response_seconds"] for r in rows),
        elapsed_wall_clock_seconds=datetime.fromisoformat(completed["completed_utc"]).timestamp() - rows[0]["started_at"],
    )
    save(destination / "diagnostics.json", diagnostic)
    plot_results(destination, curve_data, parent, contrasts)
    print(destination)


if __name__ == "__main__":
    main()
