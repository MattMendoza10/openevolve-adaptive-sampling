"""Produce supplemental Stage 2 statistics from saved evidence, without writing into the run."""

import argparse
import itertools
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

from .analyze import write_csv
from .analyze_full_pilot import quantile
from .analyze_selection import curves, gather, overall, paired, run_scores, selection_diagnostics
from .run_pilot import read, save
from .variants import GRID_BINDINGS

FIELDS = (
    "mean_positive_gain_per_attempt", "best_search_fitness", "heldout_fitness",
    "improvement_rate_per_attempt", "validity_rate_per_attempt", "search_minus_heldout_if_valid",
    "best_at_9", "increment_after_9",
)


def mean_interval(parent_values):
    n = len(parent_values)
    draws = sorted(sum(sample) / n for sample in itertools.product(parent_values, repeat=n))
    return quantile(draws, .025), quantile(draws, .975)


def describe_metrics(runs, attempts, arms):
    summaries, means, maxima = [], [], []
    for arm in arms:
        from_arm = [r for r in runs if r["arm"] == arm]
        best = max((r for r in attempts if r["arm"] == arm and r["valid"]),
                   key=lambda r: r["offspring_fitness"])
        for field in FIELDS:
            pool = [r[field] for r in from_arm if r[field] is not None]
            if len(pool) != len(from_arm):
                # Invalid held-out scores are already included via a zero floor;
                # this descriptive gap only uses valid search/holdout pairs.
                if field != "search_minus_heldout_if_valid":
                    raise ValueError(f"Missing outcome for {arm}/{field}")
            groups = defaultdict(list)
            for row in from_arm:
                if row[field] is not None:
                    groups[row["parent"]].append(row[field])
            parent_means = [stats.mean(group) for group in groups.values()]
            low, high = mean_interval(parent_means) if len(parent_means) > 1 else (None, None)
            summaries.append({
                "arm": arm, "metric": field, "mean_of_runs": stats.mean(pool),
                "sd_across_runs": stats.stdev(pool), "parent_bootstrap_low": low, "parent_bootstrap_high": high,
                "minimum_run": min(pool), "maximum_run": max(pool), "n_runs": len(pool), "n_parents": len(parent_means),
            })
            means += [{"arm": arm, "parent": name, "metric": field, "mean": stats.mean(values)}
                      for name, values in groups.items()]
        held = max(from_arm, key=lambda r: r["heldout_fitness"])
        maxima.append({
            "arm": arm, "max_offspring_search_fitness": best["offspring_fitness"],
            "max_search_attempt": best["position"], "max_locked_heldout_fitness": held["heldout_fitness"],
            "max_heldout_winner_source": held["winning_source"],
        })
    return summaries, means, maxima


def audit_responses(run, rows, scores, winners):
    ids = set()
    errors, allocation, phases = Counter(), Counter(), Counter()
    scenarios = Counter()
    for row in rows:
        path = run / row["record"]
        response = read(path.parent / "response.json")
        record = read(path)
        raw = response.get("raw_response") or {}
        if raw and raw.get("model") != "gemini-3.5-flash-lite":
            raise ValueError(f"Unexpected model at {path}")
        if token := raw.get("id"):
            if token in ids:
                raise ValueError(f"Duplicated provider ID at {path}")
            ids.add(token)
        if record["status"] == "invalid":
            error = record["evaluation"]["error"]
            errors[row["arm"], error["type"]] += 1
        allocation[row["arm"], row["phase"], row["representation"]] += 1
        phases[row["arm"], row["phase"], row["status"]] += 1
        scenarios[row["arm"], row["parent"], row["repetition"]] += 1
    assert len(scenarios) == len(winners) == len(scores) == 72
    assert set(scenarios.values()) == {30}
    assert {path.stem for path in (run / "heldout").glob("*.json")} == set(winners)
    assert len(ids) == 2160
    return {
        "unique_provider_response_ids": len(ids),
        "attempts": len(rows),
        "runs": len(scenarios),
        "heldout_scores": len(winners),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "attempts_per_arm": dict(Counter(r["arm"] for r in rows)),
        "representation_allocations": [{"arm": a, "phase": p, "representation": v, "n": n}
                                       for (a, p, v), n in sorted(allocation.items())],
        "phase_statuses": [{"arm": a, "phase": p, "status": s, "n": n}
                           for (a, p, s), n in sorted(phases.items())],
        "invalid_error_types": [{"arm": a, "type": e, "n": n} for (a, e), n in sorted(errors.items())],
    }


def exploratory(runs, rows, choices):
    phases = []
    for phase in ("probe", "followup"):
        group = [r for r in rows if r["arm"] == "ers" and r["phase"] == phase]
        phases.append({
            "phase": phase, "attempts": len(group), "improvement_rate": stats.mean(r["improved"] for r in group),
            "validity_rate": stats.mean(r["valid"] for r in group),
            "mean_positive_gain": stats.mean(r["positive_gain"] for r in group),
            "winning_offspring": sum(r["winning_phase"] == phase for r in runs if r["arm"] == "ers"),
        })
    repeats = []
    for rep in (1, 2, 3):
        for arm in ("original-only", "modular-only", "random", "ers"):
            group = [r for r in runs if r["arm"] == arm and r["repetition"] == rep]
            repeats.append({"repetition": rep, "arm": arm, "mean_heldout": stats.mean(r["heldout_fitness"] for r in group),
                            "mean_search": stats.mean(r["best_search_fitness"] for r in group)})
    lookup = {(r["parent"], r["arm"], r["repetition"]): r for r in runs}
    deltas = [lookup[p, "ers", r]["heldout_fitness"] - lookup[p, "modular-only", r]["heldout_fitness"]
              for p in GRID_BINDINGS for r in (1, 2, 3)]
    # Within-parent association removes the overall difficulty differences across parent solvers.
    search, holdout = [], []
    for parent in GRID_BINDINGS:
        group = [r for r in runs if r["parent"] == parent]
        sx, hx = ([r[k] for r in group] for k in ("best_search_fitness", "heldout_fitness"))
        search.extend(v - stats.mean(sx) for v in sx)
        holdout.extend(v - stats.mean(hx) for v in hx)
    mod_minus_orig = []
    for parent in GRID_BINDINGS:
        mod_minus_orig.append(stats.mean(
            lookup[parent, "modular-only", r]["mean_positive_gain_per_attempt"]
            - lookup[parent, "original-only", r]["mean_positive_gain_per_attempt"] for r in (1, 2, 3)
        ))
    metrics = {
        "heldout_below_search": sum(r["heldout_fitness"] < r["best_search_fitness"] for r in runs),
        "search_heldout_within_parent_pearson": stats.correlation(search, holdout),
        "primary_pairs_won": sum(x > 0 for x in deltas),
        "primary_pairs_lost": sum(x < 0 for x in deltas),
        "primary_pair_range": [min(deltas), max(deltas)],
        "primary_positive_parent_results": sum(stats.mean(deltas[i:i+3]) > 0 for i in range(0, len(deltas), 3)),
        "stage2_modular_minus_original_gain": stats.mean(mod_minus_orig),
        "stage2_modular_minus_original_gain_parent_interval": mean_interval(mod_minus_orig),
        "mean_selected_probe_gain": stats.mean(r["selected_probe_mean"] for r in choices),
        "mean_selected_followup_gain": stats.mean(r["selected_followup_mean"] for r in choices),
        "selected_probe_outperformed_followup_runs": sum(r["selected_probe_mean"] > r["selected_followup_mean"]
                                                         for r in choices),
        "probe_top_score_ties": sum(sum(abs(r[f"probe_mean_{v}"] - r["selected_probe_mean"]) < 1e-12
                                        for v in ("original", "modular", "explicit")) > 1 for r in choices),
    }
    return phases, repeats, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.run.resolve()):
        parser.error("Use a separate review directory")
    protocol, completed, attempts, blocks, winners = gather(args.run)
    scores = run_scores(args.run, protocol, attempts, blocks, winners)
    parent, contrasts = paired(scores)
    choices, consistency, diagnostics = selection_diagnostics(args.run, protocol, blocks)
    descriptive, parent_means, maxima = describe_metrics(scores, attempts, protocol["arms"])
    summary = overall(attempts, scores)
    phases, repeats, explor = exploratory(scores, attempts, choices)
    from datetime import datetime
    audit = audit_responses(args.run, attempts, scores, winners)
    audit.update(
        wall_seconds_through_heldout=datetime.fromisoformat(completed["completed_utc"]).timestamp()
        - attempts[0]["started_at"],
        provider_seconds=sum(r["response_seconds"] for r in attempts),
        input_tokens=sum(r["input_tokens"] for r in attempts),
        output_tokens=sum(r["output_tokens"] for r in attempts),
        reported_tokens=sum(r["reported_tokens"] for r in attempts),
        priced_cost_usd=sum(r["estimated_api_cost_usd"] for r in summary),
        requests_with_usage=sum(r["usage_present"] for r in attempts),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("overall", summary), ("strategy-statistics", descriptive), ("observed-maxima", maxima),
        ("per-parent-means", parent_means),
        ("paired-contrasts", contrasts), ("paired-by-parent", parent), ("runs", scores),
        ("search-curves", curves(attempts)), ("ers-selections", choices), ("ers-consistency", consistency),
        ("ers-phases", phases), ("by-repetition", repeats),
    ):
        write_csv(args.output / f"{name}.csv", values)
    save(args.output / "completion-audit.json", audit)
    save(args.output / "ers-diagnostics.json", dict(diagnostics, **explor))
    print(args.output)


if __name__ == "__main__":
    main()
