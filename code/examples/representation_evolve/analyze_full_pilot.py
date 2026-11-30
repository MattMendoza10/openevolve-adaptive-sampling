"""Audit and summarize a complete, balanced Stage 1 live pilot."""

import argparse
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from .analyze import load_trials, plot, summarize, write_csv
from .evaluate import QUERY_LIMIT, landscapes as benchmark_landscapes
from .run_pilot import request
from .variants import GRID_BINDINGS, VARIANTS

# Standard Gemini 3.5 Flash-Lite list rates per million billable tokens.
# https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite
INPUT_USD = 0.30
OUTPUT_USD = 2.50


def validate(run, rows):
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["settings"]["mode"] != "pilot":
        raise ValueError("Expected a live pilot manifest")
    if set(manifest["parents"]) != set(GRID_BINDINGS):
        raise ValueError("Unexpected parent set")
    for parent, info in manifest["parents"].items():
        if not info["eligible"] or set(info["variants"]) != set(VARIANTS):
            raise ValueError(f"Parent is missing eligible variants: {parent}")
        if any(not v["equivalence"]["passed"] for v in info["variants"].values()):
            raise ValueError(f"Unverified variants for {parent}")

    expected = Counter(itertools.product(GRID_BINDINGS, VARIANTS, range(1, 11)))
    observed = Counter((r["parent"], r["representation"], r["repetition"]) for r in rows)
    if observed != expected:
        raise ValueError(f"Expected {sum(expected.values())} unique scheduled trials, found {len(rows)}")
    if any(row["status"] == "provider_error" for row in rows):
        raise ValueError("Provider failures left scheduled mutation trials incomplete")

    settings = manifest["settings"]
    query_counts = Counter()
    errors = Counter()
    sources = {variant: set() for variant in VARIANTS}
    behaviors = {variant: set() for variant in VARIANTS}
    return_gaps = {variant: Counter() for variant in VARIANTS}
    landscapes = [f'{settings["search_landscape"]}/{index}' for index in range(8)]
    for row in rows:
        record_path = run / row["record"]
        record = json.loads(record_path.read_text())
        parent, variant = row["parent"], row["representation"]
        parent_source = (run / "parents" / parent / f"{variant}.py").read_text()
        parameters = {
            **{key: settings[key] for key in ("model", "temperature", "max_tokens")},
            "messages": request(parent_source),
        }
        responses = sorted(record_path.parent.glob("attempt-*.response.json"))
        requests = sorted(record_path.parent.glob("attempt-*.request.json"))
        if not row["gemini_calls"] == len(requests) == len(responses):
            raise ValueError(f"Incomplete request journal: {row['record']}")
        if any(json.loads(path.read_text()) != parameters for path in requests):
            raise ValueError(f"Unexpected prompt or model settings: {row['record']}")
        if row["status"] == "valid":
            cases = record["evaluation"]["cases"]
            if [case["landscape"] for case in cases] != landscapes or any(
                case["solver_seed"] != settings["solver_seeds"][0] for case in cases
            ):
                raise ValueError(f"Unexpected evaluation settings: {row['record']}")
            source = (record_path.parent / "offspring.py").read_bytes()
            trace = [(case["queries"], case["returned"]) for case in cases]
            sources[variant].add(hashlib.sha256(source).hexdigest())
            behaviors[variant].add(hashlib.sha256(json.dumps(trace).encode()).hexdigest())
            with_return_gap = False
            for (_, objective), case in zip(benchmark_landscapes(settings["search_landscape"]), cases):
                n = case["query_count"]
                if not n == len(case["queries"]) <= QUERY_LIMIT:
                    raise ValueError(f"Invalid trace at {row['record']}")
                query_counts[n] += 1
                returned_value = objective(*case["returned"])
                if not math.isclose(returned_value, case["objective_value"], abs_tol=1e-12):
                    raise ValueError(f"Returned objective disagrees with the trace: {row['record']}")
                if n and min(objective(*point) for point in case["queries"]) < returned_value - 1e-12:
                    return_gaps[variant]["cases_returned_worse_than_best_query"] += 1
                    with_return_gap = True
            if with_return_gap:
                return_gaps[variant]["offspring_with_at_least_one_return_gap"] += 1
        else:
            error = record["evaluation"]["error"]
            errors[(row["representation"], error["type"], error["message"])] += 1
    distinct = {variant: {"source": len(sources[variant]), "query_and_return_trace": len(behaviors[variant])}
                for variant in VARIANTS}
    return query_counts, errors, distinct, return_gaps


def quantile(values, probability):
    index = probability * (len(values) - 1)
    lower = int(index)
    upper = math.ceil(index)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def representation_stats(rows):
    result = []
    for variant in VARIANTS:
        group = [r for r in rows if r["representation"] == variant]
        valid = [r for r in group if r["status"] == "valid"]
        gains = sorted(r["positive_gain"] for r in group)
        signed = sorted(r["raw_gain"] for r in valid)
        by_parent = [[r["positive_gain"] for r in group if r["parent"] == parent]
                     for parent in GRID_BINDINGS]
        lower_nine = [g for pool in by_parent for g in sorted(pool)[:-1]]
        total_gain = sum(gains)
        attempts = sum(r["gemini_calls"] for r in group)
        input_tokens = sum(r["input_tokens"] or 0 for r in group)
        output_tokens = sum(r["output_tokens"] or 0 for r in group)
        tokens = sum(r["total_tokens"] or 0 for r in group)
        result.append({
            "representation": variant,
            "trials": len(group),
            "valid": len(valid),
            "improved": sum(r["improved"] for r in group),
            "valid_rate": len(valid) / len(group),
            "improvement_rate": sum(r["improved"] for r in group) / len(group),
            "mean_positive_gain": statistics.mean(gains),
            "median_positive_gain": statistics.median(gains),
            "positive_gain_variance": statistics.variance(gains),
            "mean_signed_gain_valid": statistics.mean(signed) if signed else None,
            "median_signed_gain_valid": statistics.median(signed) if signed else None,
            "signed_gain_valid_variance": statistics.variance(signed) if len(signed) > 1 else None,
            "signed_gain_valid_q1": quantile(signed, .25) if signed else None,
            "signed_gain_valid_q3": quantile(signed, .75) if signed else None,
            "best_offspring_fitness": max((r["offspring_fitness"] for r in valid), default=None),
            "best_gain": max(gains),
            "top_one_share_of_positive_gain": gains[-1] / total_gain if total_gain else None,
            "top_five_share_of_positive_gain": sum(gains[-5:]) / total_gain if total_gain else None,
            "mean_drop_top_five": statistics.mean(gains[:-5]),
            "mean_drop_best_per_parent": statistics.mean(lower_nine),
            "gemini_calls": attempts,
            "requests_with_usage": sum(r["requests_with_usage"] for r in group),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reported_tokens": tokens,
            "positive_gain_per_call": total_gain / attempts,
            "positive_gain_per_1k_tokens": 1000 * total_gain / tokens if tokens else None,
            "logged_usage_list_price_usd": (input_tokens * INPUT_USD + output_tokens * OUTPUT_USD) / 1e6,
        })
    return result


def paired_contrasts(summary):
    fields = ("mean_positive_gain", "improvement_rate", "valid_rate")
    matches = {(r["parent"], r["representation"]): r for r in summary}
    contrasts = []
    for field in fields:
        for a, b in (("modular", "original"), ("explicit", "original"), ("modular", "explicit")):
            differences = [matches[parent, a][field] - matches[parent, b][field]
                           for parent in GRID_BINDINGS]
            n = len(differences)
            # Enumerate the entire empirical parent-level bootstrap distribution.
            bootstrap = sorted(sum(sample) / n for sample in itertools.product(differences, repeat=n))
            jackknife = [(sum(differences) - difference) / (n - 1) for difference in differences]
            contrasts.append({
                "metric": field, "representation": a, "reference": b, "parent_pairs": n,
                "mean_difference": statistics.mean(differences),
                "parent_bootstrap_p025": quantile(bootstrap, .025),
                "parent_bootstrap_p975": quantile(bootstrap, .975),
                "leave_one_parent_out_min": min(jackknife),
                "leave_one_parent_out_max": max(jackknife),
                "parent_wins": sum(d > 1e-12 for d in differences),
                "parent_ties": sum(abs(d) <= 1e-12 for d in differences),
                "parent_losses": sum(d < -1e-12 for d in differences),
            })
    return contrasts


def parent_winners(summary):
    matches = {(r["parent"], r["representation"]): r for r in summary}
    fields = ("mean_positive_gain", "improvement_rate", "best_offspring_fitness")
    winners = []
    for parent in GRID_BINDINGS:
        row = {"parent": parent}
        for field in fields:
            values = {v: matches[parent, v][field] for v in VARIANTS}
            row.update({f"{v}_{field}": value for v, value in values.items()})
            best = max((value for value in values.values() if value is not None), default=None)
            row[f"highest_{field}"] = "|".join(
                v for v, value in values.items()
                if best is not None and value is not None and abs(value - best) <= 1e-12
            )
        winners.append(row)
    return winners


def examples(rows):
    chosen = []
    for variant in VARIANTS:
        candidates = sorted((r for r in rows if r["representation"] == variant
                             and r["status"] == "valid"), key=lambda r: r["raw_gain"])
        improved = [r for r in candidates if r["improved"]]
        if improved:
            chosen.append(dict(improved[len(improved) // 2], example="middle_improved_trial"))
            chosen.append(dict(improved[-1], example="largest_gain"))
        if candidates and candidates[0]["raw_gain"] < 0:
            chosen.append(dict(candidates[0], example="largest_valid_regression"))
    invalid = [r for r in rows if r["status"] == "invalid"]
    for error in sorted({r["evaluation_error"] for r in invalid}):
        chosen.append(dict(next(r for r in invalid if r["evaluation_error"] == error),
                           example="invalid_example"))
    return [{key: row[key] for key in (
        "example", "parent", "representation", "repetition", "status", "parent_fitness",
        "offspring_fitness", "raw_gain", "evaluation_error", "record",
    )} for row in chosen]


def distribution_plot(output, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for variant, color in zip(VARIANTS, ("#395a86", "#b64a2c", "#247957")):
        group = [r for r in rows if r["representation"] == variant]
        collections = (sorted(r["positive_gain"] for r in group),
                       sorted(r["raw_gain"] for r in group if r["status"] == "valid"))
        for axis, values in zip(axes, collections):
            if values:
                axis.step([values[0], *values], [i / len(values) for i in range(len(values) + 1)],
                          where="post", label=variant, color=color)
    axes[0].set_xlabel("Positive gain (zero for invalid or non-improving trials)")
    axes[1].set_xlabel("Signed fitness change (valid offspring)")
    for axis in axes:
        axis.set_ylabel("Fraction at or below gain")
        axis.axvline(0, color="grey", linewidth=0.7)
        axis.grid(alpha=0.2)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(output / "gain-distributions.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = load_trials(args.run)
    try:
        counts, errors, distinct, return_gaps = validate(args.run, rows)
    except ValueError as error:
        parser.error(str(error))
    output = args.run / "analysis"
    output.mkdir(exist_ok=True)
    by_parent = summarize(rows)
    write_csv(output / "trials.csv", rows)
    write_csv(output / "by-parent.csv", by_parent)
    write_csv(output / "overall.csv", representation_stats(rows))
    write_csv(output / "paired-contrasts.csv", paired_contrasts(by_parent))
    write_csv(output / "parent-winners.csv", parent_winners(by_parent))
    selected = examples(rows)
    if selected:
        write_csv(output / "qualitative-examples.csv", selected)
    audit = {
        "completed_trials": len(rows),
        "query_counts_for_valid_cases": dict(sorted(counts.items())),
        "distinct_valid_offspring_per_representation": distinct,
        "return_gap_diagnostics": return_gaps,
        "invalid_errors": [{"representation": variant, "type": kind, "message": message, "count": n}
                           for (variant, kind, message), n in sorted(errors.items())],
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    plot(output, rows, by_parent, scripted=False)
    distribution_plot(output, rows)
    print(output)


if __name__ == "__main__":
    main()
