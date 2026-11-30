"""Export Stage 1 trial diagnostics and paired comparisons."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .variants import VARIANTS


def average(values):
    return statistics.mean(values) if values else None


def load_trials(output):
    rows = []
    for record_path in sorted((output / "trials").glob("*/record.json")):
        record = json.loads(record_path.read_text())
        responses = [
            json.loads(path.read_text())
            for path in sorted(record_path.parent.glob("attempt-*.response.json"))
        ]
        usages = [response["usage"] for response in responses if response.get("usage")]
        evaluation = record["evaluation"] or {}
        row = {
            "parent": record["parent"], "parent_id": record["parent_id"],
            "representation": record["representation"], "repetition": record["repetition"],
            "status": record["status"], "parent_fitness": record["parent_fitness"],
            "offspring_fitness": record["offspring_fitness"], "raw_gain": record["raw_gain"],
            "positive_gain": record["positive_gain"], "improved": record["improved"],
            "gemini_calls": record["gemini_calls"], "requests_with_usage": len(usages),
            "input_tokens": sum(usage.get("prompt_tokens") or 0 for usage in usages) if usages else None,
            "output_tokens": sum(usage.get("completion_tokens") or 0 for usage in usages) if usages else None,
            "total_tokens": sum(usage.get("total_tokens") or 0 for usage in usages) if usages else None,
            "provider_error_attempts": sum("provider_error" in response for response in responses),
            "generation_seconds": sum(response["seconds"] for response in responses),
            "evaluation_seconds": evaluation.get("seconds"),
            "evaluation_error": (evaluation.get("error") or {}).get("type"),
            "modified_lines_added_or_removed": record["modification_lines"],
            "solver_seed": record["solver_seed"], "landscape_seed": record["landscape_seed"],
            "record": str(record_path.relative_to(output)),
        }
        modifiers = record["offspring_characteristics"] or {}
        for field, value in record["representation_characteristics"].items():
            row["parent_" + field] = value
            row["offspring_" + field] = modifiers.get(field)
        rows.append(row)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["parent"], row["representation"]].append(row)
    summary = []
    for (parent, variant), group in sorted(groups.items()):
        completed = [row for row in group if row["status"] != "provider_error"]
        valid = [row for row in group if row["status"] == "valid"]
        gains = [row["positive_gain"] for row in completed]
        raw_gains = [row["raw_gain"] for row in valid]
        attempts = sum(row["gemini_calls"] for row in group)
        total_tokens = sum(row["total_tokens"] or 0 for row in group)
        token_logs = [row for row in completed if row["total_tokens"] is not None]
        summary.append({
            "parent": parent, "representation": variant, "trials": len(group),
            "completed_trials": len(completed), "provider_failed_trials": len(group) - len(completed),
            "provider_error_attempts": sum(row["provider_error_attempts"] for row in group),
            "valid_offspring": len(valid), "improved_offspring": sum(bool(row["improved"]) for row in valid),
            "valid_rate": len(valid) / len(completed) if completed else None,
            "improvement_rate": average([int(row["improved"]) for row in completed]),
            "mean_positive_gain": average(gains),
            "raw_gain_variance": statistics.variance(raw_gains) if len(raw_gains) > 1 else None,
            "best_offspring_fitness": max((row["offspring_fitness"] for row in valid), default=None),
            "gemini_calls": attempts, "input_tokens": sum(row["input_tokens"] or 0 for row in group),
            "output_tokens": sum(row["output_tokens"] or 0 for row in group), "total_tokens": total_tokens,
            "positive_gain_per_gemini_call": sum(gains) / attempts if attempts else None,
            "positive_gain_per_reported_token": (
                sum(gains) / total_tokens if total_tokens and len(token_logs) == len(completed) else None
            ),
        })
    return summary


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output, rows, summary, scripted):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parents = sorted({row["parent"] for row in rows})
    lookup = {(row["parent"], row["representation"]): row for row in summary}
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    colors = ("#395a86", "#b64a2c", "#247957")
    fields = (
        ("mean_positive_gain", "Mean positive gain per mutation"),
        ("improvement_rate", "Fraction improving the parent"),
        ("valid_rate", "Fraction of valid offspring"),
    )
    for axis, (field, label) in zip(axes, fields):
        for index, parent in enumerate(parents):
            values = [lookup.get((parent, name), {}).get(field) for name in VARIANTS]
            axis.plot(range(len(VARIANTS)), [float("nan") if v is None else v for v in values],
                      marker="o", label=parent, color=plt.get_cmap("tab10")(index))
        axis.set_xticks(range(len(VARIANTS)), VARIANTS)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.2)
    axes[-1].legend(loc="best", fontsize=8)
    figure.suptitle("Scripted diagnostics" if scripted else "Representation comparison by parent")
    figure.tight_layout()
    figure.savefig(output / "paired-comparison.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(parents), figsize=(max(4, 2.9 * len(parents)), 4.2),
                                sharey=True, squeeze=False)
    for axis, parent in zip(axes[0], parents):
        for i, (variant, color) in enumerate(zip(VARIANTS, colors)):
            trials = [row for row in rows if row["parent"] == parent and row["representation"] == variant]
            for row in trials:
                value = row["raw_gain"]
                if value is not None:
                    offset = (row["repetition"] % 5 - 2) * 0.045
                    axis.scatter(i + offset, value, color=color, s=20, alpha=0.75)
        axis.axhline(0, color="grey", linewidth=0.8)
        axis.set_xticks(range(len(VARIANTS)), VARIANTS, rotation=22)
        axis.set_title(parent)
    axes[0, 0].set_ylabel("Fitness change from parent (valid offspring)")
    figure.suptitle("Scripted diagnostics" if scripted else "Offspring fitness changes")
    figure.tight_layout()
    figure.savefig(output / "offspring-gains.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    rows = load_trials(args.run)
    if not rows:
        parser.error("No completed trial records found")
    summary = summarize(rows)
    output = args.run / "analysis"
    output.mkdir(exist_ok=True)
    write_csv(output / "trials.csv", rows)
    write_csv(output / "by-parent.csv", summary)
    plot(output, rows, summary, manifest["settings"]["mode"] == "scripted")
    print(output)


if __name__ == "__main__":
    main()
