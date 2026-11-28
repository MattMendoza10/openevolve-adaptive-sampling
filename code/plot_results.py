"""Export OpenEvolve study figures as vector PDFs and 300 dpi PNGs."""

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

INK = "#152A43"
MUTED = "#45586D"
GRID = "#DEE6EE"
BLUE = "#255C95"
TEAL = "#087C78"
ORANGE = "#B84D14"
METHODS = {
    "stock": ("Stock OpenEvolve", BLUE, "-", "o"),
    "fixed": ("Fixed mix", "#6C5AA7", "--", "s"),
    "fixed-exploit": ("Exploit-heavy", TEAL, "--", "s"),
    "fixed-explore": ("Explore-heavy", ORANGE, "-.", "^"),
    "stagnation": ("Stagnation rule", TEAL, "--", "s"),
    "tabular": ("Tabular Q-learning", "#8D5272", ":", "D"),
    "dqn": ("DQN", ORANGE, "-.", "^"),
    "dqn-myopic": ("Myopic DQN", "#687020", (0, (5, 2, 1, 2)), "v"),
}
MIXES = {
    (0.20, 0.70): ("Default (20% explore)", TEAL),
    (0.50, 0.40): ("Explore-heavy (50%)", ORANGE),
    (0.05, 0.85): ("Exploit-heavy (5%)", BLUE),
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 24,
        "figure.facecolor": "white",
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "pdf.fonttype": 42,
    }
)


def read_split(study, split):
    """Group complete score curves by task, method, and seed."""
    attempts = defaultdict(list)
    with (study / split / "curves.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key = (row["task"], row["method"], int(row["seed"]))
            attempts[key].append(row)

    tasks = defaultdict(lambda: defaultdict(dict))
    for (task, method, seed), rows in sorted(attempts.items()):
        if any(row["status"] != "complete" for row in rows):
            warnings.warn(f"Skipping incomplete run {split}/{task}/{method}/{seed}", stacklevel=2)
            continue
        summary = study / split / task / method / str(seed) / "summary.json"
        budget = json.loads(summary.read_text())["budget"]
        curve = sorted((int(row["evaluation"]), float(row["best_score"])) for row in rows)
        if [step for step, _ in curve] != list(range(budget + 1)):
            raise ValueError(f"{split}/{task}/{method}/{seed} must contain evaluations 0–{budget}")
        tasks[task][method][seed] = tuple(score for _, score in curve)
    return tasks


def paired_curves(curves, task, split):
    """Use the same completed seeds and evaluation budget for each method."""
    seeds = sorted(set.intersection(*(set(runs) for runs in curves.values())))
    if not seeds:
        raise ValueError(f"No common completed seeds for {split}/{task}")
    budgets = {len(runs[seed]) - 1 for runs in curves.values() for seed in seeds}
    if len(budgets) != 1:
        raise ValueError(f"Mixed evaluation budgets for {split}/{task}")
    for method, runs in curves.items():
        extra = sorted(set(runs) - set(seeds))
        if extra:
            warnings.warn(f"Skipping unpaired seeds for {split}/{task}/{method}: {extra}", stacklevel=2)
    means = {
        method: tuple(fmean(scores) for scores in zip(*(curves[method][seed] for seed in seeds)))
        for method in METHODS
        if method in curves
    }
    return means, seeds, budgets.pop()


def chart(title, subtitle, *, left=0.14, bottom=0.24, right=0.96, height=7):
    figure, axis = plt.subplots(figsize=(14, height))
    figure.subplots_adjust(left=left, bottom=bottom, right=right, top=0.73)
    figure.text(0.043, 0.925, title, size=31, weight="bold", va="top")
    figure.text(0.043, 0.825, subtitle, size=21, color=MUTED, va="top")
    axis.spines[["top", "right"]].set_visible(False)
    return figure, axis


def evaluation_axis(axis, budget, *, start):
    axis.set(xlabel="Candidate evaluation")
    axis.set_xlim(start - 0.5, budget + 0.5)
    if budget <= 10:
        axis.set_xticks(range(start, budget + 1))
    else:
        locator = MaxNLocator(nbins=8, integer=True)
        margin = (budget - start) / 15
        ticks = [
            int(tick)
            for tick in locator.tick_values(start, budget)
            if start + margin <= tick <= budget - margin
        ]
        axis.set_xticks([start, *ticks, budget])
    axis.tick_params(length=5, pad=8)


def score_plot(task, split, curves, seeds, budget, target=None):
    identical = len(curves) > 1 and len(set(curves.values())) == 1
    phase = "Held-out" if split == "test" else "Development"
    measure = "Mean best-so-far score" if len(seeds) > 1 else "Best-so-far score"
    seed_label = "1 matched seed" if len(seeds) == 1 else f"{len(seeds)} matched seeds"
    subtitle = f"{seed_label} per method · {budget} candidate evaluations per run"
    if identical:
        subtitle += " · All method curves overlap"
    height = 8 if len(curves) > 3 else 7
    figure, axis = chart(
        f"{phase} scores on {task.replace('_', ' ')}", subtitle, bottom=0.27, height=height
    )
    evaluation_axis(axis, budget, start=0)
    axis.set_ylabel(measure)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=0.9)
    values = [value for scores in curves.values() for value in scores]
    if target is not None:
        values.append(target)
        axis.axhline(target, color=MUTED, linestyle=(0, (5, 4)), linewidth=1.6)
        axis.text(
            0.98, target, f"Target {target:.4f}", transform=axis.get_yaxis_transform(),
            ha="right", va="top", color=MUTED, size=17,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    lower, upper = min(values), max(values)
    padding = max(0.012, (upper - lower) * 0.17)
    axis.set_ylim(max(0, lower - padding), upper + padding)

    for method, scores in curves.items():
        label, color, pattern, marker = METHODS[method]
        if identical:
            label = "Shared curve for all methods"
        axis.step(range(budget + 1), scores, where="post", label=label, color=color, lw=3, ls=pattern)
        marks = sorted({0, budget, *range(1, budget, max(1, budget // 7))})
        axis.scatter(marks, [scores[i] for i in marks], s=48, marker=marker, color=color)
        if identical:
            break

    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.025),
        ncol=min(3, len(handles)), frameon=False, fontsize=17,
    )
    return figure


def read_evaluated_steps(study, task, method, seed, budget):
    trace = study / "test" / task / method / str(seed) / "steps.jsonl"
    with trace.open() as source:
        steps = [json.loads(line) for line in source]
    evaluated = [step for step in steps if step["evaluated"]]
    if [step["evaluations"] for step in evaluated] != list(range(1, budget + 1)):
        raise ValueError(f"Expected {budget} evaluated candidates in {trace}")
    return evaluated


def sampling_choices(study, task, methods, seed, budget):
    figure, axis = chart(
        f"Held-out sampling choices on {task.replace('_', ' ')}",
        f"Seed {seed} · Mix chosen before each evaluated candidate",
        left=0.28,
        bottom=0.25,
        height=9 if len(methods) > 4 else 7,
    )
    observed = set()
    for row, method in enumerate(methods):
        blocks = defaultdict(list)
        for step in read_evaluated_steps(study, task, method, seed, budget):
            mix = tuple(round(ratio, 4) for ratio in step["sampling_ratios"])
            blocks[mix].append((step["evaluations"] - 0.47, 0.94))
        observed.update(blocks)
        for mix, intervals in blocks.items():
            _, color = MIXES[mix]
            axis.broken_barh(intervals, (row - 0.34, 0.68), facecolors=color)

    labels = [METHODS[method][0] for method in methods]
    axis.set_yticks(range(len(methods)), labels, fontsize=21)
    axis.set_ylim(len(methods) - 0.5, -0.5)
    evaluation_axis(axis, budget, start=1)
    axis.tick_params(axis="y", length=0, pad=12)
    axis.spines["left"].set_visible(False)
    legend_labels = [label for mix, (label, _) in MIXES.items() if mix in observed]
    legend = [plt.Rectangle((0, 0), 1, 1, color=color) for mix, (_, color) in MIXES.items() if mix in observed]
    figure.legend(
        legend, legend_labels, loc="lower center", bbox_to_anchor=(0.57, 0.02),
        ncol=len(legend), frameon=False, fontsize=17,
    )
    return figure


def first_hit(scores, target):
    return next((index for index, score in enumerate(scores) if score >= target), None)


def figure_legend(figure, handles, labels):
    figure.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.022),
        frameon=False, fontsize=17, ncol=min(3, len(handles)),
    )


def target_by_seed(task, curves, seeds, target):
    figure, axis = chart(
        "Evaluations to target by seed",
        f"Held-out {task} · Prespecified target {target:.4f}",
        left=0.18, bottom=0.25, height=max(7, 3 + len(seeds)),
    )
    bar_height = 0.75 / len(curves)
    hits = [first_hit(scores, target) for runs in curves.values() for scores in runs.values()]
    limit = max((value for value in hits if value is not None), default=1)
    label_gap = max(0.14, limit * 0.015)
    axis.set_xlim(0, max(1, limit) * 1.16)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID)
    rows = list(range(len(seeds)))
    for index, (method, runs) in enumerate(curves.items()):
        label, color, _, _ = METHODS[method]
        for row, seed in zip(rows, seeds):
            y = row + (index - (len(curves) - 1) / 2) * bar_height
            hit = first_hit(runs[seed], target)
            axis.barh(
                y, hit or 0, height=bar_height * 0.80, color=color,
                label=label if row == 0 else None,
            )
            axis.text(
                label_gap + (hit or 0), y, "Miss" if hit is None else str(hit),
                va="center", size=19, color=color,
            )
    axis.set_yticks(rows, [f"Seed {seed}" for seed in seeds], fontsize=21)
    axis.invert_yaxis()
    axis.set_xlabel("Candidate evaluations to first reach target (lower is better)")
    figure_legend(figure, *axis.get_legend_handles_labels())
    return figure


def gains_after_target(task, curves, seeds, target, budget):
    figure, axis = chart(
        "Score gains after reaching the target",
        f"Held-out {task} · Final score minus score at first target hit ({target:.4f})",
        left=0.28, bottom=0.16, right=0.94, height=max(7, 4 + len(curves)),
    )
    gains = []
    for runs in curves.values():
        row = []
        for seed in seeds:
            scores = runs[seed]
            hit = first_hit(scores, target)
            row.append(None if hit is None else scores[-1] - scores[hit])
        gains.append(row)

    maximum = max((gain for row in gains for gain in row if gain is not None), default=0)
    palette = plt.get_cmap("Blues").with_extremes(bad=GRID)
    columns = [index - 0.5 for index in range(len(seeds) + 1)]
    rows = [index - 0.5 for index in range(len(curves) + 1)]
    axis.pcolormesh(
        columns, rows,
        [[float("nan") if gain is None else gain for gain in row] for row in gains],
        cmap=palette, vmin=0, vmax=maximum or 1, shading="flat",
    )
    axis.invert_yaxis()
    for row, values in enumerate(gains):
        for column, gain in enumerate(values):
            label = "Missed target" if gain is None else f"{gain:+.4f}" if gain else "0.0000"
            axis.text(
                column, row, label, ha="center", va="center", size=22,
                color="white" if gain is not None and gain > 0.62 * maximum else INK,
            )

    axis.set_xticks(range(len(seeds)), [f"Seed {seed}" for seed in seeds], fontsize=21)
    axis.set_yticks(
        range(len(curves)), [METHODS[method][0] for method in curves], fontsize=20,
    )
    axis.set_xticks(columns, minor=True)
    axis.set_yticks(rows, minor=True)
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0, pad=12)
    axis.spines[["bottom", "left"]].set_visible(False)
    figure.text(
        0.28, 0.027, f"All final scores measured at evaluation {budget}.",
        size=17, color=MUTED,
    )
    return figure


def switch_timing(study, task, curves, seeds, budget, target):
    events = []
    for method, runs in curves.items():
        method_events = []
        for seed in seeds:
            steps = read_evaluated_steps(study, task, method, seed, budget)
            initial_mix = steps[0]["sampling_ratios"]
            switch = next(
                (s["evaluations"] for s in steps if s["sampling_ratios"] != initial_mix), None
            )
            method_events.append((METHODS[method][0], seed, first_hit(runs[seed], target), switch))
        if any(event[-1] is not None for event in method_events):
            events.extend(method_events)
    if not events:
        return None

    figure, axis = chart(
        "Target hit and first sampling switch",
        f"Held-out {task} · First evaluated candidate using a new mix",
        left=0.32, bottom=0.22, height=max(8, 4 + 0.8 * len(events)),
    )
    limit = max(value for _, _, hit, switch in events for value in (hit, switch) if value is not None)
    axis.set_xlim(0, limit * 1.14)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID)
    for row, (_, _, hit, switch) in enumerate(events):
        if hit is not None and switch is not None:
            axis.hlines(row, hit, switch, color="#BCC9D7", linewidth=3)
        if switch is not None:
            axis.scatter(
                switch, row, marker="D", facecolors="white",
                edgecolors=ORANGE, linewidth=2, s=160,
            )
        if hit is not None:
            axis.scatter(hit, row, color=BLUE, s=92)
        if hit is None or switch is None:
            note = "Target missed" if hit is None else "No switch"
            axis.text(
                0.97, row, note, transform=axis.get_yaxis_transform(),
                ha="right", va="center", size=17,
            )
    axis.set_yticks(
        range(len(events)), [f"{method} · seed {seed}" for method, seed, _, _ in events], fontsize=18
    )
    axis.set_ylim(len(events) - 0.45, -0.55)
    axis.set_xlabel("Candidate evaluation")
    handles = [
        plt.Line2D([], [], color=BLUE, marker="o", linestyle="none", markersize=10),
        plt.Line2D([], [], color=ORANGE, marker="D", markerfacecolor="white", linestyle="none", markersize=10),
    ]
    figure_legend(figure, handles, ["First target hit", "First sampling switch"])
    return figure


def save(figure, output, name):
    figure.savefig(output / f"{name}.pdf")
    figure.savefig(output / f"{name}.png", dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("gemini-pilot.2ve6HF"))
    parser.add_argument("--output", type=Path, default=Path("poster/figures"))
    parser.add_argument("--seed", type=int, help="Held-out seed for the sampling-choice charts")
    parser.add_argument("--tasks", nargs="+", choices=("coverage", "minimize"))
    parser.add_argument("--details", action="store_true", help="Export additional held-out comparisons")
    parser.add_argument(
        "--methods", nargs="+", choices=METHODS, help="Methods to include in held-out charts"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    calibration = args.study / "calibration.json"
    targets = json.loads(calibration.read_text())["tasks"] if calibration.exists() else {}
    plotted = False
    for split, prefix in (("test", "held-out"), ("dev", "development")):
        if not (args.study / split / "curves.csv").exists():
            continue
        for task, task_curves in read_split(args.study, split).items():
            if args.tasks and task not in args.tasks:
                continue
            if split == "test" and args.methods:
                missing = set(args.methods) - task_curves.keys()
                if missing:
                    parser.error(f"No complete {task} runs for {', '.join(sorted(missing))}")
                task_curves = {method: task_curves[method] for method in args.methods}
            curves, seeds, budget = paired_curves(task_curves, task, split)
            target = targets.get(task, {}).get("target") if split == "test" else None
            save(score_plot(task, split, curves, seeds, budget, target), args.output, f"{prefix}-{task}")
            plotted = True
            if split == "test":
                seed = args.seed if args.seed is not None else seeds[0]
                if seed not in seeds:
                    raise ValueError(f"Sampling-chart seed {seed} is not a paired seed for {task}")
                name = "sampling-choices" if task == "coverage" else f"sampling-choices-{task}"
                save(sampling_choices(args.study, task, curves, seed, budget), args.output, name)
                if args.details:
                    paired = {
                        method: {seed: task_curves[method][seed] for seed in seeds}
                        for method in curves
                    }
                    if target is not None:
                        save(
                            gains_after_target(task, paired, seeds, target, budget),
                            args.output, f"post-target-gains-{task}",
                        )
                        save(
                            target_by_seed(task, paired, seeds, target),
                            args.output, f"target-by-seed-{task}",
                        )
                        timing = switch_timing(args.study, task, paired, seeds, budget, target)
                        if timing is not None:
                            save(timing, args.output, f"target-and-switch-{task}")
            print(f"{split}/{task}: {len(curves)} methods, paired seeds {seeds}, budget {budget}")
    if not plotted:
        parser.error(f"No complete runs found in {args.study}")


if __name__ == "__main__":
    main()
