"""Render poster-ready figures from the completed Stage 1 analysis."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter

PALETTE = {
    "original": ("#365D88", "o"),
    "modular": ("#007562", "D"),
    "explicit": ("#A04C20", "^"),
}
INK, MUTED, GRID = "#152638", "#4A5C6B", "#DFE6EA"
PARENTS = {
    "fixed-exploit-11": "Fixed exploit / 11",
    "fixed-exploit-12": "Fixed exploit / 12",
    "fixed-explore-11": "Fixed explore / 11",
    "fixed-explore-12": "Fixed explore / 12",
    "stock-11": "Stock / 11",
    "stock-12": "Stock / 12",
}


def read_rows(analysis, name):
    with (analysis / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def canvas(title, subtitle, captions, right=0.965, widths=(1, 1)):
    figure, axes = plt.subplots(
        ncols=2, figsize=(11.3, 4.9), gridspec_kw={"width_ratios": widths}
    )
    figure.subplots_adjust(left=.148, right=right, bottom=.22, top=.73, wspace=.50)
    figure.text(.032, .945, title, fontsize=24, fontweight="bold", color=INK, va="top")
    figure.text(.033, .855, subtitle, fontsize=11, color=MUTED, va="top")
    for y, text in zip((.086, .044), captions):
        figure.text(.033, y, text, fontsize=9.4, color=MUTED, va="center")
    return figure, axes


def panel(axis, label, title):
    axis.set_title(f"{label}   {title}", loc="left", fontsize=13, fontweight="bold", pad=12)
    axis.set_axisbelow(True)
    axis.grid(axis="x", color=GRID, linewidth=.75)
    for spine in ("top", "right", "left"):
        axis.spines[spine].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, pad=6)


def paired_figure(parents, contrasts):
    fig, (left, right) = canvas(
        "The strongest representation depended on the parent",
        "Stage 1 exploratory pilot  •  Six fixed parents  •  Ten Gemini mutations per parent and representation",
        ("Parent IDs show the archived search method and seed. Invalid and non-improving mutations contribute zero gain.",
         "Bootstrap intervals resample the six paired parents. The parents are a small, related set of minimization solvers."),
        widths=(1, 1.02),
    )
    panel(left, "A", "Mean positive gain per parent")
    lookup = {(r["parent"], r["representation"]): float(r["mean_positive_gain"]) for r in parents}
    for index, parent in enumerate(PARENTS):
        values = [lookup[parent, variant] for variant in PALETTE]
        left.hlines(index, min(values), max(values), color="#B6C6CF", linewidth=1.25, zorder=2)
        for offset, (variant, (color, marker)) in zip((-.13, 0, .13), PALETTE.items()):
            left.scatter(lookup[parent, variant], index + offset, color=color, marker=marker,
                         s=53, edgecolor="white", linewidth=.65, zorder=3)
    left.set_yticks(range(len(PARENTS)), list(PARENTS.values()))
    left.set_ylim(len(PARENTS) - .6, -.5)
    left.set_xlim(-.005, .113)
    left.xaxis.set_major_locator(MultipleLocator(.025))
    left.set_xlabel("Fitness gain per mutation")
    handles = [
        Line2D([], [], marker=marker, linestyle="none", color=color, label=variant.title())
        for variant, (color, marker) in PALETTE.items()
    ]
    left.legend(handles=handles, loc="upper right", ncol=1, markerscale=1.0, fontsize=9.4,
                handletextpad=.35, labelspacing=.45)

    panel(right, "B", "Paired differences across parents")
    right.axvline(0, color="#718592", linestyle="--", linewidth=1.05)
    focus = {r["representation"]: r for r in contrasts
             if r["metric"] == "mean_positive_gain" and r["reference"] == "original"}
    for index, variant in enumerate(("modular", "explicit")):
        row = focus[variant]
        mean = float(row["mean_difference"])
        low, high = (float(row[field]) for field in ("parent_bootstrap_p025", "parent_bootstrap_p975"))
        color, marker = PALETTE[variant]
        right.errorbar(mean, index, xerr=[[mean - low], [high - mean]], fmt=marker, color=color,
                       capsize=4, capthick=1.7, markersize=8, elinewidth=2)
        right.annotate(f"{mean:+.4f}", (mean, index), xytext=(0, 12), textcoords="offset points",
                       ha="center", color=color, fontsize=10, fontweight="bold")
    right.set_yticks([0, 1], ["Modular", "Explicit"])
    right.set_ylim(1.50, -.70)
    right.set_xlim(-.020, .031)
    right.xaxis.set_major_locator(MultipleLocator(.01))
    right.set_xlabel("Mean gain minus original (95% paired interval)")
    return fig


def sensitivity_figure(trials, overall):
    fig, (left, right) = canvas(
        "Modular led after removing the five largest gains",
        "Stage 1 exploratory pilot  •  180 fresh mutations  •  60 calls per representation",
        ("The curve includes zero gain from invalid, tied and non-improving mutations.",
         "The sensitivity check drops the five largest gains separately within each representation. It is descriptive."),
        widths=(1, .93),
    )
    panel(left, "A", "Distribution across the 60 calls")
    left.axvline(0, color="#718592", linestyle=":", linewidth=1)
    maximum = max(float(r["positive_gain"]) for r in trials)
    for variant, (color, marker) in PALETTE.items():
        outcomes = sorted(float(r["positive_gain"]) for r in trials if r["representation"] == variant)
        fractions = [i / len(outcomes) for i in range(1, len(outcomes) + 1)]
        left.step([-.012, *outcomes, maximum + .01], [0, *fractions, 1], where="post",
                  color=color, linewidth=2, label=variant.title())
    left.grid(axis="y", color=GRID, linewidth=.75)
    left.set(xlim=(-.008, maximum + .012), ylim=(-.02, 1.035),
             xlabel="Positive fitness gain", ylabel="Calls at or below gain")
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.xaxis.set_major_locator(MultipleLocator(.05))
    left.legend(loc="lower right", fontsize=9.4)

    panel(right, "B", "Removing the five largest gains")
    for index, (variant, (color, marker)) in enumerate(PALETTE.items()):
        row = overall[variant]
        full, trimmed = (float(row[field]) for field in ("mean_positive_gain", "mean_drop_top_five"))
        right.hlines(index, trimmed, full, color=color, alpha=.6, linewidth=1.6)
        right.scatter(full, index, color=color, marker=marker, s=62, zorder=3)
        right.scatter(trimmed, index, facecolor="white", edgecolor=color, linewidth=1.5,
                      marker=marker, s=62, zorder=3)
        right.annotate(f"{full:.4f}", (full, index), xytext=(7, 0), textcoords="offset points",
                       va="center", fontsize=9.6, color=color)
        right.annotate(f"{trimmed:.4f}", (trimmed, index), xytext=(-7, 0), textcoords="offset points",
                       ha="right", va="center", fontsize=9.6, color=color)
    right.set_yticks([0, 1, 2], [v.title() for v in PALETTE])
    right.set_ylim(2.75, -.6)
    right.set_xlim(0, .056)
    right.xaxis.set_major_locator(MultipleLocator(.01))
    right.set_xlabel("Mean positive fitness gain per mutation")
    handles = [
        Line2D([], [], marker="o", markerfacecolor=INK, color=INK, linestyle="none", label="All 60"),
        Line2D([], [], marker="o", markerfacecolor="white", color=INK,
               linestyle="none", label="Without top five"),
    ]
    right.legend(handles=handles, loc="lower right", ncol=2, fontsize=9.4, handletextpad=.3)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    analysis = args.run / "analysis"
    if args.output.resolve().is_relative_to(args.run.resolve()):
        parser.error("Use a separate output directory for poster figures")
    parents = read_rows(analysis, "by-parent.csv")
    contrasts = read_rows(analysis, "paired-contrasts.csv")
    trials = read_rows(analysis, "trials.csv")
    overall = {row["representation"]: row for row in read_rows(analysis, "overall.csv")}
    if len(trials) != 180 or len(parents) != 18 or any(int(row["trials"]) != 60 for row in overall.values()):
        parser.error("Expected the six-parent, 180-trial Stage 1 results")
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    })
    args.output.mkdir(parents=True, exist_ok=True)
    for name, figure in (
        ("stage1-paired-gain", paired_figure(parents, contrasts)),
        ("stage1-gain-robustness", sensitivity_figure(trials, overall)),
    ):
        figure.savefig(args.output / f"{name}.pdf", facecolor="white")
        figure.savefig(args.output / f"{name}.png", dpi=300, facecolor="white")
        plt.close(figure)


if __name__ == "__main__":
    main()
