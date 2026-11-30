"""Render poster-ready Stage 2 figures from the supplemental review tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

from .plot_selection import METHODS, export, plot_results
from .plot_stage1_poster import INK, MUTED, PALETTE, PARENTS, canvas, panel

ORDER = ("original-only", "modular-only", "random", "ers")


def load(review, name, numeric=()):
    with (review / f"{name}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in numeric:
            row[key] = float(row[key])
    return rows


def heldout(stats, means):
    fig, (left, right) = canvas(
        "Held-out fitness by strategy and parent",
        "Stage 2  •  Six paired parents  •  Three repetitions per strategy",
        ("Intervals are 95% parent-bootstrap intervals for each strategy mean. Use paired contrasts to compare strategies.",
         "Per-parent points average the three repetitions. Higher fitness is better."),
        widths=(.83, 1.17),
    )
    panel(left, "A", "Strategy means and uncertainty")
    summaries = {r["arm"]: r for r in stats if r["metric"] == "heldout_fitness"}
    for i, arm in enumerate(ORDER):
        row = summaries[arm]
        mean, lo, hi = (row[k] for k in ("mean_of_runs", "parent_bootstrap_low", "parent_bootstrap_high"))
        _, color, marker = METHODS[arm]
        left.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt=marker, color=color, markersize=7,
                      capsize=3, elinewidth=1.7)
        left.annotate(f"{mean:.4f}", (mean, i), xytext=(0, 9), textcoords="offset points",
                      color=color, ha="center", fontsize=9)
    left.set(yticks=range(4), yticklabels=[METHODS[k][0] for k in ORDER], ylim=(3.55, -.55),
             xlim=(.532,.627), xlabel="Mean held-out fitness")
    left.xaxis.set_major_locator(MultipleLocator(.025))

    panel(right, "B", "Held-out mean by parent")
    lookup = {(r["parent"], r["arm"]): r["mean"] for r in means if r["metric"] == "heldout_fitness"}
    for i, parent in enumerate(PARENTS):
        values = [lookup[parent, a] for a in ORDER]
        right.hlines(i, min(values), max(values), color="#CAD4DA", linewidth=1.2)
        for offset, arm, val in zip((-.23,-.076,.076,.23), ORDER, values):
            _, color, marker = METHODS[arm]
            right.scatter(val, i+offset, marker=marker, color=color, s=39,
                          edgecolor="white", linewidth=.5, zorder=3)
    right.set(yticks=range(6), yticklabels=list(PARENTS.values()), ylim=(5.55,-.55),
              xlabel="Mean held-out fitness")
    right.xaxis.set_major_locator(MultipleLocator(.05))
    return fig


def decisions(consistency, overall, diagnostic):
    fig, (left, right) = canvas(
        "ERS choices changed across repetitions",
        "Stage 2 diagnostics  •  Nine probes followed by 21 attempts on the selected representation",
        (f"ERS chose the same representation across all three repetitions on {diagnostic['parents_with_same_selection_all_repetitions']} of six parents.",
         "A probe produced the final search winner in six of 18 ERS runs. Increment is measured from calls 9 to 30."),
        widths=(.92, 1.08),
    )
    panel(left, "A", "Selected representation")
    lookup = {r["parent"]: r for r in consistency}
    for i, parent in enumerate(PARENTS):
        for j in range(3):
            selected = lookup[parent][f"repetition_{j+1}"]
            color = PALETTE[selected][0]
            left.add_patch(Rectangle((j-.46,i-.40),.92,.80,facecolor=color))
            left.text(j,i,selected.title(), color="white",ha="center",va="center",fontsize=8.6,fontweight="bold")
    frequencies = diagnostic["selected_frequencies"]
    left.set(xticks=range(3), xticklabels=["Repeat 1","Repeat 2","Repeat 3"], yticks=range(6),
             yticklabels=list(PARENTS.values()), xlim=(-.52,2.52), ylim=(5.56,-.55),
             xlabel="    ".join(f"{v.title()} {frequencies.get(v, 0)}/18" for v in PALETTE))
    left.grid(False)

    panel(right, "B", "Progress before and after call 9")
    summary = {r["arm"]: r for r in overall}
    for i, arm in enumerate(ORDER):
        row = summary[arm]
        first = row["best_search_mean_at_9"]
        end = row["mean_best_search_fitness"]
        _, color, marker = METHODS[arm]
        right.hlines(i, first, end, color=color, alpha=.62, linewidth=1.8)
        right.scatter(first, i, marker=marker, edgecolor=color, facecolor="white", s=56, zorder=3)
        right.scatter(end, i, marker=marker, color=color, s=55, zorder=3)
        right.annotate(f"+{end-first:.3f}", (end,i), xytext=(6,0), textcoords="offset points",
                       va="center",fontsize=9,color=color)
    right.set(yticks=range(4), yticklabels=[METHODS[k][0] for k in ORDER], ylim=(3.95,-.55),
              xlim=(.632,.731), xlabel="Mean best search fitness")
    right.xaxis.set_major_locator(MultipleLocator(.025))
    right.legend(handles=[
        Line2D([],[],linestyle="none",marker="o",markerfacecolor="white",markeredgecolor=INK,label="Call 9"),
        Line2D([],[],linestyle="none",marker="o",color=INK,label="Call 30"),
    ], loc="lower right", ncol=2,fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    out = args.review / "figures"
    out.mkdir(exist_ok=True)
    curves = load(args.review,"search-curves",("call","mean_best_search_fitness"))
    parents = load(args.review,"paired-by-parent",("mean_difference",))
    contrasts = load(args.review,"paired-contrasts",("mean_ers_minus_reference","parent_bootstrap_p025",
                                                    "parent_bootstrap_p975"))
    stats = load(args.review,"strategy-statistics",("mean_of_runs","parent_bootstrap_low","parent_bootstrap_high"))
    means = load(args.review,"per-parent-means",("mean",))
    arms = load(args.review,"overall",("best_search_mean_at_9","mean_best_search_fitness"))
    consistency = load(args.review,"ers-consistency")
    diagnostic = json.loads((args.review/"ers-diagnostics.json").read_text())
    plot_results(out, curves, parents, contrasts)
    export(heldout(stats,means),out,"stage2-heldout-by-strategy")
    export(decisions(consistency,arms,diagnostic),out,"stage2-ers-decisions")


if __name__ == "__main__":
    main()
