"""Stage 2 figures with the same visual style as the Stage 1 poster."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .plot_stage1_poster import GRID, INK, MUTED, PARENTS, canvas, panel

METHODS = {
    "ers": ("ERS", "#007562", "D"),
    "modular-only": ("Modular-only", "#365D88", "o"),
    "original-only": ("Original-only", "#A04C20", "^"),
    "random": ("Uniform random", "#694A82", "s"),
}


def export(fig, output, name):
    fig.savefig(output / f"{name}.pdf", facecolor="white")
    fig.savefig(output / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)


def plot_results(output, curves, parent_rows, contrasts, subtitle_suffix=""):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    fig, (left, right) = canvas(
        "Stage 2 held-out performance",
        f"Six paired parents  •  Three repetitions  •  30 API attempts per run{subtitle_suffix}",
        ("Each search winner was locked before scoring on 16 reserved landscapes.",
         "Intervals resample parent-level differences. The comparison with modular-only was prespecified as primary."),
    )
    panel(left, "A", "ERS minus modular-only by parent")
    by_parent = {r["parent"]: r["mean_difference"] for r in parent_rows
                 if r["metric"] == "heldout_fitness" and r["reference"] == "modular-only"}
    for i, (parent, title) in enumerate(PARENTS.items()):
        value = by_parent[parent]
        left.hlines(i, min(value, 0), max(value, 0), color="#A9BBC6", linewidth=1.6)
        left.scatter(value, i, marker="D", color=METHODS["ers"][1], s=47, zorder=3)
    left.axvline(0, color="#718592", linestyle="--", linewidth=1)
    left.set(yticks=range(6), yticklabels=list(PARENTS.values()), ylim=(5.6, -.6), xlabel="Held-out fitness difference")

    panel(right, "B", "Paired differences by comparator")
    held = {r["reference"]: r for r in contrasts if r["metric"] == "heldout_fitness"}
    right.axvline(0, color="#718592", linestyle="--", linewidth=1)
    names = ("modular-only", "original-only", "random")
    for i, name in enumerate(names):
        r = held[name]
        mean = r["mean_ers_minus_reference"]
        low, high = r["parent_bootstrap_p025"], r["parent_bootstrap_p975"]
        color, mark = METHODS[name][1:]
        right.errorbar(mean, i, xerr=[[max(0, mean - low)], [max(0, high - mean)]], fmt=mark, color=color,
                       markersize=8, elinewidth=1.8, capsize=4)
    right.set(yticks=range(3), yticklabels=[METHODS[v][0] for v in names], ylim=(2.6, -.6),
              xlabel="ERS minus comparator (95% paired interval)")
    export(fig, output, "stage2-heldout-comparisons")

    fig, ax = plt.subplots(figsize=(10.3, 4.9))
    fig.subplots_adjust(left=.12, right=.97, bottom=.19, top=.77)
    fig.text(.04, .94, "Search progress under the same call budget", fontsize=24, fontweight="bold", va="top")
    fig.text(.04, .84, f"Six parents  •  Three repetitions per policy{subtitle_suffix}", fontsize=11, color=MUTED)
    for key, (label, color, marker) in METHODS.items():
        series = [row for row in curves if row["arm"] == key]
        ax.step([row["call"] for row in series], [row["mean_best_search_fitness"] for row in series],
                where="post", color=color, linewidth=2, label=label)
        for row in series[8::7]:
            ax.scatter(row["call"], row["mean_best_search_fitness"], color=color, marker=marker, s=30)
    ax.axvline(9, color="#718592", linewidth=1, linestyle="--")
    ax.text(9.35, .04, "ERS commits after call 9", transform=ax.get_xaxis_transform(), fontsize=9.5, color=MUTED)
    ax.set(xlim=(1, 30), xlabel="Cumulative API attempts", ylabel="Mean best search fitness")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    ax.legend(loc="upper left", ncol=2)
    fig.text(.04, .052, "Search fitness determines the locked winner. Held-out scores are assessed separately.",
             color=MUTED, fontsize=9.5)
    export(fig, output, "stage2-search-progress")
