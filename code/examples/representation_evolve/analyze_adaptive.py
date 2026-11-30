"""Reconstruct A-ERS decisions, compare historical baselines, and render figures."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import itertools
import math
from pathlib import Path
import statistics as st

from .analyze import write_csv
from .analyze_full_pilot import quantile
from .plot_selection import METHODS as HISTORY_COLORS, export, plt
from .plot_stage1_poster import INK, MUTED, PALETTE, PARENTS, canvas, panel
from .run_adaptive import ARM, PLANNED, RUNS, allocate, state
from .run_pilot import digest, read, request, save
from .run_selection import ARMS, CALLS, PROBES, block_id, winner
from .variants import GRID_BINDINGS, VARIANTS

METHODS = dict(HISTORY_COLORS, aers=("A-ERS", "#173548", "P"))
ORDER = (*ARMS, ARM)
FIELDS = ("heldout_fitness", "best_search_fitness", "mean_positive_gain_per_attempt",
          "improvement_rate_per_attempt", "validity_rate_per_attempt", "best_at_9", "increment_after_9")


def load(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def audit(output, protocol, sources, schedule):
    completed = read(output / "completed.json")
    if (completed["attempts"], completed["winners"]) != (PLANNED, RUNS):
        raise ValueError("A-ERS completion does not match the frozen budget")
    for artifact in ("request", "response", "record"):
        if len(list((output / "attempts").glob(f"*/{artifact}.json"))) != PLANNED:
            raise ValueError(f"Missing or duplicate {artifact} journal entries")
    locked = read(output / "locked-winners.json")["winners"]
    if len(locked) != RUNS or {p.stem for p in (output / "heldout").glob("*.json")} != set(locked):
        raise ValueError("Missing or extra held-out outcomes")
    if len(list((output / "decisions").glob("*.json"))) != RUNS * (CALLS - PROBES):
        raise ValueError("Missing or extra UCB decisions")
    blocks, usages, provider_ids = defaultdict(list), Counter(), set()
    settings = {k: protocol[k] for k in ("model", "temperature", "max_tokens")}
    for slot in schedule:
        position, block = slot["position"], slot["block"]
        directory = output / "attempts" / f"{position:04d}"
        intent, response, record = (read(directory / f"{kind}.json") for kind in ("request","response","record"))
        representation = slot["planned_representation"]
        if representation is None:
            decision = allocate(blocks[block], protocol["tie_order_by_block"][block])
            if decision != read(output / "decisions" / f"{position:04d}.json"):
                raise ValueError(f"Incorrect saved UCB decision at {position}")
            representation = decision["representation"]
        source = sources[slot["parent"], representation]
        if (intent["slot"] != slot or any(record[k] != v for k,v in slot.items())
                or intent["representation"] != representation or record["representation"] != representation
                or record["source_sha256"] != digest(source)
                or intent["parameters"] != {**settings, "messages": request(source)}):
            raise ValueError(f"Unexpected allocation, prompt or source at {position}")
        if record["status"] == "valid":
            labels = [f'{protocol["provenance"]["stage1_search_seed"]}/{i}' for i in range(8)]
            check_cases(record["evaluation"]["cases"], labels, protocol)
        usage = response.get("usage") or {}
        identity = (response.get("raw_response") or {}).get("id")
        if identity:
            if identity in provider_ids:
                raise ValueError(f"Duplicate provider ID at {position}")
            provider_ids.add(identity)
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usages[field] += usage.get(field) or 0
        usages["requests_with_usage"] += bool(usage)
        blocks[block].append(record)
    trials, runs, curves, allocations, switches = [], [], [], [], []
    for block, records in blocks.items():
        if len(records) != CALLS:
            raise ValueError(f"Incomplete run: {block}")
        top, chosen = winner(records), locked[block]
        if top is None and chosen is not None or top is not None and not chosen:
            raise ValueError(f"Missing or unexpected locked winner: {block}")
        if top:
            path = f'attempts/{top["position"]:04d}/offspring.py'
            if (chosen["source"] != path or chosen["sha256"] != digest((output/path).read_text())
                    or chosen["search_fitness"] != top["offspring_fitness"]
                    or any(chosen[k] != top[k] for k in ("call","representation","phase"))):
                raise ValueError(f"Locked winner changed: {block}")
        heldout = read(output / "heldout" / f"{block}.json")
        if heldout["valid"]:
            labels = [f"{seed}/{i}" for seed in protocol["provenance"]["reserved_seeds"] for i in range(8)]
            cases = [c for batch in heldout["batches"] for c in batch["cases"]]
            check_cases(cases, labels, protocol)
            reconstructed = 1 / (1 + sum(c["objective_value"] for c in cases) / 64)
            if not math.isclose(reconstructed, heldout["fitness"], abs_tol=1e-12):
                raise ValueError(f"Held-out score mismatch: {block}")
        elif heldout["fitness"] != 0:
            raise ValueError(f"Expected invalid held-out floor: {block}")
        best = best_at_9 = 0
        for record in records:
            if record["status"] == "valid":
                best = max(best, record["offspring_fitness"])
            trials.append({k: record[k] for k in (
                "position","block","parent","repetition","call","phase","representation","status",
                "offspring_fitness","raw_gain","positive_gain","provider_error",
            )} | {"best_so_far": best})
            curves.append({"call":record["call"],"best":best})
            if record["call"] == PROBES:
                best_at_9 = best
        meta = records[0]
        runs.append({"block":block, "arm":ARM, "parent":meta["parent"], "repetition":meta["repetition"],
                     "heldout_fitness":heldout["fitness"],"best_search_fitness":best,
                     "mean_positive_gain_per_attempt":st.mean(r["positive_gain"] for r in records),
                     "improvement_rate_per_attempt":st.mean(bool(r["improved"]) for r in records),
                     "validity_rate_per_attempt":st.mean(r["status"]=="valid" for r in records),
                     "best_at_9":best_at_9,"increment_after_9":best-best_at_9,
                     "heldout_valid":int(heldout["valid"]), "winning_phase":chosen["phase"] if chosen else None})
        followup = [r["representation"] for r in records[PROBES:]]
        switches.append({"parent":meta["parent"], "repetition":meta["repetition"],
                         "switches_between_adaptive_calls":sum(a!=b for a,b in zip(followup,followup[1:])),
                         "distinct_followup_representations":len(set(followup)),
                         **{v:followup.count(v) for v in VARIANTS}})
        allocations.extend({"block":block,"call":r["call"],"representation":r["representation"],
                            "phase":r["phase"]} for r in records)
    current_curves = [{"arm":ARM,"call":i,"mean_best_search_fitness":st.mean(r["best"] for r in curves if r["call"]==i)}
                      for i in range(1,CALLS+1)]
    overall = {"attempts":PLANNED,"runs":RUNS,"provider_ids_available":len(provider_ids),
               "status_counts":Counter(r["status"] for r in trials), "usage":usages,
               "elapsed_seconds":datetime.fromisoformat(completed["completed_utc"]).timestamp()
               - read(output/"attempts/0001/request.json")["started_at"],
               "estimated_spend_with_reserves_usd":completed["estimated_spend_with_reserves_usd"]}
    return runs, trials, current_curves, allocations, switches, overall


def check_cases(cases, labels, protocol):
    if [c["landscape"] for c in cases] != labels or any(
        c["solver_seed"] != protocol["heldout_solver_seed"] or len(c["queries"]) != c["query_count"]
        or c["query_count"] > protocol["query_budget"] for c in cases
    ):
        raise ValueError("Saved evaluation traces do not match the agreed settings")


def interval(values):
    n = len(values)
    boot = sorted(sum(sample)/n for sample in itertools.product(values, repeat=n))
    return quantile(boot,.025), quantile(boot,.975)


def compare(runs):
    keys = {(r["parent"],r["repetition"],r["arm"]):r for r in runs}
    if len(keys) != len(ORDER)*RUNS:
        raise ValueError("Expected all 90 unique fresh and historical runs")
    metrics, parents, contrasts, paired_parents = [], [], [], []
    for arm, field in itertools.product(ORDER,FIELDS):
        all_runs = [keys[p,r,arm][field] for p in GRID_BINDINGS for r in (1,2,3)]
        means = [st.mean(keys[p,r,arm][field] for r in (1,2,3)) for p in GRID_BINDINGS]
        lo, hi = interval(means)
        metrics.append(dict(arm=arm, metric=field, mean=st.mean(all_runs), run_sd=st.stdev(all_runs),
                            parent_ci_low=lo,parent_ci_high=hi))
        parents.extend(dict(arm=arm, metric=field, parent=p, mean=m) for p,m in zip(GRID_BINDINGS,means))
    for ref,field in itertools.product(ARMS,FIELDS):
        values = [[keys[p,r,ARM][field]-keys[p,r,ref][field] for r in (1,2,3)] for p in GRID_BINDINGS]
        means = list(map(st.mean,values))
        loo = [(sum(means)-m)/(len(means)-1) for m in means]
        low,high = interval(means)
        contrasts.append(dict(reference=ref,metric=field,primary=ref=="ers" and field=="heldout_fitness",
                              difference=st.mean(means),ci_low=low,ci_high=high,loo_low=min(loo),loo_high=max(loo),
                              parents_with_positive=sum(m>0 for m in means)))
        paired_parents.extend(dict(reference=ref,metric=field,parent=p,mean_difference=m,
                                   repetition_1=v[0],repetition_2=v[1],repetition_3=v[2],estimate_if_removed=l)
                              for p,m,v,l in zip(GRID_BINDINGS,means,values,loo))
    return metrics,parents,contrasts,paired_parents


def plots(out, metrics, parents, contrasts, curves, allocations):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":INK,
                         "axes.labelcolor":INK,"pdf.fonttype":42,"legend.frameon":False})
    note = "Experiment 3 exploratory  •  A-ERS is fresh  •  Four Experiment 2 baselines are historical"
    fig,(a,b)=canvas("Held-out fitness across five strategies",note,
                      ("Intervals resample the six parent means. Each point per parent averages three repetitions.",
                       "Winners were locked on search fitness before scoring on 16 held-out landscapes."),widths=(.9,1.1))
    panel(a,"A","Mean held-out fitness")
    panel(b,"B","Held-out mean by parent")
    for i,arm in enumerate(ORDER):
        label,color,marker=METHODS[arm]
        row=next(r for r in metrics if r["arm"]==arm and r["metric"]=="heldout_fitness")
        x=row["mean"]
        a.errorbar(x,i,xerr=[[max(0,x-row["parent_ci_low"])],[max(0,row["parent_ci_high"]-x)]],
                   fmt=marker,color=color,capsize=3,markersize=7)
        a.annotate(f"{x:.4f}",(x,i),xytext=(0,9),textcoords="offset points",ha="center",color=color)
        for j,p in enumerate(PARENTS):
            value=next(r["mean"] for r in parents if r["arm"]==arm and r["parent"]==p and r["metric"]=="heldout_fitness")
            b.scatter(value,j+(i-2)*.11,color=color,marker=marker,s=34)
    a.set(yticks=range(5),yticklabels=[METHODS[v][0] for v in ORDER],ylim=(4.55,-.55),xlabel="Held-out fitness")
    b.set(yticks=range(6),yticklabels=list(PARENTS.values()),ylim=(5.6,-.6),xlabel="Held-out fitness")
    export(fig,out,"stage3-heldout")

    fig,(a,b)=canvas("A-ERS paired effects and post-probe gains",note,
                      ("Primary comparison is A-ERS versus historical ERS on held-out fitness.",
                       "Paired intervals resample parent differences. Call-9 and call-30 scores use search landscapes."))
    panel(a,"A","Paired held-out differences")
    panel(b,"B","ERS and A-ERS after call 9")
    a.axvline(0,color=MUTED,linestyle="--",linewidth=1)
    refs=("ers","original-only","modular-only","random")
    for i,ref in enumerate(refs):
        r=next(m for m in contrasts if m["metric"]=="heldout_fitness" and m["reference"]==ref)
        x=r["difference"]
        a.errorbar(x,i,xerr=[[max(0,x-r["ci_low"])],[max(0,r["ci_high"]-x)]],fmt=METHODS[ref][2],
                   color=METHODS[ref][1],capsize=4,markersize=7)
    a.set(yticks=range(4),yticklabels=[METHODS[r][0] for r in refs],ylim=(3.6,-.6),xlabel="A-ERS minus baseline (95% paired interval)")
    for i,arm in enumerate(("ers",ARM)):
        _,color,marker=METHODS[arm]
        first=next(r["mean"] for r in metrics if r["arm"]==arm and r["metric"]=="best_at_9")
        end=next(r["mean"] for r in metrics if r["arm"]==arm and r["metric"]=="best_search_fitness")
        b.hlines(i,first,end,color=color,linewidth=2)
        b.scatter(first,i,marker=marker,facecolor="white",edgecolor=color,s=64,zorder=3)
        b.scatter(end,i,marker=marker,color=color,s=64,zorder=3)
        b.annotate(f"+{end-first:.3f}",(end,i),xytext=(4,8),textcoords="offset points",color=color,fontsize=9)
    b.margins(x=.18)
    b.set(yticks=(0,1),yticklabels=("ERS","A-ERS"),ylim=(1.55,-.55),xlabel="Mean best search fitness (open = call 9)")
    export(fig,out,"stage3-paired-and-postprobe")

    fig,(a,b)=canvas("Search progress and representation allocation",note,
                      ("All strategies use the same 30-attempt budget. The dashed line marks the end of the nine probes.",
                       "A-ERS allocation bars count the representation selected across 18 runs at each call."),
                      widths=(1.12,.88))
    panel(a,"A","Mean best search fitness")
    panel(b,"B","A-ERS allocation per call")
    for arm in ORDER:
        label,color,_=METHODS[arm]
        group=sorted((r for r in curves if r["arm"]==arm),key=lambda r:r["call"])
        a.step([r["call"] for r in group],[r["mean_best_search_fitness"] for r in group],where="post",
               color=color,label=label,linewidth=2 if arm==ARM else 1.3)
    a.legend(loc="lower right", fontsize=8, ncol=2)
    bottom=[0]*CALLS
    for variant in VARIANTS:
        heights=[sum(r["call"]==i and r["representation"]==variant for r in allocations) for i in range(1,CALLS+1)]
        b.bar(range(1,CALLS+1),heights,bottom=bottom,color=PALETTE[variant][0],label=variant.title(),width=1)
        bottom=[x+y for x,y in zip(bottom,heights)]
    b.legend(loc="upper center",bbox_to_anchor=(.5,1.01),fontsize=8,ncol=3)
    b.set(ylim=(0,22),ylabel="Attempts across runs")
    for ax in (a,b):
        ax.axvline(9.5,color=MUTED,linestyle="--",linewidth=1)
        ax.set(xlim=(.5,30.5),xlabel="Cumulative API attempts")
    export(fig,out,"stage3-search-and-allocation")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    protocol,sources,schedule=state(args.run,historical=True)
    current,trials,curve_data,allocation,switches,summary=audit(args.run,protocol,sources,schedule)
    historic=Path(protocol["historical_baseline"])/"analysis"
    runs=load(historic/"runs.csv")
    for row in runs:
        row["repetition"]=int(row["repetition"])
        for field in FIELDS:
            row[field]=float(row[field])
    historical_curves=load(historic/"search-curves.csv")
    for row in historical_curves:
        row["call"]=int(row["call"])
        row["mean_best_search_fitness"]=float(row["mean_best_search_fitness"])
    all_curves=historical_curves+curve_data
    metrics,parents,contrasts,paired_parents=compare(runs+current)
    out=args.run/"analysis"
    out.mkdir(exist_ok=True)
    for name,rows in (("strategy-metrics",metrics),("parent-means",parents),("paired-contrasts",contrasts),
                      ("paired-by-parent",paired_parents),("aers-runs",current),("aers-trials",trials),
                      ("search-curves",all_curves),("allocations",allocation),("switches",switches)):
        write_csv(out/f"{name}.csv",rows)
    summary["allocations_by_phase"]={phase:Counter(r["representation"] for r in allocation if r["phase"]==phase)
                                   for phase in ("probe","followup")}
    summary["winning_phase"]=Counter(r["winning_phase"] or "no valid winner" for r in current)
    summary["runs_with_adaptive_switches"]=sum(r["switches_between_adaptive_calls"]>0 for r in switches)
    save(out/"completion-audit.json",summary)
    plots(out,metrics,parents,contrasts,all_curves,allocation)
    primary=next(r for r in contrasts if r["primary"])
    lines=["# Experiment 3 exploratory A-ERS results","",
           "A-ERS calls are fresh. All four comparison strategies are historical Experiment 2 baselines.",
           "Paired results match parent and repetition. They do not control for provider or time differences between experiments.",
           "",f"Primary held-out difference, A-ERS minus ERS **{primary['difference']:+.5f}** "
           f"(95% parent bootstrap interval {primary['ci_low']:+.5f} to {primary['ci_high']:+.5f}).",
           f"The leave-one-parent-out range is {primary['loo_low']:+.5f} to {primary['loo_high']:+.5f}.","",
           "| Strategy | Held-out mean | Mean best search | Positive gain per attempt | Improved | Valid |",
           "|---|---:|---:|---:|---:|---:|"]
    lookup={(r["arm"],r["metric"]):r["mean"] for r in metrics}
    for arm in ORDER:
        values=[lookup[arm,f] for f in FIELDS[:5]]
        lines.append(f"| {METHODS[arm][0]} | {values[0]:.5f} | {values[1]:.5f} | {values[2]:.5f} | {values[3]:.1%} | {values[4]:.1%} |")
    lines += ["",f"{PLANNED} attempts across {RUNS} blocks. {summary['usage']['total_tokens']:,} reported tokens. "
               f"Estimated cost including reserves for missing usage ${summary['estimated_spend_with_reserves_usd']:.4f}.",
               "", "[Strategy statistics](strategy-metrics.csv) · [Paired differences](paired-contrasts.csv) · "
               "[Allocations](allocations.csv) · [Switches](switches.csv) · [Raw journal](../attempts/)"]
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    print(out)


if __name__=="__main__":
    main()
