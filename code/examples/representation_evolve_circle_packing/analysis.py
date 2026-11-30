"""Read-only audit and figures from the Experiment 5 packing journal."""

from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
import json
from statistics import mean, stdev

from examples.representation_evolve.analyze import write_csv
from examples.representation_evolve.plot_selection import export, plt
from . import packing
from .runner import ARMS, check_journal, digest, load, read, save

COLORS = {"standard": "#365D88", "random": "#007562", "adaptive": "#A04C20"}
FORMS = ("original", "modular", "explicit")


def audit(root):
    protocol, plan, _ = load(root)
    check_journal(root, plan)
    completion = read(root / "completed.json")
    lock = read(root / "locked-winners.json")
    keys = {(s["seed"], s["arm"]) for s in plan}
    names = {f"{seed}-{arm}" for seed, arm in keys}
    if (completion["attempts"] != len(plan) or completion["winners"] != len(keys)
            or set(lock["winners"]) != names
            or {p.stem for p in root.glob("certificates/*.json")} != names):
        raise ValueError("Missing slots or winner certificates")
    # The original seed is infeasible under the positive-radius rule.
    # Its permissive radius sum remains a descriptive reference.
    starter_layout=read(root/"starting-certificate.json")["layout"]
    starter=sum(Decimal(str(r)) for r in starter_layout["radii"])
    attempts, runs, layouts, groups = [], [], {}, defaultdict(list)
    eligible = defaultdict(Counter)
    statuses, usage, ids = Counter(), Counter(), set()
    cost, started, latest_response = Decimal(0), float("inf"), 0
    for slot in plan:
        folder = root / "attempts" / f'{slot["position"]:04}'
        request, response, record = (read(folder / f"{kind}.json") for kind in ("request","response","record"))
        if (record["slot"] != slot or request["slot"] != slot
                or record["request_sha256"] != digest((folder/"request.json").read_text())
                or record["response_sha256"] != digest((folder/"response.json").read_text())):
            raise ValueError(f"Request journal mismatch at slot {slot['position']}")
        if any(request["parameters"][name] != protocol[name] for name in ("model","temperature","max_tokens")):
            raise ValueError(f"Request settings differed at slot {slot['position']}")
        identity = (response.get("raw_response") or {}).get("id")
        if identity:
            if identity in ids:
                raise ValueError("Duplicate provider response ID")
            ids.add(identity)
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[k] += (response.get("usage") or {}).get(k, 0) or 0
        statuses[record["status"]] += 1
        if (record.get("provider_error") or {}).get("type") == "UnconfirmedRequest":
            statuses["unconfirmed_reservations"] += 1
        cost += Decimal(record["estimated_usd"])
        started = min(started, request["started_at"])
        latest_response = max(latest_response, response["finished_at"])
        child = record["child"] or {}
        children = groups[slot["seed"], slot["arm"]]
        best = children[-1]["best_certified"] if children else 0.0
        value = None
        if record["status"] == "valid":

            trace = json.loads(record["search_trace"])
            verified = packing.certify(trace["layout"])
            if (trace["status"] != "valid" or trace["certified_sum"] != verified["certified_sum"]
                    or child["metrics"]["combined_score"]!=float(Decimal(verified["certified_sum"])/packing.BOUND)):
                raise ValueError("Valid child disagrees with decimal certification")
            value = float(Decimal(verified["certified_sum"]))
            best = max(best, value)
        if not abs(best - record["population"]["best_search"]*float(packing.BOUND)) < 1e-12:
            raise ValueError("Population best disagrees with certified trajectory")
        row = slot | {"status": record["status"], "representation": record["representation"],
                      "parent_id": record["parent_id"], "parent_generation": record["parent_generation"],
                      "child_id": child.get("id"), "child_generation": child.get("generation"),
                      "certified_sum": value, "best_certified": best, "admitted": record["population"]["admitted"],
                      "occupied_cells": record["population"]["coverage_cells"]}
        attempts.append(row)
        children.append(row)
        stats=eligible[slot["arm"], record["parent_generation"]]
        stats["attempts"]+=1
        stats["forced_original"]+=record["forced"]
        stats[f"selected_{record['representation']}"]+=1
        for form in FORMS:
            status=record["eligibility"].get(form,{}).get("status","not_screened")
            stats[f"{form}_{status}"]+=1
    if cost != Decimal(completion["estimated_usd"]):
        raise ValueError("Spending ledger differs from completion")
    if (datetime.fromisoformat(lock["locked_utc"]).timestamp() < latest_response
            or datetime.fromisoformat(lock["locked_utc"]).timestamp() >
               min(p.stat().st_mtime for p in root.glob("certificates/*.json"))):
        raise ValueError("Winner lock is out of order")
    for block, trials in sorted(groups.items()):
        seed, arm = block
        key = f"{seed}-{arm}"
        winner = lock["winners"][key]
        cert = read(root/"certificates"/f"{key}.json")
        result = cert["evaluation"]
        no_winner = result["status"] == "no_certified_winner"
        value = Decimal(0) if no_winner else Decimal(result["certified_sum"])
        if (len(trials)!=protocol["calls_per_run"] or no_winner!=(winner["position"]==0)
                or winner["sha256"]!=cert["source_sha256"] or winner["sha256"]!=digest(winner["source"])
                or (not no_winner and any(result[k]!=v for k,v in packing.certify(result["layout"]).items()))
                or float(value)!=trials[-1]["best_certified"]):
            raise ValueError(f"Certified winner or schedule mismatch: {key}")
        if not no_winner:
            layouts[key] = result
        admitted = [r for r in trials if r["admitted"]]
        reused = [r for r in trials if r["parent_generation"]>0]
        if {r["parent_id"] for r in reused} - {r["child_id"] for r in admitted}:
            raise ValueError("A lineage parent is absent from admitted children")
        valid=sum(r["status"]=="valid" for r in trials)
        timeouts=sum(r["status"]=="timeout" for r in trials)
        invalid=sum(r["status"]=="invalid" for r in trials)
        runs.append({"seed":seed,"arm":arm,"raw_sum":None if no_winner else float(result["raw_sum"]),
                     "has_certified_winner":not no_winner,"certified_sum":None if no_winner else float(value),
                     "fixed_budget_score":float(value),
                     "gain_vs_uncertified_starter_raw":None if no_winner else float(value-starter),
                     "shortfall":None if no_winner else float(packing.BOUND-value),
                     "shortfall_percent":None if no_winner else float((packing.BOUND-value)/packing.BOUND*100),
                     "attempts":len(trials),"valid":valid,"invalid":invalid,"timeout":timeouts,
                     "invalid_rate_including_timeouts":(invalid+timeouts)/len(trials),
                     "timeout_rate":timeouts/len(trials),"admitted":len(admitted),
                     "evolved_parent_attempts":len(reused),"unique_evolved_parents":len({r["parent_id"] for r in reused}),
                     "max_admitted_depth":max((r["child_generation"] for r in admitted),default=0),
                     "winner_depth":winner["generation"],"occupied_cells":trials[-1]["occupied_cells"]})
    fields=sorted({key for stats in eligible.values() for key in stats})
    breakdown=[{"arm":arm,"parent_generation":gen,**{k:stats[k] for k in fields}}
               for (arm,gen),stats in sorted(eligible.items())]
    result = {"profile":protocol["profile"],"slots":len(plan),"runs":len(keys),
              "counts":dict(statuses),"provider_ids":len(ids),"token_usage":dict(usage),
              "estimated_api_usd":str(cost),"starter_uncertified_raw_sum":str(starter),
              "published_bound":str(packing.BOUND), "certified_winners":len(layouts),
              "elapsed_seconds":datetime.fromisoformat(completion["completed_utc"]).timestamp()-started}
    return protocol, attempts, runs, layouts, breakdown, result


def analyze(root, output):
    protocol, attempts, runs, layouts, breakdown, summary = audit(root)
    output.mkdir(parents=True,exist_ok=True)
    stats=[]
    for arm in ARMS:
        t=[r for r in runs if r["arm"]==arm]
        values=[r["fixed_budget_score"] for r in t]
        certified=[r for r in t if r["has_certified_winner"]]
        stats.append({"arm":arm,"mean":mean(values),"sd":stdev(values) if len(values)>1 else None,
                      "best":max(values),"certified_runs":len(certified),
                      "mean_certified_only":mean(r["certified_sum"] for r in certified) if certified else None,
                      "mean_gain_vs_uncertified_starter_raw":mean(r["gain_vs_uncertified_starter_raw"] for r in certified) if certified else None,
                      "mean_shortfall":mean(r["shortfall"] for r in certified) if certified else None,
                      "mean_shortfall_percent":mean(r["shortfall_percent"] for r in certified) if certified else None,
                      "invalid_rate_including_timeouts":mean(r["invalid_rate_including_timeouts"] for r in t),
                      "timeout_rate":mean(r["timeout_rate"] for r in t)})
    by_seed={(r["seed"],r["arm"]):r["fixed_budget_score"] for r in runs}
    paired=[{"seed":seed,"comparison":f"{one} minus {two}",
             "delta_radius_sum":by_seed[seed,one]-by_seed[seed,two]}
            for seed in protocol["seeds"] for one,two in (
                ("adaptive","random"),("adaptive","standard"),("random","standard"))]
    totals = []
    for arm in ARMS:
        rows = [row for row in breakdown if row["arm"] == arm]
        totals.append({"arm": arm, **{k: sum(row[k] for row in rows)
                                     for k in breakdown[0] if k not in ("arm","parent_generation")}})
    for file,rows in (("attempts",attempts),("runs",runs),("strategies",stats),
                      ("paired",paired),("representation-by-generation",breakdown),("representation-totals",totals)):
        write_csv(output/f"{file}.csv",rows)
    save(output/"audit.json",summary)
    primary=mean(r["delta_radius_sum"] for r in paired if r["comparison"]=="adaptive minus random")
    (output/"summary.md").write_text(
        f"# Experiment 5 — {protocol['profile']}\n\n"
        f"{summary['slots']} reserved slots across {summary['runs']} runs. {summary['certified_winners']} certified winners.\n\n"
        f"Mean paired adaptive minus random radius sum **{primary:+.9f}**. "
        "The paired seeds are exploratory. Fresh-process checks certify the same instance. "
        "Offline-mock values are integration evidence only.\n"
    )
    figures(output, protocol, attempts, runs, layouts, 0.0)


def figures(out, protocol, attempts, runs, layouts, start):
    from matplotlib.patches import Circle

    label=f"Experiment 5 · {protocol['profile'].replace('-', ' ')}"
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False})
    fig,(a,b)=plt.subplots(1,2,figsize=(11.3,4.9),layout="constrained")
    for arm,color in COLORS.items():
        groups=[[r["best_certified"] for r in attempts if r["arm"]==arm and r["seed"]==seed]
                for seed in protocol["seeds"]]
        for group in groups:
            a.step(range(len(group)+1),[float(start),*group],where="post",color=color,alpha=.21)
        a.step(range(len(groups[0])+1),[float(start),*[mean(v) for v in zip(*groups)]],
               where="post",label=arm.title(),color=color,linewidth=2)
    for seed in protocol["seeds"]:
        series=[next(r["fixed_budget_score"] for r in runs if r["seed"]==seed and r["arm"]==arm) for arm in ARMS]
        b.plot(range(3),series,color="#A0AEB9",linewidth=1)
        b.scatter(range(3),series,c=[COLORS[a] for a in ARMS],edgecolors="white",zorder=3)
    for ax in (a,b):
        ax.axhline(float(packing.BOUND),linestyle="--",linewidth=1,color="#536678")
        ax.set_ylabel("Certified radius sum (0 if no feasible layout)")
        ax.grid(axis="y",alpha=.16)
    a.set(xlabel="Mutation slots",title="A   Best-so-far progress")
    b.set(xticks=range(3),xticklabels=[arm.title() for arm in ARMS],title="B   Final paired runs")
    a.legend(frameon=False)
    fig.suptitle(f"{label} • Dashed line shows the Figure 14 bound (2.635)",fontweight="bold")
    export(fig,out,"stage5-packing-performance")

    fig,axes=plt.subplots(1,3,figsize=(11.3,4.9),layout="constrained")
    for ax,arm in zip(axes,ARMS):
        eligible_runs=[r for r in runs if r["arm"]==arm and r["has_certified_winner"]]
        if not eligible_runs:
            ax.set_axis_off()
            ax.text(.5,.5,f"{arm.title()}\nNo certified layout",ha="center",va="center",
                    transform=ax.transAxes)
            continue
        best=max(eligible_runs,key=lambda r: (r["certified_sum"],-r["seed"]))
        data=layouts[f'{best["seed"]}-{arm}']
        for (x,y),r in zip(data["layout"]["centers"],data["certified_radii"]):
            ax.add_patch(Circle((x,y),float(r),facecolor=COLORS[arm],edgecolor="white",alpha=.67))
        ax.set(xlim=(0,1),ylim=(0,1),aspect="equal",xticks=[],yticks=[],
               title=f'{arm.title()} · seed {best["seed"]}\nCertified sum {best["certified_sum"]:.6f}')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#536678")
    fig.suptitle(f"{label} • Best certified layouts by strategy",fontweight="bold")
    export(fig,out,"stage5-certified-layouts")
