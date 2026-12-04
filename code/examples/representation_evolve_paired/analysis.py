"""Audit the shared-probe journal and render paired Experiment 6 comparisons."""

from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from examples.representation_evolve.analyze import write_csv
from examples.representation_evolve.analyze_adaptive import interval
from examples.representation_evolve.plot_selection import export, plt
from . import runner as run

COLORS = {"ers": "#365D88", "aers": "#007562"}
FORM_COLORS = {"original": "#365D88", "modular": "#007562", "explicit": "#A04C20"}


def best(records):
    winner = run.shared.winner(records)
    return winner["offspring_fitness"] if winner else 0


def audit(root):
    protocol, slots, parents, sources = run.load(root)
    completed = run.read(root / "completed.json")
    wanted = {f'{x["position"]:04d}' for x in slots}
    for kind in ("request", "response", "record"):
        if {p.parent.name for p in root.glob(f"attempts/*/{kind}.json")} != wanted:
            raise ValueError(f"Missing or unexpected {kind} records")
    history, ids, usage, status = {}, set(), Counter(), Counter()
    statuses_by_arm = defaultdict(Counter)
    token_by_arm = defaultdict(Counter)
    cost_by_arm = defaultdict(Decimal)
    spend, provider_seconds = Decimal(0), 0
    first, last = float("inf"), 0
    for slot, form, source, baseline, records, history in run.spool(root, slots, sources, parents, protocol, audit=True):
        record, response = run.checked_record(root / "attempts" / f'{slot["position"]:04d}', slot, form, source, baseline)
        records.append(record)
        identity = (response.get("raw_response") or {}).get("id")
        if identity:
            if identity in ids:
                raise ValueError("Duplicate provider response ID")
            ids.add(identity)
        arm = slot["arm"]
        status[record["status"]] += 1
        statuses_by_arm[arm][record["status"]] += 1
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            count = (response.get("usage") or {}).get(key) or 0
            usage[key] += count
            token_by_arm[arm][key] += count
        if protocol["profile"] != "offline-smoke":
            cost = run.shared.estimated_attempt_cost(response)
            spend += cost
            cost_by_arm[arm] += cost
        provider_seconds += response["seconds"]
        first = min(first, record["started_at"])
        last = max(last, record["finished_at"])
    lock = run.read(root / "locked-winners.json")
    lock_time = datetime.fromisoformat(lock["locked_utc"]).timestamp()
    names = {f"{block}__{arm}" for block, arm in history}
    if (completed["attempts"] != len(slots) or completed["winners"] != len(names)
            or completed["estimated_usd"] != str(spend) or lock_time < last
            or set(lock["winners"]) != names or {p.stem for p in root.glob("heldout/*.json")} != names):
        raise ValueError("Completion or winner lock disagrees with the journal")
    curves, runs, allocations = [], [], []
    for (block, arm), records in sorted(history.items()):
        name = f"{block}__{arm}"
        path = root / "heldout" / f"{name}.json"
        heldout = run.read(path)
        winner = lock["winners"][name]
        top = run.shared.winner(records)
        expected = None
        if top:
            rel = f'attempts/{top["position"]:04d}/offspring.py'
            expected = dict(source=rel, sha256=run.digest((root / rel).read_text()), call=top["call"],
                            search_fitness=top["offspring_fitness"], representation=top["representation"])
        if (path.stat().st_mtime < lock_time or heldout["winner"] != winner or winner != expected
                or heldout["seeds"] != protocol["holdout_seeds"]):
            raise ValueError(f"Unverified held-out result: {name}")
        batches = heldout["evaluation"]["batches"]
        if winner and [b["landscape_seed"] for b in batches] != protocol["holdout_seeds"]:
            raise ValueError(f"Wrong held-out batch: {name}")
        valid = bool(winner) and all(b["valid"] and len(b["cases"]) == 8 for b in batches)
        vals = [c["objective_value"] for b in batches for c in b["cases"]] if valid else []
        held_fitness = 1 / (1 + sum(vals) / (4 * len(vals))) if valid else 0
        if heldout["evaluation"]["valid"] != valid or heldout["evaluation"]["fitness"] != held_fitness:
            raise ValueError(f"Held-out score disagrees with its traces: {name}")
        calls = [r["representation"] for r in records[9:]]
        row = dict(block=block, parent=records[0]["parent"], repetition=records[0]["repetition"], arm=arm,
                   call9=best(records[:9]), final_search=best(records), search_improvement=best(records)-best(records[:9]),
                   heldout_fitness=held_fitness, heldout_valid=valid, call10=calls[0],
                   switches=sum(a != b for a,b in zip(calls,calls[1:])),
                   **{f"followup_{form}": calls.count(form) for form in run.shared.VARIANTS})
        runs.append(row)
        for i, record in enumerate(records, 1):
            curves.append(dict(block=block, arm=arm, call=i, best_search=best(records[:i])))
            if i > 9:
                allocations.append(dict(block=block, arm=arm, call=i, form=record["representation"]))
    audit = dict(profile=protocol["profile"], requests=len(slots), shared_requests=protocol["shared_attempts"],
                 paired_runs=len(runs)//2, response_ids=len(ids), status=dict(status),
                 status_by_phase_arm=dict(statuses_by_arm), tokens=dict(usage), tokens_by_phase_arm=dict(token_by_arm),
                 estimated_usd=str(spend), cost_by_phase_arm={k:str(v) for k,v in cost_by_arm.items()},
                 provider_seconds=provider_seconds,
                 wall_seconds=datetime.fromisoformat(completed["completed_utc"]).timestamp()-first)
    return protocol, runs, curves, allocations, audit


def compare(runs):
    groups = defaultdict(dict)
    for row in runs:
        groups[row["block"]][row["arm"]] = row
    pairs, parents = [], defaultdict(list)
    metrics = ("heldout_fitness", "search_improvement")
    for block, group in sorted(groups.items()):
        a, e = group["aers"], group["ers"]
        if (a["call9"],a["call10"]) != (e["call9"],e["call10"]):
            raise ValueError(f"Call 9 or 10 mismatch: {block}")
        row = dict(block=block, parent=a["parent"], repetition=a["repetition"], call9=a["call9"], call10=a["call10"],
                   **{key: a[key] - e[key] for key in metrics})
        pairs.append(row)
        parents[a["parent"]].append(row)
    aggregate = [dict(parent=p, **{key:mean(r[key] for r in rows) for key in metrics})
                 for p, rows in sorted(parents.items())]
    contrasts = []
    for key in metrics:
        differences = [r[key] for r in aggregate]
        lo, hi = interval(differences)
        contrasts.append(dict(outcome=key, mean_paired_difference=mean(differences),
                              ci_low=lo, ci_high=hi, parents_aers_higher=sum(d>0 for d in differences)))
    return pairs, aggregate, contrasts


def figures(out, protocol, runs, curves, allocations, parents, contrasts):
    plt.rcParams.update({"pdf.fonttype":42, "font.size":11, "axes.spines.top":False, "axes.spines.right":False})
    fig, ax = plt.subplots(figsize=(7.5,4.2),layout="constrained")
    calls = range(1, protocol["calls_per_arm"]+1)
    for arm, color in COLORS.items():
        values = [mean(row["best_search"] for row in curves if row["arm"]==arm and row["call"]==i) for i in calls]
        ax.step(calls, values, where="post", color=color, label=arm.upper(), linewidth=2,
                linestyle="--" if arm=="ers" else "-")
    ax.axvline(9, color="#748493", linestyle=":", label="Shared probes end")
    ax.set(xlabel="Mutation attempt per arm",ylabel="Mean best search fitness",title="Shared probes, paired continuations")
    ax.legend(frameon=False)
    export(fig,out,"exp6-search-curves")

    fig, ax = plt.subplots(figsize=(7.5,4.2),layout="constrained")
    key = "heldout_fitness"
    result = contrasts[0]
    values = [r[key] for r in parents]
    center = result["mean_paired_difference"]
    ax.scatter(values,range(len(values)),color=COLORS["aers"])
    ax.errorbar(center,len(values),xerr=[[center-result["ci_low"]],[result["ci_high"]-center]],
                color="#173548",fmt="D",capsize=5)
    ax.axvline(0,color="#748493",linestyle=":")
    ax.set(yticks=range(len(values)+1),yticklabels=[p["parent"] for p in parents]+["Mean (95% bootstrap CI)"],
           xlabel="A-ERS − ERS final held-out fitness",title="Paired parent-level contrasts")
    export(fig,out,"exp6-heldout-paired")

    fig, ax = plt.subplots(figsize=(6.6,4.2),layout="constrained")
    for parent in parents:
        for seed in sorted({r["repetition"] for r in runs}):
            rows = [next((r for r in runs if r["parent"]==parent["parent"] and r["repetition"]==seed and r["arm"]==arm),None)
                    for arm in run.ARMS]
            if all(rows):
                ax.plot([0,1],[r["search_improvement"] for r in rows],color="#C0CAD3",marker="o",alpha=.55)
    ax.scatter([0,1],[mean(r["search_improvement"] for r in runs if r["arm"]==arm) for arm in run.ARMS],
               color=list(COLORS.values()),marker="D",zorder=3,label="Mean")
    ax.set(xticks=[0,1],xticklabels=["ERS","A-ERS"],ylabel="Best search gain after call 9",title="Paired post-probe improvements")
    ax.legend(frameon=False)
    export(fig,out,"exp6-postprobe")

    fig, ax = plt.subplots(figsize=(7.5,4.2),layout="constrained")
    calls = list(range(10,protocol["calls_per_arm"]+1))
    for form,color in FORM_COLORS.items():
        frequencies = [sum(r["form"]==form and r["arm"]=="aers" and r["call"]==i for r in allocations) for i in calls]
        ax.plot(calls,frequencies,marker="o",ms=3,color=color,label=form.title())
    ax.set(xlabel="Mutation attempt per arm",ylabel="Number of A-ERS pairs choosing form",title="A-ERS allocation after shared probes")
    ax.legend(frameon=False)
    export(fig,out,"exp6-allocation")


def analyze(root):
    protocol, runs, curves, allocations, study = audit(root)
    pairs, parents, contrasts = compare(runs)
    study["identical_call9_and_call10_pairs"] = len(pairs)
    study["aers_switches"] = sum(r["switches"] for r in runs if r["arm"]=="aers")
    study["allocations"] = {arm:dict(Counter(r["form"] for r in allocations if r["arm"]==arm)) for arm in run.ARMS}
    dest = root / "analysis"
    if dest.exists():
        if run.read(dest / "audit.json") != study:
            raise ValueError("Existing analysis differs from current audit")
        return
    with TemporaryDirectory(prefix=".paired-analysis-",dir=root) as scratch:
        out = Path(scratch) / "analysis"
        out.mkdir()
        for name, rows in (("runs",runs),("curves",curves),("allocations",allocations),
                           ("paired-repetitions",pairs),("paired-parents",parents),("contrasts",contrasts)):
            write_csv(out / f"{name}.csv",rows)
        run.save(out / "audit.json",study)
        figures(out,protocol,runs,curves,allocations,parents,contrasts)
        primary = contrasts[0]
        (out/"summary.md").write_text(
            f'# Experiment 6 · {protocol["profile"]}\n\n'
            f'{study["requests"]} requests, {len(pairs)} matched pairs and identical starts at call 9.\n\n'
            f'Primary paired held-out difference (A-ERS minus ERS): {primary["mean_paired_difference"]:+.6f} '
            f'[95% parent bootstrap {primary["ci_low"]:+.6f}, {primary["ci_high"]:+.6f}].\n'
            "See the parent and repetition tables for variation across pairs.\n")
        out.rename(dest)
