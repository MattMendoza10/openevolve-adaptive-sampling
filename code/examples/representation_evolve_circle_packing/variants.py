"""Conservative syntax-guided rewrites for circle-packing constructors."""

import ast
from pathlib import Path

from examples.representation_evolve.evolution_variants import (
    DYNAMIC, UNSUPPORTED, names, needs_old_value,
)
from examples.representation_evolve.run_pilot import digest, read, save
from .packing import inspect

VERSION = 1


def constructor(source):
    tree = ast.parse(source)
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "construct_packing"]
    if len(found) != 1 or found[0].decorator_list:
        raise ValueError("Requires one undecorated construct_packing function")
    return tree, found[0]


def modular(source):
    tree, fn = constructor(source)
    helper = "place_sample_ring"
    if helper in source or any(
        (isinstance(n, ast.Name) and n.id in DYNAMIC)
        or (isinstance(n, ast.Attribute) and n.attr in DYNAMIC) for n in ast.walk(fn)
    ):
        raise ValueError("Existing sampling helper or dynamic scope")
    i, loop = next((i,n) for i,n in enumerate(fn.body) if isinstance(n,ast.For))
    if (loop.orelse or any(isinstance(n, UNSUPPORTED) for n in ast.walk(loop))
            or not any(isinstance(n, ast.Subscript) and isinstance(n.ctx,ast.Store)
                       and isinstance(n.value, ast.Name) and n.value.id=="centers"
                       for n in ast.walk(loop))):
        raise ValueError("First top-level loop must directly assign centers")
    writes = names(loop, ast.Store)
    prior = fn.body[:i]
    if (any((names(s,ast.Load)|names(s,ast.Store)) & writes for s in prior)
            or needs_old_value([loop], writes) or needs_old_value(fn.body[i+1:], writes)
            or any(isinstance(n,(ast.Global,ast.Nonlocal)) for n in ast.walk(fn))):
        raise ValueError("Loop assigns names that may escape its scope")
    lines = source.splitlines(keepends=True)
    start, end = loop.lineno-1, loop.end_lineno
    chunk = lines[start:end]
    if (not chunk[0].startswith("    for ") or not chunk[-1].endswith("\n")
            or chunk[-1].encode()[loop.end_col_offset:].strip()
            or any(isinstance(n,ast.Constant) and isinstance(n.value,str) and n.lineno!=n.end_lineno
                   for n in ast.walk(loop))):
        raise ValueError("Unsupported source layout")
    lines[start:end] = [f"    def {helper}():\n", *["    "+s if s.strip() else s for s in chunk],
                        f"    {helper}()\n"]
    return "".join(lines)


def explicit(source):
    tree, fn = constructor(source)
    temp = "lower_clipped_centers"
    if temp in source or any(
        isinstance(n,ast.Name) and n.id=="np" and isinstance(n.ctx,ast.Store) for n in ast.walk(tree)
    ):
        raise ValueError("Name collision or NumPy alias reassignment")
    for node in fn.body:
        if (not isinstance(node,ast.Assign) or len(node.targets)!=1 or node.lineno!=node.end_lineno
                or not isinstance(node.targets[0],ast.Name) or node.targets[0].id!="centers"):
            continue
        value=node.value
        if (not isinstance(value,ast.Call) or ast.unparse(value.func)!="np.clip"
                or value.keywords or len(value.args)!=3):
            continue
        arg, lower, upper=value.args
        if (not isinstance(arg,ast.Name) or arg.id!="centers"
                or not all(isinstance(n,ast.Constant) and type(n.value) in (int,float)
                           for n in (lower,upper)) or lower.value>upper.value):
            continue
        lines=source.splitlines(keepends=True)
        original=lines[node.lineno-1]
        if original[:node.col_offset].strip() or original.encode()[node.end_col_offset:].strip():
            continue
        lines[node.lineno-1]=(
            f"    {temp} = np.maximum(centers, {ast.unparse(lower)})\n"
            f"    centers = np.minimum({temp}, {ast.unparse(upper)})\n")
        return "".join(lines)
    raise ValueError("No supported standalone scalar-bound NumPy clip")


def verified(source, cache, original_only=False, evaluator=inspect, allow_uncertified_seed=False):
    key=digest(source)
    info={"original":{"status":"eligible","sha256":key}}
    eligible={"original":source}
    if original_only:
        return info,eligible
    folder=Path(cache)/key
    marker=folder/"verification.json"
    if marker.exists():
        info=read(marker)
        eligible={v:(folder/f"{v}.py").read_text() for v,d in info.items() if d["status"]=="eligible"}
        if digest(eligible["original"])!=key or any(digest(s)!=info[v]["sha256"] for v,s in eligible.items()):
            raise ValueError("Cached packing source changed")
        return info,eligible
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"original.py").write_text(source)
    baseline=None
    for name,fn in (("modular",modular),("explicit",explicit)):
        try:
            code=fn(source)
        except (SyntaxError,ValueError,StopIteration) as error:
            info[name]={"status":"inapplicable","reason":str(error) or "No placement loop"}
            continue
        try:
            compile(code,"<packing-variant>","exec")
        except SyntaxError as error:
            info[name]={"status":"transformation_failed","reason":str(error)}
            continue
        if baseline is None:
            baseline=evaluator(source)
            save(folder/"original.json",baseline)
        observed=evaluator(code)
        (folder/f"{name}.py").write_text(code)
        save(folder/f"{name}.json",observed)
        allowed = baseline["status"] == "valid" or (
            allow_uncertified_seed and baseline.get("deterministic") and "layout" in baseline)
        passed = allowed and observed == baseline
        info[name]={"status":"eligible" if passed else "verification_failed","sha256":digest(code)}
        if passed:
            eligible[name]=code
        else:
            info[name]["reason"]=observed.get("reason","Ordered layout or certificate differed")
    save(marker,info)
    return info,eligible
