"""Restricted, deterministic rewrites of evolving minimization solvers."""

import ast
from pathlib import Path

from .run_pilot import digest, equivalence, evaluate, read, save
from .variants import _explicit, _is_clamp, _solve

VERSION = 1
HELPER = "sample_initial_grid"
DYNAMIC = {"locals", "globals", "vars", "eval", "exec", "dir", "_getframe",
           "currentframe", "getframeinfo", "getouterframes", "stack"}
UNSUPPORTED = (ast.Return, ast.Yield, ast.YieldFrom, ast.Await, ast.AsyncFor,
               ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
               ast.Global, ast.Nonlocal, ast.Delete, ast.NamedExpr, ast.Import,
               ast.ImportFrom, ast.Try, ast.With, ast.Match, ast.comprehension)


def names(node, context):
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, context)}


def targets(node):
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        found = [targets(item) for item in node.elts]
        if all(item is not None for item in found):
            return set().union(*found)
    return None


def needs_old_value(statements, remaining):
    """Check reads of unbound loop locals until safely assigned in the suffix."""
    remaining = set(remaining)
    for node in statements:
        if not remaining:
            return False
        if isinstance(node, ast.Assign):
            if names(node.value, ast.Load) & remaining:
                return True
            for target in node.targets:
                bound = targets(target)
                if bound is None:
                    if names(target, ast.Load) & remaining:
                        return True
                else:
                    remaining -= bound
        elif isinstance(node, ast.For):
            if names(node.iter, ast.Load) & remaining:
                return True
            bound = targets(node.target)
            if bound is None and names(node.target, ast.Load) & remaining:
                return True
            if needs_old_value(node.body, remaining - (bound or set())):
                return True
            if needs_old_value(node.orelse, remaining):
                return True
        elif isinstance(node, (ast.If, ast.While)):
            if names(node.test, ast.Load) & remaining:
                return True
            if needs_old_value(node.body, remaining) or needs_old_value(node.orelse, remaining):
                return True
        elif isinstance(node, ast.AugAssign):
            if ((names(node, ast.Load) | names(node.target, ast.Store)) & remaining):
                return True
        elif names(node, ast.Load) & remaining:
            return True
    return False


def modular(source):
    tree = ast.parse(source)
    solve = _solve(tree)
    if ([a.arg for a in solve.args.posonlyargs + solve.args.args] != ["objective"]
            or solve.decorator_list):
        raise ValueError("Unsupported solve signature")
    for node in ast.walk(solve):
        if isinstance(node, ast.Name) and node.id in DYNAMIC:
            raise ValueError("Dynamic scope inspection")
        if isinstance(node, ast.Attribute) and node.attr in DYNAMIC:
            raise ValueError("Dynamic scope inspection")
        if (isinstance(node, ast.Name) and node.id == HELPER
                or isinstance(node, ast.FunctionDef) and node.name == HELPER):
            raise ValueError("Previously modularized or helper name collision")
    index, loop = next((i, node) for i, node in enumerate(solve.body) if isinstance(node, ast.For))
    if any(isinstance(node, UNSUPPORTED) for node in ast.walk(loop)):
        raise ValueError("Unsupported loop control flow or scope")
    if "objective" in names(solve, ast.Store) or not any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "objective" for node in ast.walk(loop)
    ):
        raise ValueError("No direct call to the objective parameter")
    prior = solve.body[:index]
    definite = set()
    for node in prior:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                definite.update(targets(target) or ())
    writes = names(loop, ast.Store)
    nonlocal_names = writes & definite
    if any(isinstance(node, (ast.Global, ast.Nonlocal)) and writes.intersection(node.names)
           for node in ast.walk(solve)):
        raise ValueError("Loop bindings overlap an existing scope declaration")
    temporary = writes - nonlocal_names
    if any((names(statement, ast.Load) | names(statement, ast.Store)) & temporary
           for statement in prior) or needs_old_value([loop], temporary):
        raise ValueError("Loop may read an ambiguous binding")
    if needs_old_value(solve.body[index + 1:], temporary):
        raise ValueError("Loop value may be read after extraction")
    # Guard against a local binding read in the iterable and source layouts the
    # line splice cannot safely preserve.
    lines = source.splitlines(keepends=True)
    block = lines[loop.lineno - 1:loop.end_lineno]
    indent = " " * loop.col_offset
    segment = ast.get_source_segment(source, loop)
    if (not block[0].startswith(indent + "for ") or not segment
            or block[-1].encode()[loop.end_col_offset:].strip()
            or any(isinstance(node, ast.Constant) and isinstance(node.value, str)
                   and node.lineno != node.end_lineno for node in ast.walk(loop))):
        raise ValueError("Unsupported loop source layout")
    header = [f"{indent}def {HELPER}():\n"]
    if nonlocal_names:
        header.append(f"{indent}    nonlocal {', '.join(sorted(nonlocal_names))}\n")
    lines[loop.lineno - 1:loop.end_lineno] = (
        header + ["    " + line if line.strip() else line for line in block]
        + [f"\n{indent}{HELPER}()\n"]
    )
    return "".join(lines)


def explicit(source):
    tree = ast.parse(source)
    if {"min", "max", "__builtins__"} & names(tree, ast.Store) or any(
        isinstance(n, (ast.arg, ast.alias, ast.FunctionDef, ast.ClassDef))
        and (getattr(n, "arg", None) or getattr(n, "asname", None) or getattr(n, "name", None))
        in {"min", "max", "__builtins__"} for n in ast.walk(tree)
    ):
        raise ValueError("Clamp builtins may be shadowed")
    for node in ast.walk(tree):
        if _is_clamp(node):
            lower = node.args[0]
            if isinstance(lower, ast.UnaryOp) and isinstance(lower.op, (ast.UAdd, ast.USub)):
                lower = lower.operand
            if not isinstance(lower, ast.Constant) or type(lower.value) not in (int, float):
                raise ValueError("Clamp lower bound is not a numeric literal")
    return _explicit(source)


def verified(source, cache, original_only=False):
    fingerprint = digest(source)
    if original_only:
        return {"original": {"status": "eligible", "sha256": fingerprint}}, {"original": source}
    folder = Path(cache) / fingerprint
    record = folder / "verification.json"
    if record.exists():
        saved = read(record)
        eligible = {variant: (folder / f"{variant}.py").read_text()
                    for variant, detail in saved.items() if detail["status"] == "eligible"}
        if any(digest(code) != saved[variant]["sha256"] for variant, code in eligible.items()):
            raise ValueError("Cached representation changed")
        return saved, eligible
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "original.py").write_text(source)
    saved = {"original": {"status": "eligible", "sha256": fingerprint}}
    eligible = {"original": source}
    checks = {}
    for variant, transform in (("modular", modular), ("explicit", explicit)):
        try:
            code = transform(source)
        except (SyntaxError, ValueError, StopIteration) as exc:
            saved[variant] = {"status": "inapplicable", "reason": str(exc) or "Missing sampling loop"}
            continue
        (folder / f"{variant}.py").write_text(code)
        try:
            compile(code, f"<{variant}>", "exec")
        except SyntaxError as exc:
            saved[variant] = {"status": "transformation_failed", "reason": str(exc)}
            continue
        if code in eligible.values():
            saved[variant] = {"status": "inapplicable", "reason": "Duplicate source"}
            continue
        for mode in ("equivalence", "search"):
            if mode not in checks:
                checks[mode] = evaluate(source, mode)
                save(folder / f"original.{mode}.json", checks[mode])
        outcomes = {}
        for mode, baseline in checks.items():
            evaluation = evaluate(code, mode)
            match = equivalence(baseline, evaluation)
            save(folder / f"{variant}.{mode}.json", {"checks": match, "evaluation": evaluation})
            outcomes[mode] = match
        passed = all(outcomes[mode]["passed"] and outcomes[mode]["cases"] == count
                     for mode, count in (("equivalence", 36), ("search", 8)))
        saved[variant] = {"status": "eligible" if passed else "verification_failed",
                          "sha256": digest(code), "checks": outcomes}
        if passed:
            eligible[variant] = code
    save(record, saved)
    return saved, eligible
