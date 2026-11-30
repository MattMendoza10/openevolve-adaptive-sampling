"""Controlled refactors of the six saved minimization solvers."""

import ast
import copy
import io
import token
import tokenize

# Extract the first top-level grid loop in solve. These are the bindings
# that the loop reassigns and subsequent search code reads.
GRID_BINDINGS = {
    "fixed-exploit-11": (),
    "fixed-exploit-12": (),
    "fixed-explore-11": ("bx", "by", "bv"),
    "fixed-explore-12": ("evaluated", "min_val", "best_x", "best_y"),
    "stock-11": ("bx", "by", "bv"),
    "stock-12": ("best_v", "best_x", "best_y"),
}
VARIANTS = ("original", "modular", "explicit")


def _solve(tree):
    return next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solve"
    )


def _modular(source, parent):
    tree = ast.parse(source)
    loop = next(node for node in _solve(tree).body if isinstance(node, ast.For))
    helper = "sample_initial_grid"
    if helper in {t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)}:
        raise ValueError(f"Name collision: {helper}")
    lines = source.splitlines(keepends=True)
    block = lines[loop.lineno - 1 : loop.end_lineno]
    bindings = GRID_BINDINGS[parent]
    header = [f"    def {helper}():\n"]
    if bindings:
        header.append(f"        nonlocal {', '.join(bindings)}\n")
    replacement = header + ["    " + line if line.strip() else line for line in block]
    replacement += [f"\n    {helper}()\n"]
    lines[loop.lineno - 1 : loop.end_lineno] = replacement
    return "".join(lines)


def _is_clamp(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "max"
        and len(node.args) == 2
        and not node.keywords
        and isinstance(node.args[0], ast.Constant | ast.UnaryOp)
        and isinstance(inner := node.args[1], ast.Call)
        and isinstance(inner.func, ast.Name)
        and inner.func.id == "min"
        and len(inner.args) == 2
        and not inner.keywords
    )


def _explicit(source):
    # Lift the inner min of standalone clamp assignments. In pair assignments
    # finish the first clamp before evaluating the second and unpack afterward.
    tree = ast.parse(source)
    names = {t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)}
    lines = source.splitlines(keepends=True)
    changes = 0
    for node in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0), reverse=True):
        if not isinstance(node, ast.Assign) or node.lineno != node.end_lineno:
            continue
        values = node.value.elts if isinstance(node.value, ast.Tuple) else (node.value,)
        if not values or not all(_is_clamp(value) for value in values):
            continue
        line = lines[node.lineno - 1]
        if line[:node.col_offset].strip() or line.encode()[node.end_col_offset:].strip():
            continue
        indent = line[:node.col_offset]
        assignment = copy.deepcopy(node)
        replacements, emitted = [], []
        for value in values:
            changes += 1
            upper, clipped = f"upper_limited_{changes}", f"clipped_{changes}"
            if {upper, clipped} & names:
                raise ValueError("Name collision in explicit clamp")
            emitted.append(f"{indent}{upper} = {ast.unparse(value.args[1])}\n")
            clamp = f"max({ast.unparse(value.args[0])}, {upper})"
            if len(values) > 1:
                emitted.append(f"{indent}{clipped} = {clamp}\n")
                clamp = clipped
            replacements.append(ast.parse(clamp, mode="eval").body)
        if isinstance(assignment.value, ast.Tuple):
            assignment.value.elts = replacements
        else:
            assignment.value = replacements[0]
        lines[node.lineno - 1 : node.lineno] = emitted + [indent + ast.unparse(assignment) + "\n"]
    if not changes:
        raise ValueError("No supported clamp assignments")
    return "".join(lines)


def representations(source, parent):
    versions = {"original": source, "modular": _modular(source, parent), "explicit": _explicit(source)}
    for version in versions.values():
        compile(version, f"<{parent}>", "exec")
    return versions


def characteristics(source):
    lines = source.splitlines()
    counts = {
        "lines": len(lines),
        "nonblank_lines": sum(bool(line.strip()) for line in lines),
        "python_tokens": None,
        "function_count": None,
        "cyclomatic_complexity": None,
    }
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        counts["python_tokens"] = sum(
            t.type in (token.NAME, token.NUMBER, token.STRING, token.OP)
            for t in tokens
        )
    except (SyntaxError, tokenize.TokenError):
        pass
    try:
        nodes = list(ast.walk(ast.parse(source)))
    except SyntaxError:
        return counts
    count_functions = sum(isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) for n in nodes)
    # Sum across functions plus decision points. Document the rule for reproducibility.
    decisions = sum(
        isinstance(n, ast.If | ast.IfExp | ast.For | ast.AsyncFor | ast.While | ast.ExceptHandler)
        for n in nodes
    )
    decisions += sum(len(n.values) - 1 for n in nodes if isinstance(n, ast.BoolOp))
    decisions += sum(1 + len(n.ifs) for n in nodes if isinstance(n, ast.comprehension))
    counts.update(function_count=count_functions, cyclomatic_complexity=count_functions + decisions)
    return counts
