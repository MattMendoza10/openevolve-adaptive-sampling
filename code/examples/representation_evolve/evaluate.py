"""Subprocess evaluator with diagnostics, matching the existing minimize score."""

import contextlib
import importlib.util
import json
import math
import random
import sys
import time

PRNG_SEEDS = (61, 197)
EQUIVALENCE_LANDSCAPES = (1201, 1202)
SEARCH_LANDSCAPE = 1221
HELD_OUT_LANDSCAPES = (1241, 1242)
QUERY_LIMIT = 64


def landscapes(seed):
    """Generate the fixed black-box minimization benchmark landscapes."""
    rng = random.Random(seed)
    for case in range(8):
        dx, dy = (rng.uniform(-2.5, 2.5) for _ in range(2))
        angle = rng.uniform(0, math.pi)
        cosine, sine = math.cos(angle), math.sin(angle)
        frequency = 1.0 if case % 2 else 0.65

        def value(x, y):
            u = (x - dx) * cosine + (y - dy) * sine
            v = (y - dy) * cosine - (x - dx) * sine
            return u * u + 1.3 * v * v + 6 * (2 - math.cos(2 * math.pi * frequency * u) - math.cos(2 * math.pi * frequency * v))

        yield f"{seed}/{case}", value


def tie_landscapes():
    yield "flat", lambda x, y: 0.0
    yield "quantized", lambda x, y: float((int(abs(x)) + int(abs(y))) // 2)


def _load_solver(path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def _point(x, y):
    if not (-5 <= x <= 5 and -5 <= y <= 5):
        raise ValueError("Coordinate bounds exceeded or non-finite coordinate")
    return x, y


def run(path, cases, seeds):
    started = time.perf_counter()
    observations = []
    error = None
    try:
        for seed in seeds:
            random.seed(seed)
            solve = _load_solver(path)
            for name, value in cases():
                queries = []
                case = {"landscape": name, "solver_seed": seed, "queries": queries}
                observations.append(case)

                def objective(x, y):
                    if len(queries) >= QUERY_LIMIT:
                        case["violation"] = "Objective budget exceeded"
                        raise ValueError(case["violation"])
                    try:
                        x, y = _point(x, y)
                    except (ValueError, TypeError):
                        case["violation"] = "Invalid objective query coordinates"
                        raise
                    queries.append((x, y))
                    return value(x, y)

                point = _point(*solve(objective))
                if "violation" in case:
                    raise ValueError(case["violation"])
                case.update(returned=point, objective_value=value(*point), query_count=len(queries))
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    score = None
    if observations and error is None:
        score = 1 / (1 + sum(c["objective_value"] for c in observations) / (4 * len(observations)))
    return {
        "valid": error is None,
        "fitness": score,
        "error": error,
        "cases": observations,
        "seconds": time.perf_counter() - started,
    }


def equivalence_cases():
    for seed in EQUIVALENCE_LANDSCAPES:
        yield from landscapes(seed)
    yield from tie_landscapes()


if __name__ == "__main__":
    path, mode = sys.argv[1:]
    if mode == "equivalence":
        cases, seeds = equivalence_cases, PRNG_SEEDS
    else:
        cases, seeds = lambda: landscapes(SEARCH_LANDSCAPE), PRNG_SEEDS[:1]
    # Keep program output away from the JSON protocol.
    with contextlib.redirect_stdout(sys.stderr):
        result = run(path, cases, seeds)
    print(json.dumps(result, allow_nan=False))
