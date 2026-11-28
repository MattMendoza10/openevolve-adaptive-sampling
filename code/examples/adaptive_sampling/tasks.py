"""Two deterministic optimization benchmarks that need only the standard library."""

import argparse
import contextlib
import importlib.util
import itertools
import json
import math
import random
import sys

TASKS = ("minimize", "coverage")
CASES = {"dev": 127, "test": 839, "smoke": 377}

INITIAL_PROGRAMS = {
    "minimize": """def solve(objective):
    points = [(i * 1.25, j * 1.25) for i in range(-4, 4) for j in range(-4, 4)]
    return min(points, key=lambda p: objective(*p))
""",
    "coverage": """def solve(group_count, k, score):
    return sorted(range(group_count), key=lambda i: score((i,)), reverse=True)[:k]
""",
}

PROMPTS = {
    "minimize": """Improve the Python solve(objective) function for bounded two-dimensional
black-box minimization. Return a pair (x, y) in [-5, 5] squared. You may call
objective(x, y) at most 64 times per problem instance. The evaluator tests
several shifted, rotated multimodal functions and rewards low mean regret.
Use only the Python standard library. Treat the objective as a black box.""",
    "coverage": """Improve Python solve(group_count, k, score) for black-box weighted
maximum coverage. Return k distinct integer group indices from range(group_count).
score(indices) returns the total weight of the union covered by up to k distinct
group indices. You may call score at most 64 times per instance. Maximize the
score of the returned subset. Use only the Python standard library.""",
}


def load_solver(path):
    spec = importlib.util.spec_from_file_location("candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.solve


def minimize_score(solve, rng):
    regrets = []
    for case in range(8):
        dx, dy = (rng.uniform(-2.5, 2.5) for _ in range(2))
        angle = rng.uniform(0, math.pi)
        cosine, sine = math.cos(angle), math.sin(angle)
        frequency = 1.0 if case % 2 else 0.65
        evaluations = 0

        def objective(x, y):
            nonlocal evaluations
            evaluations += 1
            if evaluations > 64 or not (-5 <= x <= 5 and -5 <= y <= 5):
                raise ValueError("Objective budget or coordinate bounds exceeded")
            u = (x - dx) * cosine + (y - dy) * sine
            v = (y - dy) * cosine - (x - dx) * sine
            return u * u + 1.3 * v * v + 6 * (
                2 - math.cos(2 * math.pi * frequency * u)
                - math.cos(2 * math.pi * frequency * v)
            )

        point = solve(objective)
        # The evaluator grades the returned point separately from the search budget.
        if evaluations > 64:
            raise ValueError("Objective budget exceeded")
        evaluations = 0
        regrets.append(objective(*point))
    return 1 / (1 + sum(regrets) / (4 * len(regrets)))


def coverage_score(solve, rng):
    ratios = []
    for case in range(8):
        item_count, group_count, k = 36, 14, 3 + case % 2
        weights = tuple(rng.randint(1, 12) for _ in range(item_count))
        groups = []
        for index in range(group_count):
            region = range((index % 3) * 8, (index % 3) * 8 + 20)
            group = rng.sample(region, 7) + rng.sample(range(item_count), 2)
            groups.append(tuple(dict.fromkeys(group)))
        groups = tuple(groups)

        def value(indices):
            return sum(weights[item] for item in {j for i in indices for j in groups[i]})

        def validate(indices, minimum):
            if not minimum <= len(indices) <= k or any(
                type(i) is not int or not 0 <= i < group_count for i in indices
            ):
                raise ValueError("Invalid group indices")
            if len(set(indices)) != len(indices):
                raise ValueError("Group indices must be distinct")

        evaluations = 0

        def score(indices):
            nonlocal evaluations
            evaluations += 1
            if evaluations > 64:
                raise ValueError("Coverage query budget exceeded")
            indices = tuple(indices)
            validate(indices, 0)
            return value(indices)

        selected = tuple(solve(group_count, k, score))
        validate(selected, k)
        if evaluations > 64:
            raise ValueError("Coverage query budget exceeded")
        optimum = max(value(indices) for indices in itertools.combinations(range(group_count), k))
        ratios.append(value(selected) / optimum)
    return sum(ratios) / len(ratios)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("split", choices=CASES)
    parser.add_argument("program")
    args = parser.parse_args()
    scorer = minimize_score if args.task == "minimize" else coverage_score
    with contextlib.redirect_stdout(sys.stderr):
        score = scorer(load_solver(args.program), random.Random(CASES[args.split]))
    print(json.dumps({"combined_score": score}, allow_nan=False))


if __name__ == "__main__":
    main()


class ScriptedLLM:
    """Exercise generation failures and evaluator failures without network access."""

    def __init__(self, config):
        self.task = config.name.removeprefix("scripted-")
        self.calls = 0

    async def generate_with_context(self, system_message, messages, **kwargs):
        self.calls += 1
        self.last_usage = {"total_tokens": 10}
        if self.calls == 1:
            return ""
        if self.calls == 3:
            return "def solve("
        code = INITIAL_PROGRAMS[self.task]
        if self.task == "coverage":
            code = """def solve(group_count, k, score):
    selected = []
    for _ in range(k):
        remaining = [i for i in range(group_count) if i not in selected]
        selected.append(max(remaining, key=lambda i: score([*selected, i])))
    return selected
"""
        return code + f"\n# Scripted attempt {self.calls}\n"
