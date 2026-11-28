"""Verify both circle layouts from the decimal coordinates shipped with this project."""

import argparse
import importlib.util
import itertools
import json
from decimal import Decimal, localcontext
from pathlib import Path

CODE = Path(__file__).resolve().parent
DATA = CODE.parent / "data"


def validate(circles):
    if len(circles) != 26 or any(len(circle) != 3 for circle in circles):
        raise ValueError("Expected 26 circles represented by (x, y, radius)")
    for x, y, radius in circles:
        if radius <= 0 or min(x - radius, y - radius, 1 - x - radius, 1 - y - radius) < 0:
            raise ValueError("Invalid radius or circle outside the unit square")
    for first, second in itertools.combinations(circles, 2):
        x, y, radius = first
        other_x, other_y, other_radius = second
        distance_squared = (x - other_x) ** 2 + (y - other_y) ** 2
        if distance_squared < (radius + other_radius) ** 2:
            raise ValueError("Overlapping circles")
    return sum(radius for _, _, radius in circles)


def rerun_openevolve():
    example = CODE / "examples" / "circle_packing"
    spec = importlib.util.spec_from_file_location("circle_packing_evaluator", example / "evaluator.py")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    for name in ("initial_program.py", "best_program.py"):
        result = evaluator.evaluate(str(example / name))
        if result["validity"] != 1.0:
            raise ValueError(f"OpenEvolve evaluator rejected {name}")
        print(f"{name}: {result['sum_radii']:.12f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun-openevolve", action="store_true")
    args = parser.parse_args()
    published = json.loads(
        (DATA / "alphaevolve-figure14-circles.json").read_text(), parse_float=Decimal
    )
    upstream = json.loads((DATA / "openevolve-packing.json").read_text(), parse_float=Decimal)
    epsilon = Decimal("0.000000001")
    with localcontext() as context:
        context.prec = 60
        adjusted = [
            (x, y, radius - epsilon)
            for (x, y), radius in zip(upstream["centers"], upstream["radii"], strict=True)
        ]
        print(f"AlphaEvolve Figure 14: {validate(published):.12f}")
        print(f"Saved OpenEvolve construction (adjusted radii): {validate(adjusted):.12f}")
    if args.rerun_openevolve:
        rerun_openevolve()


if __name__ == "__main__":
    main()
