"""Recalculate a completed packing journal and its geometry without running model code."""

import argparse
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from examples.representation_evolve_circle_packing import analysis, runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, output = args.journal.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        parser.error("Use a new output directory outside the saved journal")
    protocol = runner.read(source / "protocol.json")
    if protocol["profile"] != "full" or not (source / "completed.json").is_file():
        parser.error("Provide the completed full packing journal")
    # Analysis compares archived numbers; the original runner still enforces
    # the current machine fingerprint before accepting an execution or resume.
    with patch.object(runner, "environment", return_value=protocol["environment"]):
        analysis.analyze(source, output)
    summary = runner.read(output / "audit.json")
    results = [runner.read(p)["evaluation"] for p in (source / "certificates").glob("*.json")]
    best = max(Decimal(r["certified_sum"]) for r in results if r["status"] == "valid")
    print(f"{summary['slots']} slots, {summary['certified_winners']} certified winners")
    print(f"Best certified radius sum: {best:.6f}; paper reference: {summary['published_bound']}")
    print(f"Audit and PDF/PNG figures: {output}")


if __name__ == "__main__":
    main()
