"""Run the offline reproducibility suite without modifying the archived results."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import run_selection
from .reproduce import DATA, NAMES, analyze, fixed_parent_smoke, portable_provenance, stage1_run
from .run_evolution import execute, prepare, protect
from .analyze_evolution import analyze as analyze_evolution
from .run_pilot import read
from argparse import Namespace
from decimal import Decimal


def validate(root):
    with patch.object(run_selection, "check_provenance", portable_provenance):
        suite = unittest.defaultTestLoader.loadTestsFromNames([
            f"examples.representation_evolve.{p.stem}"
            for p in sorted(Path("examples/representation_evolve").glob("test_*.py"))
        ])
        results = unittest.TextTestRunner().run(suite)
    if not results.wasSuccessful():
        raise ValueError("Offline unit tests failed")

    stage1_run(Namespace(action="smoke", output=root / "smoke-1", spend_cutoff_usd=None,
                         api_key_file=None, acknowledge_unconfirmed=False))
    if len(list((root / "smoke-1").glob("trials/*/record.json"))) != 3:
        raise ValueError("Experiment 1 smoke failed")
    fixed_parent_smoke(2, root / "smoke-2", DATA / NAMES[1])
    fixed_parent_smoke(3, root / "smoke-3", DATA / NAMES[2])
    fourth = root / "smoke-4"
    fourth.mkdir()
    prepare(fourth, True)
    execute(fourth, None, Decimal(4))
    analyze_evolution(fourth, fourth / "analysis")
    if read(fourth / "analysis/completion-audit.json")["heldout_valid"] != 3:
        raise ValueError("Experiment 4 smoke failed")

    for stage, files in {
        1: ("overall.csv", "paired-contrasts.csv"),
        2: ("overall.csv", "paired-contrasts.csv", "search-curves.csv"),
        3: ("strategy-metrics.csv", "paired-contrasts.csv", "search-curves.csv"),
    }.items():
        source = DATA / NAMES[stage]
        review = root / f"review-{stage}"
        analyze(stage, source, review, DATA / NAMES[max(1, stage - 1)])
        for artifact in files:
            if (source / "analysis" / artifact).read_bytes() != (review / "analysis" / artifact).read_bytes():
                raise ValueError(f"Regenerated results differ for Experiment {stage}/{artifact}")
        figures = [*review.glob("analysis/*.pdf"), *review.with_name(f"{review.name}-poster").rglob("*.pdf")]
        if not figures or any(not fig.with_suffix(".png").is_file() for fig in figures):
            raise ValueError(f"Missing PDF/PNG figures for Experiment {stage}")
        try:
            protect(source / "would-overwrite")
        except ValueError:
            pass
        else:
            raise ValueError(f"Original Experiment {stage} is unprotected by launcher")
        print(f"Experiment {stage}: statistics reproduced, {len(figures)} PDF/PNG pairs", flush=True)
    print("Four offline smokes, protected paths, prior statistics, and PDF/PNG generation passed.", flush=True)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Set PYTHONHASHSEED=0 before running the validation suite")
    with TemporaryDirectory(prefix="representation-evolve-validation-") as temp:
        validate(Path(temp))
