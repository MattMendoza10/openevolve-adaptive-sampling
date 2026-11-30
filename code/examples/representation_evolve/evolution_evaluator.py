"""OpenEvolve adapter and isolated held-out evaluation for Experiment 4."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

TIMEOUT = 5
RESERVED = (6201, 6202)


def evaluate(program_path):
    from openevolve.evaluation_result import EvaluationResult
    from examples.representation_evolve.run_pilot import evaluate as evaluate_source

    result = evaluate_source(Path(program_path).read_text(), "search")
    metrics = {"combined_score": result["fitness"]} if result["valid"] else {"invalid": 1.0}
    return EvaluationResult(metrics=metrics, artifacts={"search_trace": json.dumps(result)})


def holdout(source):
    with TemporaryDirectory(prefix="representation-evolve-heldout-") as tmp:
        child = Path(tmp) / "program.py"
        child.write_text(source)
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(child)],
                cwd=tmp, env={"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C.UTF-8"},
                timeout=TIMEOUT, capture_output=True, check=True,
            )
            return json.loads(result.stdout)
        except (subprocess.SubprocessError, ValueError) as exc:
            return {"valid": False, "fitness": 0, "error": type(exc).__name__, "cases": []}


if __name__ == "__main__":
    import contextlib

    sys.path.insert(0, str(Path(__file__).parent))
    from evaluate import PRNG_SEEDS, landscapes, run

    def cases():
        for seed in RESERVED:
            yield from landscapes(seed)

    with contextlib.redirect_stdout(sys.stderr):
        scores = run(sys.argv[1], cases, PRNG_SEEDS[:1])
    if not scores["valid"]:
        scores["fitness"] = 0
    print(json.dumps(scores, allow_nan=False))
