"""Evaluate a locked candidate on one reserved batch without any API access."""

import contextlib
import json
import sys
from pathlib import Path

# This script is called with Python's isolated mode, like the search evaluator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import HELD_OUT_LANDSCAPES, PRNG_SEEDS, landscapes, run


if __name__ == "__main__":
    source, seed_text = sys.argv[1:]
    seed = int(seed_text)
    if seed not in HELD_OUT_LANDSCAPES:
        raise ValueError("Only a reserved held-out batch may be evaluated")
    with contextlib.redirect_stdout(sys.stderr):
        score = run(source, lambda: landscapes(seed), PRNG_SEEDS[:1])
    print(json.dumps(score, allow_nan=False))
