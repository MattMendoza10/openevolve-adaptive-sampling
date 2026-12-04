"""Isolated evaluation on a single reserved Experiment 6 benchmark batch."""
import contextlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "representation_evolve"))
    from evaluate import PRNG_SEEDS, landscapes, run

    path, seed = sys.argv[1:]
    with contextlib.redirect_stdout(sys.stderr):
        score = run(path, lambda: landscapes(int(seed)), PRNG_SEEDS[:1])
    print(json.dumps(score, allow_nan=False))
