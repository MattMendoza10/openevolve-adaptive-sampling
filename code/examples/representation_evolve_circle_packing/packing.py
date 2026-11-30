"""Bounded evaluation and decimal certification for the 26-circle task."""

from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import os
import signal
import subprocess
import sys

BOUND = Decimal("2.635")
TRIM = Decimal("0.000000001")
TIMEOUT = 15
SEED = 61
MAX_RESULT_BYTES = 32768


class InvalidPacking(ValueError):
    pass


def certify(layout):
    """Check the decimal serialization without relying on NumPy or a solver score."""
    centers, radii = layout["centers"], layout["radii"]
    if len(centers) != 26 or len(radii) != 26 or any(len(p) != 2 for p in centers):
        raise InvalidPacking("Expected 26 circles")
    scalar = [v for p in centers for v in p] + list(radii)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in scalar):
        raise InvalidPacking("Nonfinite or nonnumeric coordinates or radii")
    with localcontext() as context:
        context.prec = 80
        rows = [(Decimal(str(x)), Decimal(str(y)), Decimal(str(r))-TRIM)
                for (x, y), r in zip(centers, radii)]
        for x, y, radius in rows:
            if radius <= 0:
                raise InvalidPacking("Nonpositive radius after the fixed certification trim")
            if min(x-radius, y-radius, 1-x-radius, 1-y-radius) < 0:
                raise InvalidPacking("Circle outside the unit square")
        for (x,y,a), (u,v,b) in combinations(rows, 2):
            if (x-u)**2+(y-v)**2 < (a+b)**2:
                raise InvalidPacking("Circles overlap")
        certified = sum(r for _, _, r in rows)
        return {"raw_sum": str(certified + TRIM*26), "certified_sum": str(certified),
                "certified_radii": [str(r) for _, _, r in rows]}


def one(source, timeout):
    with TemporaryDirectory(prefix="representation-packing-") as folder:
        temp = Path(folder)
        candidate = temp / "candidate.py"
        target = temp / "layout.json"
        candidate.write_text(source)
        child_env = {"PATH": os.defpath, "HOME": folder, "TMPDIR": folder, "LANG": "C",
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                     "VECLIB_MAXIMUM_THREADS": "1"}
        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(candidate), str(target)],
            cwd=folder, env=child_env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        finally:
            # A constructor can leave child processes behind even after returning.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if code or not target.is_file() or target.stat().st_size > MAX_RESULT_BYTES:
            raise InvalidPacking("Constructor failed or returned a malformed/nonfinite result")
        try:
            return json.loads(target.read_text())
        except (ValueError, OSError) as error:
            raise InvalidPacking("Malformed constructor output") from error


def inspect(source, timeout=TIMEOUT):
    try:
        first = one(source, timeout)
        second = one(source, timeout)
        if first != second:
            raise InvalidPacking("Constructor output differed in fresh processes")
        try:
            certificate = certify(first)
        except InvalidPacking as error:
            return {"status": "invalid", "reason": str(error), "layout": first,
                    "deterministic": True}
        return {"status": "valid", "layout": first, "deterministic": True, **certificate}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "reason": f"Constructor exceeded {timeout:g} seconds"}
    except (InvalidPacking, TypeError, KeyError, OverflowError) as error:
        return {"status": "invalid", "reason": str(error)}


def evaluate(program_path):
    from openevolve.evaluation_result import EvaluationResult

    outcome = inspect(Path(program_path).read_text())
    metrics = {}
    if outcome["status"] == "valid":
        metrics["combined_score"] = float(Decimal(outcome["certified_sum"]) / BOUND)
    return EvaluationResult(metrics=metrics, artifacts={"search_trace": json.dumps(outcome)})


def child(candidate, target):
    import importlib.util
    import random
    import resource
    import numpy as np

    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
    random.seed(SEED)
    np.random.seed(SEED)
    spec = importlib.util.spec_from_file_location("candidate", candidate)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    centers, radii, _ = module.run_packing()
    centers, radii = np.asarray(centers), np.asarray(radii)
    if centers.shape != (26, 2) or radii.shape != (26,):
        raise InvalidPacking("Expected centers (26, 2) and radii (26,)")
    Path(target).write_text(json.dumps(
        {"centers": centers.tolist(), "radii": radii.tolist()}, allow_nan=False))


if __name__ == "__main__":
    child(*sys.argv[1:])
