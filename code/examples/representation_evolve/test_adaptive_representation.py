"""Offline checks for the A-ERS policy, frozen schedule, and historical comparisons."""

from collections import Counter
import csv
import math
from pathlib import Path
import tempfile
import unittest

from . import run_adaptive as adaptive
from .analyze_adaptive import FIELDS, compare, load
from .run_selection import CALLS, PROBES
from .variants import GRID_BINDINGS, VARIANTS


class AdaptiveRepresentationTests(unittest.TestCase):
    def test_ucb_ties_switching_and_running_updates(self):
        rows = [{"representation": v, "positive_gain": .025} for v in VARIANTS for _ in range(3)]
        order = ["explicit", "original", "modular"]
        first = adaptive.allocate(rows, order)
        self.assertEqual(first["representation"], "explicit")
        self.assertAlmostEqual(first["ucb"]["explicit"], .025+.02*math.sqrt(math.log(9)/3))
        rows.append({"representation": "explicit", "positive_gain": 0, "status": "provider_error"})
        second = adaptive.allocate(rows, order)
        self.assertEqual(second["representation"], "original")
        self.assertEqual(second["counts"]["explicit"], 4)
        self.assertAlmostEqual(second["mean_positive_gain"]["explicit"], .01875)
        for row in rows:
            row["heldout_fitness"] = 99 if row["representation"] == "explicit" else 0
        self.assertEqual(adaptive.allocate(rows, order), second)

    def test_fresh_balanced_schedule_and_historical_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            adaptive.prepare(out, adaptive.BASELINE)
            protocol,sources,schedule = adaptive.state(out,historical=True)
            self.assertEqual(len(sources),18)
            self.assertEqual(len(schedule),540)
            self.assertEqual(protocol["ucb_coefficient"],.02)
            self.assertEqual(protocol["provider_policy"]["automatic_retries"],0)
            groups = Counter((s["parent"],s["repetition"]) for s in schedule)
            self.assertEqual(len(groups),18)
            self.assertEqual(set(groups.values()),{CALLS})
            for key in groups:
                rows = [r for r in schedule if (r["parent"],r["repetition"])==key]
                self.assertEqual([r["call"] for r in rows],list(range(1,31)))
                self.assertEqual(Counter(r["planned_representation"] for r in rows[:PROBES]),
                                 Counter(dict.fromkeys(VARIANTS,3)))
                self.assertTrue(all(r["planned_representation"] is None for r in rows[PROBES:]))
            self.assertEqual(len(list((out/"attempts").glob("*"))),0)

    def test_historical_matching_and_primary_bootstrap(self):
        baseline = load(adaptive.BASELINE/"analysis/runs.csv")
        historical = []
        for row in baseline:
            normalized = {**row,"repetition":int(row["repetition"])}
            normalized.update({f:float(row[f]) for f in FIELDS})
            historical.append(normalized)
        fresh = [{**r,"arm":"aers","heldout_fitness":r["heldout_fitness"]+.02}
                 for r in historical if r["arm"]=="ers"]
        stats,_,contrasts,_ = compare(historical+fresh)
        self.assertEqual(len(stats),5*len(FIELDS))
        primary = next(r for r in contrasts if r["primary"])
        self.assertEqual(primary["reference"], "ers")
        for key in ("difference","ci_low","ci_high","loo_low","loo_high"):
            self.assertAlmostEqual(primary[key], .02)
        self.assertEqual(primary["parents_with_positive"],len(GRID_BINDINGS))


if __name__=="__main__":
    unittest.main()
