"""Offline test coverage for packing certification, lineage and transport recovery."""

import copy
import os
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import analysis, packing, runner, variants
from .runner import read

STARTER = runner.STARTER.read_text()


def layout_fixture():
    centers = [[(i % 6 + 1) / 7, (i // 6 + 1) / 6] for i in range(26)]
    return {"centers": centers, "radii": [0.01] * 26}


class GeometryTests(unittest.TestCase):
    def test_pristine_starter_is_equivalent_but_uncertified(self):
        observed = packing.inspect(STARTER)
        self.assertEqual(observed["status"], "invalid")
        self.assertEqual(observed["layout"]["radii"].count(0), 2)
        self.assertEqual(packing.inspect(variants.modular(STARTER)), observed)
        self.assertEqual(packing.inspect(variants.explicit(STARTER)), observed)
        with TemporaryDirectory() as folder:
            info, available = variants.verified(STARTER, Path(folder), allow_uncertified_seed=True)
            self.assertEqual(set(available), {"original", "modular", "explicit"})
            self.assertTrue(all(row["status"] == "eligible" for row in info.values()))

    def test_invalid_layouts_are_rejected(self):
        self.assertEqual(packing.certify(layout_fixture())["certified_sum"], "0.259999974")
        for kind in ("overlap", "outside", "nonfinite", "zero", "shape", "negative"):
            with self.subTest(kind=kind):
                data = layout_fixture()
                if kind == "overlap":
                    data["centers"][0] = data["centers"][1]
                elif kind == "outside":
                    data["centers"][0][0] = 0
                elif kind == "nonfinite":
                    data["radii"][0] = float("inf")
                elif kind == "zero":
                    data["radii"][0] = 0
                elif kind == "negative":
                    data["radii"][0] = -0.01
                else:
                    data["centers"].pop()
                with self.assertRaises(packing.InvalidPacking):
                    packing.certify(data)

    def test_constructor_timeout_and_secret_free_environment(self):
        bad = "def run_packing():\n    while True: pass\n"
        self.assertEqual(packing.inspect(bad, timeout=.3)["status"], "timeout")
        safe = ("import os\n"
                "assert 'GEMINI_API_KEY' not in os.environ\n"
                "def run_packing():\n"
                f"    return {layout_fixture()['centers']!r}, [0.01]*26, -100\n")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-sentinel"}):
            result = packing.inspect(safe)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["certified_sum"], "0.259999974")

    def test_nonequivalent_variant_falls_back(self):
        original = {"status":"valid", "layout":{"centers":[[.2,.2]],"radii":[.1]}}
        changed = copy.deepcopy(original)
        changed["layout"]["centers"][0][0] = .3
        with TemporaryDirectory() as folder:
            def evaluator(source):
                return original if "lower_clipped_centers" not in source else changed

            record, usable = variants.verified(STARTER, folder, evaluator=evaluator)
            self.assertEqual(record["explicit"]["status"], "verification_failed")
            self.assertNotIn("explicit", usable)
            self.assertIn("original", usable)

    def test_policy_prefers_higher_reward_and_explores_newly_eligible_forms(self):
        history = [{"representation":v,"gain":g,"forced":False}
                   for v,g in (("original",.001),("modular",.1))]
        self.assertEqual(runner.engine.select("adaptive", ["original","modular"],history,2601,3)[0],"modular")
        self.assertEqual(runner.engine.select("adaptive", ["original","modular","explicit"],history,2601,3)[0],"explicit")
        self.assertEqual(runner.engine.select("adaptive", ["original"],history,2601,4)[0],"original")


class IntegrationTests(unittest.TestCase):
    def test_budget_and_frozen_starter(self):
        plan = runner.schedule(False)
        self.assertEqual(len(plan), 180)
        self.assertEqual(len({(s["arm"],s["seed"],s["call"]) for s in plan}), 180)
        self.assertEqual({s["seed"] for s in plan}, {2601,2602,2603})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            runner.prepare(root, False)
            protocol, _, starter = runner.load(root)
            self.assertEqual(starter, STARTER)
            self.assertEqual(protocol["estimated_cutoff_usd"], "2")
            with self.assertRaisesRegex(ValueError, "at most"):
                runner.execute(root, cutoff=Decimal("2.01"))
            with patch.object(runner,"credential",side_effect=AssertionError("Paid transport reached")):
                with self.assertRaisesRegex(runner.engine.Pause, "cutoff"):
                    runner.execute(root, cutoff=Decimal(".001"))
            self.assertFalse(list(root.glob("attempts/*/request.json")))

    def test_real_worker_lineage_and_two_interruption_windows(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            runner.prepare(root, True)
            invoked=[]
            def transport(source, slot):
                position=slot["position"]
                invoked.append(position)
                if position==5:
                    raise KeyboardInterrupt
                return runner.mock_reply(source,slot) | {"raw_response":{"id":f"mock-{position}"}}

            with self.assertRaises(KeyboardInterrupt):
                runner.execute(root, transport=transport)
            self.assertTrue((root/"attempts/0005/request.json").exists())
            self.assertFalse((root/"attempts/0005/response.json").exists())
            native_save=runner.save
            def crash_before_commit(file, obj):
                if file.parts[-2:]==("0006","record.json"):
                    raise KeyboardInterrupt
                native_save(file,obj)
            with patch.object(runner,"save",crash_before_commit):
                with self.assertRaises(KeyboardInterrupt):
                    runner.execute(root, transport=transport)
            saved=(root/"attempts/0006/response.json").read_bytes()
            runner.execute(root, transport=transport)
            self.assertEqual(invoked,list(range(1,13)))
            self.assertEqual((root/"attempts/0006/response.json").read_bytes(),saved)
            self.assertEqual(len(list(root.glob("attempts/*/record.json"))),12)
            record=read(root/"attempts/0005/record.json")
            self.assertEqual(record["provider_error"]["type"],"UnconfirmedRequest")
            rows=[read(p) for p in root.glob("attempts/*/record.json")]
            self.assertTrue(any(r["parent_generation"]>0 and r["population"]["admitted"]
                                and r["child"]["generation"]>=2 for r in rows))
            self.assertTrue(any(r["parent_generation"]>0 and r["slot"]["arm"]=="adaptive"
                                and r["eligibility"]["explicit"]["status"]=="eligible" for r in rows))
            analysis.analyze(root,root/"analysis")
            result=read(root/"analysis/audit.json")
            self.assertEqual(result["provider_ids"],11)
            self.assertEqual(result["certified_winners"],3)
            self.assertTrue((root/"analysis/stage5-certified-layouts.pdf").exists())

    def test_no_feasible_winner_is_reported_without_certifying_seed(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            runner.prepare(root,True)
            def invalid(source, slot):
                return runner.mock_reply(source,slot) | {"text":"invalid reply"}
            runner.execute(root,transport=invalid)
            _,_,runs,layouts,_,report=analysis.audit(root)
            self.assertEqual(report["certified_winners"],0)
            self.assertEqual(layouts,{})
            self.assertTrue(all(r["certified_sum"] is None and r["fixed_budget_score"]==0 for r in runs))


if __name__=="__main__":
    unittest.main()
