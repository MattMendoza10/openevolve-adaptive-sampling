"""Offline regression tests for the Experiment 4 integration."""

from pathlib import Path
import tempfile
import unittest
from decimal import Decimal
from unittest.mock import patch

from . import evolution_variants as variants
from . import run_evolution as runner
from .analyze_evolution import analyze
from .run_pilot import PARENT_FIXTURES, read


class EvolutionTests(unittest.TestCase):
    def test_fixed_budget_and_binding_restrictions(self):
        schedule = runner.schedule(False)
        self.assertEqual(len(schedule), 360)
        self.assertEqual(len({(r["seed"], r["arm"], r["call"]) for r in schedule}), 360)
        ambiguous = """
def solve(objective):
    for x in range(2):
        value = objective(x, 0)
    return (value, 0)
"""
        with self.assertRaisesRegex(ValueError, "read after"):
            variants.modular(ambiguous)
        with self.assertRaisesRegex(ValueError, "control flow"):
            variants.modular(ambiguous.replace("value = objective(x, 0)", "return objective(x, 0)"))
        with self.assertRaisesRegex(ValueError, "Previously modularized"):
            variants.modular(variants.modular((PARENT_FIXTURES / "stock-12.py").read_text()))

    def test_failed_equivalence_excluded_and_cached(self):
        source = (PARENT_FIXTURES / "stock-12.py").read_text()
        changed = source.replace("step = 1.0", "step = 1.7")
        with tempfile.TemporaryDirectory() as output:
            with patch.object(variants, "modular", return_value=changed):
                statuses, available = variants.verified(source, output)
            self.assertEqual(statuses["modular"]["status"], "verification_failed")
            self.assertNotIn("modular", available)
            with patch.object(variants, "evaluate", side_effect=AssertionError("Cache was bypassed")):
                self.assertEqual(variants.verified(source, output), (statuses, available))

    def test_dynamic_eligibility_and_forced_attempts(self):
        forced = [{"gain": 1.0, "forced": True, "representation": "original"}]
        self.assertEqual(runner.select("adaptive", {"original"}, [], 1901, 1)[0], "original")
        self.assertEqual(runner.select("adaptive", {"explicit", "modular"}, [
            {"gain": .3, "forced": False, "representation": "explicit"}
        ], 1901, 2)[0], "modular")
        self.assertEqual(runner.select("adaptive", {"explicit", "original"}, forced + [
            {"gain": .3, "forced": False, "representation": "explicit"}
        ], 1901, 2)[0], "original")

    def test_live_cutoff_and_quota_under_mock_transport(self):
        from .reproduce import MockClient

        async def quota(client, parameters):
            import time

            return {"provider_error": {"status_code": 429, "quota_exhausted": True},
                    "seconds": 0, "finished_at": time.time()}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            runner.prepare(output, False)
            with patch.object(runner, "credential", side_effect=AssertionError("Key request before cutoff")):
                with self.assertRaisesRegex(runner.Pause, "cutoff"):
                    runner.execute(output, None, Decimal("0.001"))
            self.assertFalse(list(output.glob("attempts/*/request.json")))
            with (patch.object(runner, "credential", return_value="offline-stub"),
                  patch.object(runner, "AsyncOpenAI", MockClient),
                  patch.object(runner.shared, "generate_once", side_effect=quota) as transport):
                with self.assertRaisesRegex(runner.Pause, "quota stop"):
                    runner.execute(output, None, Decimal(4))
                self.assertEqual(transport.call_count, 1)
                self.assertEqual(runner.execute(output, None, Decimal(4), stop_after=1), None)
                self.assertEqual(transport.call_count, 1)
            records = list(output.glob("attempts/*/record.json"))
            self.assertEqual(len(records), 1)
            self.assertEqual(read(records[0])["status"], "provider_error")

    def test_mock_lineage_real_evaluator_and_archive_with_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            protocol = runner.prepare(output, True)
            self.assertEqual(protocol["starting_parent"], "fixed-explore-11")
            statuses = read(output / "archived-applicability.json")
            self.assertEqual({name for name, row in statuses.items() if row["modular"]["status"] == "eligible"},
                             {"fixed-explore-11", "fixed-explore-12", "stock-11", "stock-12"})
            self.assertTrue(all(row["explicit"]["status"] == "eligible" for row in statuses.values()))
            original = runner.mock_reply
            def crash_before_response(source, slot):
                if slot["position"] == 5:
                    raise KeyboardInterrupt
                return original(source, slot)
            with patch.object(runner, "mock_reply", crash_before_response):
                with self.assertRaises(KeyboardInterrupt):
                    runner.execute(output, None, Decimal(4))
            def crash_after_response(folder, record):
                if folder.name == "0006":
                    raise KeyboardInterrupt
                real_save(folder / "record.json", record)
            real_save = runner.save
            def intercept(path, value):
                if path.name == "record.json":
                    crash_after_response(path.parent, value)
                else:
                    real_save(path, value)
            with patch.object(runner, "save", intercept):
                with self.assertRaises(KeyboardInterrupt):
                    runner.execute(output, None, Decimal(4))
            stored = {p: p.read_bytes() for p in output.glob("attempts/*/response.json")}
            with patch.object(runner, "mock_reply", wraps=original) as mocked:
                runner.execute(output, None, Decimal(4))
                self.assertEqual(mocked.call_count, 6)
            self.assertTrue(all(path.read_bytes() == data for path, data in stored.items()))
            records = [read(path) for path in sorted(output.glob("attempts/*/record.json"))]
            self.assertEqual(len(records), 12)
            self.assertEqual(records[4]["provider_error"]["type"], "UnconfirmedRequest")
            self.assertTrue(any(r["parent_generation"] > 0 and r["population"]["admitted"]
                                and r["child"]["generation"] >= 2 for r in records))
            self.assertTrue(any(r["parent_generation"] > 0 and r["slot"]["arm"] == "adaptive"
                                and r["eligibility"]["explicit"]["status"] != "eligible" for r in records))
            self.assertTrue(any(r["parent_generation"] > 0 and r["slot"]["arm"] == "adaptive"
                                and r["eligibility"]["modular"]["status"] == "eligible" for r in records))
            analyze(output, output / "analysis")
            audit = read(output / "analysis" / "completion-audit.json")
            self.assertEqual(audit["unconfirmed_reservations"], 1)
            self.assertTrue(audit["winner_lock_preceded_holdout"])
            self.assertEqual(audit["heldout_valid"], 3)
            self.assertTrue((output / "analysis" / "stage4-evolution.pdf").exists())
