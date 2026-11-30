"""Offline checks for Stage 2 supervision without a live API."""

import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from .overnight_selection import progress, run_child, supervise
from .run_pilot import read, save


class OvernightTests(unittest.TestCase):
    def test_progress_estimates_uses_only_newly_saved_attempts(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            for position in (1, 2, 3):
                save(output / f"attempts/{position}/record.json", {})
            save(output / "attempts/4/request.json", {})
            with patch("examples.representation_evolve.overnight_selection.time.monotonic", return_value=40):
                state = progress(output, 10, "running", started=20, initial_count=1)
            self.assertEqual(state["completed_attempts"], 3)
            self.assertEqual(state["elapsed_seconds"], 20)
            self.assertEqual(state["eta_seconds"], 70)

    def test_failed_run_preserves_journal_and_skips_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            save(output / "attempts/0001/record.json", {"status": "valid"})
            with (
                patch("examples.representation_evolve.overnight_selection.validate_state",
                      return_value=({"total_attempts": 2160}, {})),
                patch("examples.representation_evolve.overnight_selection.run_child", return_value=1) as child,
            ):
                self.assertEqual(supervise(output, Path("key"), Decimal("10")), 1)
            child.assert_called_once()
            self.assertEqual(read(output / "attempts/0001/record.json"), {"status": "valid"})
            self.assertEqual(read(output / "overnight-status.json")["stage"], "stopped: runner exit")

    def test_finished_run_analyzes_without_credentials_or_quota(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            save(output / "completed.json", {})
            with (
                patch("examples.representation_evolve.overnight_selection.validate_state",
                      return_value=({"total_attempts": 2160}, {})),
                patch("examples.representation_evolve.overnight_selection.run_child", return_value=0) as child,
            ):
                self.assertEqual(supervise(output, None), 0)
            command = child.call_args.args[0]
            self.assertIn("examples.representation_evolve.analyze_selection", command)
            self.assertNotIn("--api-key-file", command)
            self.assertEqual(read(output / "overnight-status.json")["stage"], "complete")

    def test_generation_success_launches_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            with (
                patch("examples.representation_evolve.overnight_selection.validate_state",
                      return_value=({"total_attempts": 2160}, {})),
                patch("examples.representation_evolve.overnight_selection.run_child", return_value=0) as child,
            ):
                self.assertEqual(supervise(output, Path("key"), Decimal("10")), 0)
            launch = child.call_args_list[0].args[0]
        self.assertIn("examples.representation_evolve.run_selection", launch)
        self.assertIn("--spend-cutoff-usd", launch)
        self.assertNotIn("--quota-check", launch)
        self.assertIn("examples.representation_evolve.analyze_selection", child.call_args_list[1].args[0])

    def test_child_status_from_real_local_process(self):
        self.assertEqual(run_child([sys.executable, "-c", "raise SystemExit(7)"], lambda: None), 7)


if __name__ == "__main__":
    unittest.main()
