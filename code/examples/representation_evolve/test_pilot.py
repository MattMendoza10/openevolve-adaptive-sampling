"""Offline regression checks for the representation pilot."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .run_pilot import PARENT_FIXTURES, equivalence, evaluate, grade, read, request, scheduled
from .variants import GRID_BINDINGS, VARIANTS, representations


class PilotTests(unittest.TestCase):
    def test_saved_parents_and_equivalent_variants(self):
        for parent in GRID_BINDINGS:
            with self.subTest(parent=parent):
                source = PARENT_FIXTURES / f"{parent}.py"
                versions = representations(source.read_text(), parent)
                self.assertEqual(len(set(versions.values())), len(VARIANTS))
                original = evaluate(versions["original"], "equivalence")
                self.assertTrue(original["valid"], original["error"])
                for name, version in versions.items():
                    self.assertEqual(equivalence(original, evaluate(version, "equivalence")), {
                        "passed": True, "cases": 36, "mismatches": [],
                    }, name)

    def test_parent_fitness_matches_verified_smoke_baseline(self):
        fixtures = read(PARENT_FIXTURES / "manifest.json")
        for parent in GRID_BINDINGS:
            with self.subTest(parent=parent):
                source = (PARENT_FIXTURES / f"{parent}.py").read_text()
                result = evaluate(source, "search")
                self.assertTrue(result["valid"], result["error"])
                self.assertAlmostEqual(result["fitness"], fixtures[parent]["search_fitness"], places=12)

    def test_same_final_point_does_not_hide_different_query_order(self):
        original = "def solve(objective):\n    objective(1, 1)\n    objective(0, 0)\n    return 0, 0\n"
        variant = "def solve(objective):\n    objective(0, 0)\n    objective(1, 1)\n    return 0, 0\n"
        observed = equivalence(evaluate(original, "equivalence"), evaluate(variant, "equivalence"))
        self.assertFalse(observed["passed"])
        self.assertIn("queries", observed["mismatches"][0]["fields"])

    def test_caught_budget_violation_still_invalidates_solver(self):
        source = """def solve(objective):
    try:
        for _ in range(65):
            objective(0, 0)
    except ValueError:
        pass
    return 0, 0
"""
        result = evaluate(source, "search")
        self.assertFalse(result["valid"])
        self.assertEqual(result["error"]["message"], "Objective budget exceeded")

    def test_gain_and_provider_error_distinguished(self):
        with tempfile.TemporaryDirectory() as directory:
            trial = Path(directory)
            source = "def solve(objective):\n    return 0, 0\n"
            with patch("examples.representation_evolve.run_pilot.evaluate",
                       return_value={"valid": True, "fitness": 0.75}):
                improved = grade(trial, 0.5, source, {"text": source})
            self.assertEqual(improved["positive_gain"], 0.25)
            self.assertTrue(improved["improved"])
            self.assertEqual(grade(trial, 0.5, source, {"text": ""})["positive_gain"], 0)
            failed = grade(trial, 0.5, source, {"provider_error": {"status_code": 503}})
            self.assertIsNone(failed["positive_gain"])
            self.assertEqual(failed["status"], "provider_error")

    def test_schedule_and_prompt_controls(self):
        trials = list(scheduled(GRID_BINDINGS, 10))
        self.assertEqual(len(set(trials)), 180)
        self.assertEqual(trials, list(scheduled(GRID_BINDINGS, 10)))
        for index in range(0, len(trials), 18):
            self.assertEqual(len({trial[:2] for trial in trials[index:index + 18]}), 18)
        self.assertEqual(request("aaa")[0], request("bbb")[0])
        self.assertEqual(request("aaa")[1]["content"].replace("aaa", "bbb"), request("bbb")[1]["content"])


if __name__ == "__main__":
    unittest.main()
