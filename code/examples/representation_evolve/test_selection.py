"""Offline checks for the Stage 2 policy and the live runner's journal."""

import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import AsyncMock, patch

from .analyze_selection import paired
from .run_pilot import read, save
from .run_selection import (
    ARMS, CALLS, GRID_BINDINGS, PLANNED, PROBES, VARIANTS, block_id, build_schedule, execute, freeze,
    estimated_attempt_cost, holdout, lock_and_evaluate, quota_exhausted, retry_after, run_slot,
    select_representation, validate_state, winner,
)

STAGE1 = Path("results/representation-evolve/stage1-pilot")
SOURCE = "def solve(objective):\n    objective(0, 0)\n    return (0, 0)\n"


class ProtocolTests(unittest.TestCase):
    def test_balance_fresh_schedule_and_ties(self):
        slots, orders = build_schedule()
        self.assertEqual((slots, orders), build_schedule())
        self.assertEqual(len(slots), PLANNED)
        self.assertEqual([slot["position"] for slot in slots], list(range(1, 2161)))
        grouped = defaultdict(list)
        for slot in slots:
            grouped[slot["block"]].append(slot)
        self.assertEqual(len(grouped), 72)
        for block, group in grouped.items():
            self.assertEqual([r["call"] for r in group], list(range(1, 31)))
            arm = group[0]["arm"]
            if arm == "ers":
                self.assertEqual(Counter(r["planned_representation"] for r in group[:9]),
                                 Counter(dict.fromkeys(VARIANTS, 3)))
                self.assertEqual([r["planned_representation"] for r in group[9:]], [None] * 21)
                self.assertEqual(set(orders[block]), set(VARIANTS))
            elif arm.endswith("-only"):
                self.assertEqual({r["planned_representation"] for r in group}, {arm.removesuffix("-only")})
            else:
                self.assertTrue({r["planned_representation"] for r in group} <= set(VARIANTS))
        for start in range(0, len(slots), 72):
            self.assertEqual(len({r["block"] for r in slots[start:start + 72]}), 72)

    def test_selection_uses_three_attempt_denominator_and_tie_order(self):
        probe = [
            {"representation": variant, "positive_gain": gain}
            for variant, values in {
                "original": [0, 0, .30], "modular": [.15, .10, .05], "explicit": [0, None, 0],
            }.items()
            for gain in values
        ]
        tied = [{"representation": r["representation"], "positive_gain": 0} for r in probe]
        self.assertEqual(select_representation(tied, ["explicit", "modular", "original"])[0], "explicit")
        choice, means = select_representation(probe, list(VARIANTS))
        self.assertIn(choice, ("original", "modular"))
        self.assertAlmostEqual(means["original"], .1)
        self.assertEqual(means["explicit"], 0)
        with self.assertRaises(ValueError):
            select_representation(probe[:-1], list(VARIANTS))

    def test_search_winner_keeps_probes_and_earliest_tie(self):
        first = {"status": "valid", "offspring_fitness": .7, "phase": "probe"}
        tied = {"status": "valid", "offspring_fitness": .7, "phase": "followup"}
        self.assertIs(winner([{"status": "invalid"}, first, tied]), first)
        self.assertIsNone(winner([{"status": "provider_error"}]))

    def test_lock_precedes_holdout_and_resume_reuses_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            candidate = path / "attempts/0001/offspring.py"
            candidate.parent.mkdir(parents=True)
            candidate.write_text(SOURCE)
            r = {"status": "valid", "offspring_fitness": .6, "phase": "probe",
                 "representation": "modular", "call": 1, "position": 1}
            def score(source):
                locked = read(path / "locked-winners.json")["winners"]
                self.assertEqual(locked["example"]["call"], 1)
                self.assertEqual(source, SOURCE)
                return {"valid": True, "fitness": .5, "batches": []}
            with patch("examples.representation_evolve.run_selection.holdout", side_effect=score) as grade:
                lock_and_evaluate(path, {"example": [r]})
                lock_and_evaluate(path, {"example": [r]})
                grade.assert_called_once()
                candidate.write_text(SOURCE + "# changed")
                with self.assertRaises(ValueError):
                    lock_and_evaluate(path, {"example": [r]})

    def test_real_offline_holdout_scoring_and_budget(self):
        result = holdout(SOURCE)
        self.assertTrue(result["valid"])
        cases = [case for batch in result["batches"] for case in batch["cases"]]
        self.assertEqual(len(cases), 16)
        self.assertTrue(all(case["query_count"] == 1 for case in cases))
        self.assertAlmostEqual(result["fitness"], 1 / (1 + sum(c["objective_value"] for c in cases) / 64))
        invalid = holdout("def solve(objective):\n    return (6, 0)\n")
        self.assertFalse(invalid["valid"])
        self.assertEqual(invalid["fitness"], 0)

    def test_archived_provenance_and_source_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            freeze(path, STAGE1)
            protocol, sources = validate_state(path)
            self.assertEqual(len(sources), 18)
            self.assertEqual(protocol["provenance"]["stage1_records_checked"], 180)
            self.assertEqual(protocol["provider_policy"]["automatic_retries"], 0)
            self.assertEqual(protocol["provenance"]["reserved_seeds"], [1241, 1242])
            fixture = path / "parents/fixed-exploit-11/original.py"
            fixture.write_text(SOURCE)
            with self.assertRaisesRegex(ValueError, "Prepared source changed"):
                validate_state(path)

    def test_paired_statistics_average_repetitions_before_resampling(self):
        rows = []
        fields = ("heldout_fitness", "best_search_fitness", "mean_positive_gain_per_attempt",
                  "best_at_9", "increment_after_9")
        for parent in GRID_BINDINGS:
            for rep in range(1, 4):
                for arm in ARMS:
                    level = .5 + rep * .01 + (.02 if arm == "ers" else 0)
                    rows.append({"block": block_id(parent, rep, arm), "parent": parent,
                                 "repetition": rep, "arm": arm, **dict.fromkeys(fields, level)})
        by_parent, contrasts = paired(rows)
        primary = next(r for r in contrasts if r["primary"])
        self.assertAlmostEqual(primary["mean_ers_minus_reference"], .02)
        self.assertAlmostEqual(primary["parent_bootstrap_p025"], .02)
        self.assertAlmostEqual(primary["leave_one_parent_out_max"], .02)
        self.assertEqual(len(by_parent), 90)

    def test_provider_retry_after(self):
        self.assertEqual(retry_after({"retry-after": "135"}), 135)
        self.assertEqual(retry_after({"retry-after": "NaN"}), 0)
        self.assertEqual(retry_after({"retry-after": "unknown"}), 0)


class JournalTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_resumption_and_failed_attempts_are_never_replaced(self):
        slot = build_schedule()[0][0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            provider = {"status_code": 429, "retry_after_seconds": 90}
            with patch("examples.representation_evolve.run_selection.generate_once", new_callable=AsyncMock) as generate:
                generate.return_value = {"provider_error": provider, "seconds": 0, "finished_at": 10}
                first = await run_slot(path, slot, "original", SOURCE, .5, object())
                resumed = await run_slot(path, slot, "original", SOURCE, .5, object())
                self.assertEqual(first, resumed)
                self.assertEqual(first["status"], "provider_error")
                self.assertEqual(first["positive_gain"], 0)
                self.assertEqual(read(path / "response.json")["provider_error"], provider)
                generate.assert_awaited_once()
                (path / "record.json").unlink()
                (path / "response.json").unlink()
                uncertain = await run_slot(path, slot, "original", SOURCE, .5, object())
                self.assertEqual(uncertain["provider_error"]["type"], "UnconfirmedRequest")
                generate.assert_awaited_once()
                with self.assertRaisesRegex(ValueError, "Request journal changed"):
                    await run_slot(path, slot, "original", SOURCE + "# edited", .5, object())

    def setup_mock_schedule(self, path):
        schedule = build_schedule()[0][:2]
        sources = {(s["parent"], s["planned_representation"]): SOURCE for s in schedule}
        parents = {s["parent"]: {"search_fitness": .5} for s in schedule}
        save(path / "schedule.json", schedule)
        save(path / "parents.json", parents)
        return schedule, sources

    async def test_cutoff_carries_over_on_resume_and_sdk_retries_are_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            _, sources = self.setup_mock_schedule(path)
            with (
                patch("examples.representation_evolve.run_selection.validate_state", return_value=({}, sources)),
                patch("examples.representation_evolve.run_selection.AsyncOpenAI") as client,
                patch("examples.representation_evolve.run_selection.generate_once", new_callable=AsyncMock) as generate,
            ):
                # No reported usage, so the reserve persists even after restarting.
                generate.return_value = {"text": SOURCE, "seconds": 0, "finished_at": 10}
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "Estimated spending cutoff"):
                        await execute(path, "mock", Decimal("0.02"))
                self.assertEqual(client.call_args.kwargs["max_retries"], 0)
                generate.assert_awaited_once()
                self.assertEqual(len(list((path / "attempts").glob("*/request.json"))), 1)
                with self.assertRaisesRegex(ValueError, "did not complete"):
                    await execute(path, "mock", Decimal("0.03"))
                self.assertEqual(generate.await_count, 2)

    async def test_provider_quota_exhaustion_stops_after_journaled_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            _, sources = self.setup_mock_schedule(path)
            with (
                patch("examples.representation_evolve.run_selection.validate_state", return_value=({}, sources)),
                patch("examples.representation_evolve.run_selection.AsyncOpenAI"),
                patch("examples.representation_evolve.run_selection.generate_once", new_callable=AsyncMock) as generate,
            ):
                generate.return_value = {
                    "provider_error": {"status_code": 429, "quota_exhausted": True},
                    "seconds": 0, "finished_at": 10,
                }
                with self.assertRaisesRegex(ValueError, "quota exhausted"):
                    await execute(path, "mock")
                generate.assert_awaited_once()
                self.assertEqual(read(path / "attempts/0001/record.json")["status"], "provider_error")
                self.assertFalse((path / "attempts/0002/request.json").exists())

    async def test_resume_crosses_midnight_pacific_without_repeating_calls(self):
        before = datetime(2026, 11, 29, 7, 59, 59, tzinfo=timezone.utc).timestamp()
        after = before + 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            schedule, sources = self.setup_mock_schedule(path)
            first = schedule[0]
            with (
                patch("examples.representation_evolve.run_selection.validate_state", return_value=({}, sources)),
                patch("examples.representation_evolve.run_selection.AsyncOpenAI"),
                patch("examples.representation_evolve.run_selection.generate_once", new_callable=AsyncMock) as generate,
            ):
                generate.return_value = {"text": SOURCE, "seconds": 0, "finished_at": before}
                with patch("examples.representation_evolve.run_selection.time.time", return_value=before):
                    await run_slot(path / "attempts/0001", first, first["planned_representation"], SOURCE, .5, object())
                generate.return_value["finished_at"] = after
                with patch("examples.representation_evolve.run_selection.time.time", return_value=after):
                    with self.assertRaisesRegex(ValueError, "did not complete"):
                        await execute(path, "mock")
                self.assertEqual(generate.await_count, 2)
                self.assertEqual(read(path / "attempts/0001/request.json")["started_at"], before)
                self.assertEqual(read(path / "attempts/0002/request.json")["started_at"], after)

    def test_usage_accounting_and_quota_classification(self):
        cost = estimated_attempt_cost({"usage": {
            "prompt_tokens": 800, "completion_tokens": 1000, "total_tokens": 1900,
        }})
        self.assertEqual(cost, Decimal("0.00299"))
        self.assertTrue(quota_exhausted(429, "GenerateRequestsPerDayPerProjectPerModel"))
        self.assertTrue(quota_exhausted(429, "Quota exhausted for your project"))
        self.assertFalse(quota_exhausted(429, "Quota exhausted for requests per minute"))
        self.assertFalse(quota_exhausted(503, "service unavailable"))


if __name__ == "__main__":
    unittest.main()
