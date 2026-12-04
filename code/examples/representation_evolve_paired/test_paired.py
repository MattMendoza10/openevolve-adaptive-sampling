"""Offline protocol and restart checks for Experiment 6."""

import asyncio
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.representation_evolve import run_pilot
from . import analysis, runner as run


class ProtocolTests(unittest.TestCase):
    def test_full_schedule(self):
        slots, ties = run.schedule()
        self.assertEqual(len(slots), 918)
        self.assertEqual(Counter(s["arm"] for s in slots), {"shared":162, "ers":378, "aers":378})
        by_pair = defaultdict(list)
        for s in slots:
            by_pair[s["block"]].append(s)
        self.assertEqual(len(by_pair), 18)
        for block, records in by_pair.items():
            self.assertEqual(Counter(s["planned_representation"] for s in records[:9]),
                             dict.fromkeys(run.shared.VARIANTS, 3))
            self.assertEqual(set(ties[block]), set(run.shared.VARIANTS))
            for arm in run.ARMS:
                self.assertEqual([s["call"] for s in records if s["arm"]==arm], list(range(10,31)))
            for a, b in zip(records[9::2], records[10::2]):
                self.assertEqual(a["call"], b["call"])
                self.assertEqual(abs(a["position"]-b["position"]), 1)

    def test_historical_availability_and_sources(self):
        audit = run.historical_probe_audit(run.HISTORICAL)
        self.assertEqual(audit["requests"], 162)
        self.assertEqual(audit["unique_response_ids"], 162)
        _, _, sources = run.historical_sources(run.HISTORICAL)
        for parent in run.shared.GRID_BINDINGS:
            original = run_pilot.evaluate(sources[parent, "original"], "equivalence")
            for form in run.shared.VARIANTS:
                observed = run_pilot.evaluate(sources[parent, form], "equivalence")
                checks = run_pilot.equivalence(original, observed)
                self.assertEqual(checks["cases"], 36)
                self.assertTrue(checks["passed"])

    def test_refuse_gap_in_request_journal(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "attempts/0002").mkdir(parents=True)
            (dest / "attempts/0002/request.json").touch()
            with self.assertRaises(ValueError):
                run.check_journal(dest, run.schedule()[0])

    def test_matched_tie(self):
        rows = [dict(representation=v, positive_gain=0, status="invalid", position=i)
                for i,v in enumerate(list(run.shared.VARIANTS)*3,1)]
        order = ["explicit", "modular", "original"]
        snapshot = run.initial_state(rows, order)
        self.assertEqual(snapshot["first_followup"], "explicit")
        self.assertIsNone(snapshot["best"])

    def test_restart_and_shared_probe_evaluation_once(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            run.prepare(dest, run.HISTORICAL, smoke=True)
            grade = run.shared.grade
            with patch.object(run.shared, "grade", wraps=grade) as scoring:
                asyncio.run(run.execute(dest, stop_after=10))
                first = (dest/"attempts/0001/request.json").read_bytes()
                asyncio.run(run.execute(dest))
                asyncio.run(run.execute(dest))
            self.assertEqual(scoring.call_count, 15)
            self.assertEqual(first, (dest/"attempts/0001/request.json").read_bytes())
            pair = next((dest/"initial-states").glob("*.json"))
            saved = run.read(pair)
            self.assertEqual(saved["ers"],saved["aers"])
            _, runs, _, _, _ = analysis.audit(dest)
            self.assertEqual(runs[0]["call9"],runs[1]["call9"])
            self.assertEqual(runs[0]["call10"],runs[1]["call10"])
            self.assertEqual(runs[1]["switches"],0)
            self.assertGreater(runs[0]["switches"],0)
            analysis.analyze(dest)
            self.assertEqual(len(list((dest/"analysis").glob("exp6-*.pdf"))),4)
            self.assertEqual(len(list((dest/"analysis").glob("exp6-*.png"))),4)

    def test_unconfirmed_request_is_consumed(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            run.prepare(dest,run.HISTORICAL,smoke=True)
            with patch.object(run,"mock_reply",side_effect=RuntimeError("mock interruption")):
                with self.assertRaises(RuntimeError):
                    asyncio.run(run.execute(dest,stop_after=1))
            self.assertTrue((dest/"attempts/0001/request.json").is_file())
            asyncio.run(run.execute(dest))
            failed = run.read(dest/"attempts/0001/record.json")
            self.assertEqual(failed["provider_error"]["type"],"UnconfirmedRequest")
            self.assertEqual(failed["positive_gain"],0)
            self.assertEqual(analysis.audit(dest)[-1]["status"]["provider_error"],1)


if __name__ == "__main__":
    unittest.main()
