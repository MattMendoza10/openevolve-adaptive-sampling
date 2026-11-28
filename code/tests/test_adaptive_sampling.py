"""Regression tests for serial feedback and scoped sampling overrides."""

import asyncio
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from openevolve.adaptive_sampling import SAMPLING_MIXES, SamplingExperiment
from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.process_parallel import ProcessParallelController, SerializableResult


class TestAdaptiveSampling(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.config.database.num_islands = 1
        self.database = ProgramDatabase(self.config.database)
        self.seed = Program(id="seed", code="pass", metrics={"combined_score": 0.25})
        self.database.add(self.seed)

    def test_override_uses_exploration_branch_without_mutating_config(self):
        with patch("openevolve.database.random.random", return_value=0.4):
            with patch.object(
                self.database, "_sample_from_island_random", return_value=self.seed
            ) as explore:
                with patch.object(
                    self.database, "_sample_from_archive_for_island", return_value=self.seed
                ) as exploit:
                    self.database.sample_from_island(0, sampling_ratios=SAMPLING_MIXES[2])
                    explore.assert_called_once_with(0)
                    self.database.sample_from_island(0)
                    exploit.assert_called_once_with(0)
        self.assertEqual(self.config.database.exploration_ratio, 0.2)

    def test_policy_observes_previous_result_before_next_submission(self):
        states = []

        def policy(state):
            states.append(state)
            return 2 if state[-1] < 0.5 else 0

        experiment = SamplingExperiment(2, policy)
        controller = ProcessParallelController(
            self.config, "unused.py", self.database, sampling_experiment=experiment
        )
        controller.executor = Mock()

        def submit(worker, iteration, snapshot, parent_id, inspirations):
            future = Future()
            if iteration == 1:
                result = SerializableResult(error="invalid generation", generation_requested=True)
            else:
                child = Program(
                    id=f"child-{iteration}",
                    code=f"n = {iteration}",
                    parent_id=parent_id,
                    metrics={"combined_score": iteration * 0.25},
                )
                result = SerializableResult(
                    child_program_dict=child.to_dict(),
                    target_island=0,
                    evaluation_started=True,
                    generation_requested=True,
                )
            future.set_result(result)
            return future

        controller.executor.submit.side_effect = submit
        asyncio.run(controller.run_evolution(start_iteration=1, max_iterations=8))
        self.assertEqual(controller.executor.submit.call_count, 3)
        self.assertEqual([state[0] for state in states], [0, 0, 0.5])
        self.assertEqual([step.action for step in experiment.steps], [2, 2, 0])
        self.assertEqual([step.reward for step in experiment.steps], [0, 0.25, 0.25])
        self.assertEqual([step.terminal for step in experiment.steps], [False, False, True])
        self.assertEqual(experiment.evaluations, 2)

    def test_generation_failure_reaches_attempt_cap_without_spending_evaluations(self):
        experiment = SamplingExperiment(2)
        controller = ProcessParallelController(
            self.config, "unused.py", self.database, sampling_experiment=experiment
        )
        controller.executor = Mock()
        future = Future()
        future.set_result(SerializableResult(error="invalid generation", generation_requested=True))
        controller.executor.submit.return_value = future
        asyncio.run(controller.run_evolution(start_iteration=1, max_iterations=3))
        self.assertEqual(controller.executor.submit.call_count, 3)
        self.assertEqual(experiment.evaluations, 0)
        self.assertTrue(experiment.steps[-1].terminal)
