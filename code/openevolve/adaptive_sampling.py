"""Opt-in serial experiments for adaptive parent sampling."""

import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Callable, Optional

from openevolve.database import ProgramDatabase

ACTION_NAMES = ("exploit", "default", "explore")
SAMPLING_MIXES = ((0.05, 0.85), (0.20, 0.70), (0.50, 0.40))
DIVERSITY_CELL_SCALE = 20
IMPROVEMENT_THRESHOLD = 1e-4
STATE_SIZE = 5


def search_state(evaluations, budget, stagnation, recent_gains, occupied_cells, best_score):
    """Features shared by simulated and live search."""
    return (
        min(1.0, evaluations / budget),
        min(1.0, stagnation / 20),
        sum(recent_gains) / 10,
        min(1.0, occupied_cells / DIVERSITY_CELL_SCALE),
        min(1.0, max(0.0, best_score)),
    )


@dataclass(frozen=True)
class SamplingStep:
    iteration: int
    state: tuple[float, ...]
    action: Optional[int]
    sampling_ratios: tuple[float, float]
    parent_id: str
    child_id: Optional[str]
    child_score: Optional[float]
    best_score: float
    reward: float
    next_state: tuple[float, ...]
    evaluated: bool
    admitted: bool
    evaluations: int
    generation_requested: bool
    tokens: Optional[int]
    error: Optional[str]
    occupied_cells: int
    code_diversity: float
    controller_seconds: float
    terminal: bool


def valid_score(metrics):
    if metrics.get("error") is not None or metrics.get("timeout"):
        return None
    score = metrics.get("combined_score")
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        return float(score)
    return None


class SamplingExperiment:
    """Collect sequential transitions under a candidate budget and an attempt cap.

    Policy actions index SAMPLING_MIXES. A missing policy uses stock sampling.
    The evaluated seed is the observation at evaluation zero.
    """

    def __init__(
        self, evaluation_budget: int, policy: Optional[Callable[[tuple[float, ...]], int]] = None
    ):
        if evaluation_budget < 1:
            raise ValueError("evaluation_budget must be positive")
        self.evaluation_budget = evaluation_budget
        self.policy = policy
        self.steps: list[SamplingStep] = []
        self.evaluations = 0
        self.stagnation = 0
        self.recent_gains: deque[bool] = deque(maxlen=10)
        self.initial_score: Optional[float] = None

    def start(self, database: ProgramDatabase) -> None:
        if self.initial_score is not None:
            raise ValueError("Create a fresh SamplingExperiment for each run")
        best = database.get_best_program()
        score = valid_score(best.metrics) if best is not None else None
        if score is None:
            raise ValueError("Sampling experiments require a valid combined_score for the seed")
        self.initial_score = self.best_score = score

    def _state(self, database: ProgramDatabase) -> tuple[float, ...]:
        return search_state(
            self.evaluations,
            self.evaluation_budget,
            self.stagnation,
            self.recent_gains,
            len(database.island_feature_maps[0]),
            self.best_score,
        )

    def choose(self, database: ProgramDatabase):
        state = self._state(database)
        action = self.policy(state) if self.policy is not None else None
        if self.policy is not None and (
            type(action) is not int or not 0 <= action < len(SAMPLING_MIXES)
        ):
            raise ValueError("A sampling policy must return an integer action in [0, 2]")
        return state, action

    def observe(
        self,
        database: ProgramDatabase,
        *,
        iteration,
        state,
        action,
        parent_id,
        result,
        admitted,
        error,
        controller_seconds,
        last_attempt,
    ) -> None:
        child = result.child_program_dict if result else None
        score = valid_score(child["metrics"]) if child else None
        evaluated = bool(result and result.evaluation_started)
        if evaluated:
            self.evaluations += 1

        previous_best = self.best_score
        if admitted and score is not None:
            self.best_score = max(previous_best, score)
        reward = self.best_score - previous_best
        improved = reward > IMPROVEMENT_THRESHOLD
        self.stagnation = 0 if improved else self.stagnation + int(evaluated)
        if evaluated:
            self.recent_gains.append(improved)
        if evaluated and score is None and error is None:
            detail = child["metrics"].get("error") if child else None
            error = detail if isinstance(detail, str) else "Candidate has no valid combined_score"

        ratios = (
            (database.config.exploration_ratio, database.config.exploitation_ratio)
            if action is None
            else SAMPLING_MIXES[action]
        )
        usage = result.token_usage if result else None
        programs = [
            database.programs[pid] for pid in database.islands[0] if pid in database.programs
        ]
        self.steps.append(
            SamplingStep(
                iteration=iteration,
                state=state,
                action=action,
                sampling_ratios=ratios,
                parent_id=parent_id,
                child_id=child["id"] if child else None,
                child_score=score,
                best_score=self.best_score,
                reward=reward,
                next_state=self._state(database),
                evaluated=evaluated,
                admitted=admitted,
                evaluations=self.evaluations,
                generation_requested=bool(result and result.generation_requested),
                tokens=usage.get("total_tokens") if usage else None,
                error=error,
                occupied_cells=len(database.island_feature_maps[0]),
                code_diversity=database._calculate_island_diversity(programs),
                controller_seconds=controller_seconds,
                terminal=last_attempt or self.evaluations >= self.evaluation_budget,
            )
        )

    def records(self):
        return [asdict(step) for step in self.steps]
