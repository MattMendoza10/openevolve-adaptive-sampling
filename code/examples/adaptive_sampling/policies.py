"""Fixed, rule-based, tabular, and neural parent-sampling policies."""

import json
from collections import deque
from pathlib import Path
from statistics import mean

import numpy as np

from openevolve.adaptive_sampling import (
    IMPROVEMENT_THRESHOLD,
    SAMPLING_MIXES,
    STATE_SIZE,
    search_state,
)

N_ACTIONS = len(SAMPLING_MIXES)
HIDDEN_SIZE = 24


def stagnation_policy(state):
    """Explore after eight evaluated candidates without a new best."""
    return 2 if state[1] >= 8 / 20 else 1


def tabular_key(state):
    return tuple(min(3, int(value * 4)) for value in state)


class TabularQ:
    def __init__(self):
        self.values = {}

    def __call__(self, state):
        values = self.values.get(tabular_key(state))
        return 1 if values is None or np.all(values == values[0]) else int(np.argmax(values))

    def update(self, state, action, reward, next_state, terminal, gamma):
        values = self.values.setdefault(tabular_key(state), np.zeros(N_ACTIONS))
        future = self.values.get(tabular_key(next_state), np.zeros(N_ACTIONS)).max()
        target = reward + (0 if terminal else gamma * future)
        values[action] += 0.1 * (target - values[action])


class DQN:
    """One hidden layer, replay, and a periodically copied target network."""

    def __init__(self, rng):
        self.weights = [
            rng.normal(0, 0.25, (STATE_SIZE, HIDDEN_SIZE)),
            np.zeros(HIDDEN_SIZE),
            rng.normal(0, 0.1, (HIDDEN_SIZE, N_ACTIONS)),
            np.zeros(N_ACTIONS),
        ]

    @staticmethod
    def _forward(states, weights):
        w1, b1, w2, b2 = weights
        hidden = np.maximum(states @ w1 + b1, 0)
        return hidden, hidden @ w2 + b2

    def __call__(self, state):
        _, values = self._forward(np.asarray(state), self.weights)
        return int(np.argmax(values))

    def update(self, batch, target_weights, gamma):
        states, actions, rewards, next_states, terminals = map(np.asarray, zip(*batch))
        hidden, values = self._forward(states, self.weights)
        _, next_values = self._forward(next_states, target_weights)
        targets = rewards + gamma * (~terminals) * next_values.max(axis=1)

        rows = np.arange(len(actions))
        output_gradient = np.zeros_like(values)
        output_gradient[rows, actions] = np.clip(values[rows, actions] - targets, -1, 1)
        output_gradient /= len(batch)
        hidden_gradient = (output_gradient @ self.weights[2].T) * (hidden > 0)
        gradients = (
            states.T @ hidden_gradient,
            hidden_gradient.sum(axis=0),
            hidden.T @ output_gradient,
            output_gradient.sum(axis=0),
        )
        for weights, gradient in zip(self.weights, gradients):
            weights -= 0.02 * gradient


class SearchSimulator:
    """Proxy search with latent basins, diminishing returns, and archive growth."""

    def __init__(self, rng, budget):
        self.rng = rng
        self.budget = budget
        self.evaluations = self.stagnation = 0
        self.recent = deque(maxlen=10)
        self.cells = 1
        self.best = rng.uniform(0.1, 0.65)
        self.ceiling = min(0.98, self.best + rng.uniform(0.03, 0.3))
        self.pending_ceiling = self.ceiling
        self.discovery_rate = rng.uniform(0.03, 0.40)
        self.improvement_rate = rng.uniform(0.12, 0.65)
        self.failure_rate = rng.uniform(0.0, 0.12)

    def state(self):
        return search_state(
            self.evaluations, self.budget, self.stagnation, self.recent, self.cells, self.best
        )

    def step(self, action):
        explore, exploit = SAMPLING_MIXES[action]
        draw = self.rng.random()
        previous = self.best
        if self.rng.random() >= self.failure_rate:
            if draw < explore:
                if self.rng.random() < self.discovery_rate:
                    self.pending_ceiling = min(0.995, self.pending_ceiling + self.rng.uniform(0.01, 0.18))
                    self.cells += 1
                elif self.rng.random() < 0.2:
                    self.cells += 1
            else:
                # Weighted sampling occasionally exploits an exploratory discovery too.
                if self.rng.random() < (0.4 if draw < explore + exploit else 0.15):
                    self.ceiling = self.pending_ceiling
                if self.rng.random() < self.improvement_rate:
                    self.best += (self.ceiling - self.best) * self.rng.uniform(0.05, 0.45)
                    if self.rng.random() < 0.2:
                        self.cells += 1

        self.evaluations += 1
        gain = self.best - previous
        improved = gain > IMPROVEMENT_THRESHOLD
        self.stagnation = 0 if improved else self.stagnation + 1
        self.recent.append(improved)
        return gain, self.state(), self.evaluations == self.budget


def train(output: Path, seed: int, episodes: int, budget: int):
    """Train on matching simulator seeds and freeze all learned policies."""
    output.mkdir(parents=True, exist_ok=True)
    if (output / "policies.json").exists():
        raise FileExistsError(f"{output / 'policies.json'} already exists")
    tabular = TabularQ()
    trained = {}
    for name, gamma in (("tabular", 0.95), ("dqn", 0.95), ("dqn-myopic", 0.0)):
        rng = np.random.default_rng(seed)
        model = tabular if name == "tabular" else DQN(rng)
        target = [] if name == "tabular" else [w.copy() for w in model.weights]
        replay = []
        updates = 0
        for episode in range(episodes):
            # Each policy encounters the same independently randomized episode setup.
            simulator = SearchSimulator(np.random.default_rng([seed, episode]), budget)
            state = simulator.state()
            epsilon = max(0.10, 1 - episode / max(1, episodes * 0.8))
            for _ in range(budget):
                action = int(rng.integers(N_ACTIONS)) if rng.random() < epsilon else model(state)
                reward, next_state, terminal = simulator.step(action)
                transition = (state, action, reward, next_state, terminal)
                if name == "tabular":
                    model.update(*transition, gamma)
                else:
                    if len(replay) < 4096:
                        replay.append(transition)
                    else:
                        replay[(episode * budget + simulator.evaluations - 1) % 4096] = transition
                    if len(replay) >= 32 and simulator.evaluations % 2 == 0:
                        batch = [replay[i] for i in rng.integers(len(replay), size=32)]
                        model.update(batch, target, gamma)
                        updates += 1
                        if updates % 100 == 0:
                            target = [w.copy() for w in model.weights]
                state = next_state

        if name != "tabular":
            np.savez_compressed(output / f"{name}.npz", *model.weights)
        trained[name] = model

    manifest = {
        "seed": seed, "episodes": episodes, "budget": budget,
        "discount": {"tabular": 0.95, "dqn": 0.95, "dqn-myopic": 0.0},
        "tabular": [[list(key), values.tolist()] for key, values in tabular.values.items()],
        "simulator_diagnostics": simulator_diagnostics(trained, seed, budget),
    }
    (output / "policies.json").write_text(json.dumps(manifest, indent=2))


def simulator_diagnostics(trained, seed, budget):
    """Evaluate frozen policies on separate simulator episodes."""
    results = {}
    for name, policy in {"default-mix": lambda _: 1, "stagnation": stagnation_policy, **trained}.items():
        scores = []
        mean_best_scores = []
        actions = [0] * N_ACTIONS
        for episode in range(32):
            simulator = SearchSimulator(np.random.default_rng([seed, episode, 1]), budget)
            trajectory = []
            for _ in range(budget):
                action = policy(simulator.state())
                actions[action] += 1
                simulator.step(action)
                trajectory.append(simulator.best)
            scores.append(simulator.best)
            mean_best_scores.append(mean(trajectory))
        results[name] = {
            "episodes": len(scores),
            "mean_final_score": mean(scores),
            "mean_best_score": mean(mean_best_scores),
            "action_counts": actions,
        }
    return results


def load_policy(name, models: Path):
    manifest = json.loads((models / "policies.json").read_text())
    if name == "tabular":
        policy = TabularQ()
        policy.values = {tuple(key): np.asarray(values) for key, values in manifest["tabular"]}
        return policy

    policy = DQN(np.random.default_rng(0))
    with np.load(models / f"{name}.npz", allow_pickle=False) as saved:
        weights = [saved[f"arr_{i}"] for i in range(len(policy.weights))]
    if [w.shape for w in weights] != [w.shape for w in policy.weights]:
        raise ValueError(f"Incompatible weights for {name}")
    if not all(np.isfinite(w).all() for w in weights):
        raise ValueError(f"Non-finite weights for {name}")
    policy.weights = weights
    return policy
