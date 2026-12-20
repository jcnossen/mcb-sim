"""Tabular Q-learning optimizer navigating the 5-factor MCB atomization trade-space.

Formulates 5-lever operating-point search as a constrained Markov Decision Process (MDP):
- State: discrete 5-tuple of indices (air_p, liq_p, temp_c, volt_kv, air_speed).
- Actions: increment or decrement any of the 5 physical levers, or hold steady (11 actions).
- Reward: shaped objective minimizing log10(net power per 1e15 CCN/s) while enforcing
  boat-engineering constraints (max clogging risk, max complexity, max deck footprint,
  and dry particle diameter within the 25–180 nm CCN sweet spot).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple

from .physics import AtomizerParams, AtomizerResult, evaluate_design

State = Tuple[int, int, int, int, int]


@dataclass(frozen=True)
class OptimizationSummary:
    """Result of a Q-learning search across the 5-factor atomization space."""

    best_result: AtomizerResult
    best_reward: float
    trajectory: List[AtomizerResult]
    episode_best_power_kw: List[float]
    episodes: int


class MCBTradeSpaceEnv:
    """Discrete 5-lever MDP environment wrapping the first-principles MCB physics model."""

    def __init__(
        self,
        free_waste_heat: bool = False,
        max_clog_risk: float = 5.0,
        max_complexity: float = 6.0,
        max_footprint_m2: float = 120.0,
        air_levels: Sequence[float] = (0.0, 0.12, 1.5, 4.0, 8.0, 15.0),
        liq_levels: Sequence[float] = (0.2, 2.0, 6.0, 15.0, 24.0),
        temp_levels: Sequence[float] = (20.0, 140.0, 200.0, 250.0, 320.0),
        volt_levels: Sequence[float] = (0.0, 3.0, 6.0, 10.0),
        wind_levels: Sequence[float] = (10.0, 12.0, 180.0, 340.0),
    ) -> None:
        self.free_waste_heat = free_waste_heat
        self.max_clog_risk = max_clog_risk
        self.max_complexity = max_complexity
        self.max_footprint_m2 = max_footprint_m2
        self.grids: Tuple[Tuple[float, ...], ...] = (
            tuple(air_levels),
            tuple(liq_levels),
            tuple(temp_levels),
            tuple(volt_levels),
            tuple(wind_levels),
        )
        self.n_actions = 11  # 5 axes * (+1 / -1) + 1 stay action
        self._cache: Dict[State, Tuple[AtomizerResult, float]] = {}

    def state_to_params(self, state: State) -> AtomizerParams:
        return AtomizerParams(
            air_pressure_mpa=self.grids[0][state[0]],
            liquid_pressure_mpa=self.grids[1][state[1]],
            temperature_c=self.grids[2][state[2]],
            voltage_kv=self.grids[3][state[3]],
            air_speed_ms=self.grids[4][state[4]],
        )

    def nearest_state(self, params: AtomizerParams) -> State:
        vals = (
            params.air_pressure_mpa,
            params.liquid_pressure_mpa,
            params.temperature_c,
            params.voltage_kv,
            params.air_speed_ms,
        )
        idxs = []
        for axis, val in enumerate(vals):
            grid = self.grids[axis]
            best_i = min(range(len(grid)), key=lambda i: abs(grid[i] - val))
            idxs.append(best_i)
        return (idxs[0], idxs[1], idxs[2], idxs[3], idxs[4])

    def evaluate_state(self, state: State) -> Tuple[AtomizerResult, float]:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        res = evaluate_design(self.state_to_params(state), free_waste_heat=self.free_waste_heat)
        reward = self.compute_reward(res)
        self._cache[state] = (res, reward)
        return res, reward

    def is_feasible(self, res: AtomizerResult) -> bool:
        return (
            res.clog_risk <= self.max_clog_risk
            and res.complexity <= self.max_complexity
            and res.footprint_m2 <= self.max_footprint_m2
            and 25.0 <= res.d_dry_cmd_nm <= 180.0
        )

    def compute_reward(self, res: AtomizerResult) -> float:
        """Higher reward = lower log-power while respecting boat engineering constraints."""
        power_score = 4.0 - math.log10(max(0.5, res.p_total_kw))
        penalty = 0.0
        if res.clog_risk > self.max_clog_risk:
            penalty += 2.0 * (res.clog_risk - self.max_clog_risk)
        if res.complexity > self.max_complexity:
            penalty += 2.0 * (res.complexity - self.max_complexity)
        if res.footprint_m2 > self.max_footprint_m2:
            penalty += 1.5 * math.log10(res.footprint_m2 / max(1.0, self.max_footprint_m2))
        if res.d_dry_cmd_nm < 25.0:
            penalty += 0.1 * (25.0 - res.d_dry_cmd_nm)
        elif res.d_dry_cmd_nm > 180.0:
            penalty += 2.5 * math.log10(res.d_dry_cmd_nm / 180.0)
        return power_score - penalty

    def step(self, state: State, action: int) -> Tuple[State, float, AtomizerResult]:
        if action == 10:
            next_state = state
        else:
            axis = action // 2
            delta = 1 if (action % 2 == 0) else -1
            coords = list(state)
            coords[axis] = max(0, min(len(self.grids[axis]) - 1, coords[axis] + delta))
            next_state = (coords[0], coords[1], coords[2], coords[3], coords[4])
        res, reward = self.evaluate_state(next_state)
        return next_state, reward, res

    def random_state(self, rng: random.Random) -> State:
        return (
            rng.randrange(len(self.grids[0])),
            rng.randrange(len(self.grids[1])),
            rng.randrange(len(self.grids[2])),
            rng.randrange(len(self.grids[3])),
            rng.randrange(len(self.grids[4])),
        )


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning agent for the 5-lever MCB environment."""

    def __init__(
        self,
        n_actions: int = 11,
        alpha: float = 0.25,
        gamma: float = 0.90,
        epsilon_start: float = 0.90,
        epsilon_end: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.rng = random.Random(seed)
        self.q_table: Dict[State, List[float]] = {}

    def _q_values(self, state: State) -> List[float]:
        vals = self.q_table.get(state)
        if vals is None:
            vals = [0.0] * self.n_actions
            self.q_table[state] = vals
        return vals

    def select_action(self, state: State, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.n_actions)
        q_vals = self._q_values(state)
        max_q = max(q_vals)
        best_actions = [i for i, q in enumerate(q_vals) if q >= max_q - 1e-12]
        return self.rng.choice(best_actions)

    def update(self, state: State, action: int, reward: float, next_state: State) -> None:
        q_vals = self._q_values(state)
        next_max = max(self._q_values(next_state))
        td_target = reward + self.gamma * next_max
        q_vals[action] += self.alpha * (td_target - q_vals[action])


def run_qlearning_optimization(
    env: MCBTradeSpaceEnv,
    start_params: AtomizerParams | None = None,
    episodes: int = 2000,
    steps_per_episode: int = 24,
    seed: int = 42,
) -> OptimizationSummary:
    """Train a Q-learning agent on MCBTradeSpaceEnv and roll out its greedy policy."""
    agent = QLearningAgent(n_actions=env.n_actions, alpha=0.35, gamma=0.92, seed=seed)
    best_res, best_reward = env.evaluate_state(
        env.nearest_state(start_params) if start_params else env.random_state(agent.rng)
    )
    episode_best_power: List[float] = []

    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        epsilon = agent.epsilon_start * ((agent.epsilon_end / agent.epsilon_start) ** frac)
        if start_params is not None and ep % 3 == 0:
            state = env.nearest_state(start_params)
        else:
            state = env.random_state(agent.rng)

        for _ in range(steps_per_episode):
            action = agent.select_action(state, epsilon)
            next_state, reward, res = env.step(state, action)
            agent.update(state, action, reward, next_state)
            if reward > best_reward:
                best_reward = reward
                best_res = res
            state = next_state

        episode_best_power.append(best_res.p_total_kw)

    # Greedy policy rollout from start_params (or effervescent 15 MPa default)
    rollout_start = start_params or AtomizerParams(15.0, 15.0, 20.0, 0.0, 12.0)
    state = env.nearest_state(rollout_start)
    init_res, _ = env.evaluate_state(state)
    trajectory: List[AtomizerResult] = [init_res]
    visited = {state}
    for _ in range(18):
        action = agent.select_action(state, epsilon=0.0)
        next_state, reward, res = env.step(state, action)
        if next_state == state or next_state in visited:
            break
        visited.add(next_state)
        trajectory.append(res)
        if reward > best_reward:
            best_reward = reward
            best_res = res
        state = next_state

    return OptimizationSummary(
        best_result=best_res,
        best_reward=best_reward,
        trajectory=trajectory,
        episode_best_power_kw=episode_best_power,
        episodes=episodes,
    )
