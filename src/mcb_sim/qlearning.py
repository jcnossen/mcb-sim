"""Constrained 6D Q-learning and continuous Projected Gradient Descent optimizers for MCB."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple

from .cloud import MarineEnvironment, simulate_plume_and_cloud
from .physics import PRESETS, AtomizerParams, AtomizerResult, evaluate_design

State = Tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class OptimizationSummary:
    """Result of a constrained search across the 6-lever atomization space."""

    best_result: AtomizerResult
    best_reward: float
    trajectory: List[AtomizerResult]
    episode_best_power_kw: List[float]
    episodes: int


class MCBTradeSpaceEnv:
    """Discrete 6-lever MDP environment wrapping the first-principles MCB physics & cloud models."""

    def __init__(
        self,
        free_waste_heat: bool = False,
        engine_type: str = "2stroke",
        engine_power_mw: float = 15.0,
        softened_seawater: bool = True,
        shrouded_rotor: bool = False,
        steam_assisted: bool = False,
        env: MarineEnvironment | None = None,
        objective: str = "power",  # "power" or "leverage"
        max_clog_risk: float = 5.0,
        max_complexity: float = 6.0,
        max_footprint_m2: float = 120.0,
        air_levels: Sequence[float] = (0.0, 1.0, 4.0, 8.0, 15.0),
        liq_levels: Sequence[float] = (0.4, 4.0, 15.0, 24.0),
        temp_levels: Sequence[float] = (20.0, 140.0, 210.0, 250.0, 320.0),
        volt_levels: Sequence[float] = (0.0, 4.5, 7.0),
        wind_levels: Sequence[float] = (12.0, 180.0, 340.0),
        glr_levels: Sequence[float] = (0.0, 0.35, 0.70, 1.20),
    ) -> None:
        self.free_waste_heat = free_waste_heat
        self.engine_type = engine_type
        self.engine_power_mw = engine_power_mw
        self.softened_seawater = softened_seawater
        self.shrouded_rotor = shrouded_rotor
        self.steam_assisted = steam_assisted
        self.env = env or MarineEnvironment()
        self.objective = objective
        self.max_clog_risk = max_clog_risk
        self.max_complexity = max_complexity
        self.max_footprint_m2 = max_footprint_m2
        self.grids: Tuple[Tuple[float, ...], ...] = (
            tuple(air_levels),
            tuple(liq_levels),
            tuple(temp_levels),
            tuple(volt_levels),
            tuple(wind_levels),
            tuple(glr_levels),
        )
        self.n_actions = 13  # 6 axes * (+1 / -1) + 1 stay action
        self._cache: Dict[State, Tuple[AtomizerResult, float]] = {}

    def state_to_params(self, state: State) -> AtomizerParams:
        return AtomizerParams(
            air_pressure_mpa=self.grids[0][state[0]],
            liquid_pressure_mpa=self.grids[1][state[1]],
            temperature_c=self.grids[2][state[2]],
            voltage_kv=self.grids[3][state[3]],
            air_speed_ms=self.grids[4][state[4]],
            glr=self.grids[5][state[5]],
        )

    def nearest_state(self, params: AtomizerParams) -> State:
        vals = (
            params.air_pressure_mpa,
            params.liquid_pressure_mpa,
            params.temperature_c,
            params.voltage_kv,
            params.air_speed_ms,
            params.glr,
        )
        idxs = []
        for axis, val in enumerate(vals):
            grid = self.grids[axis]
            best_i = min(range(len(grid)), key=lambda i: abs(grid[i] - val))
            idxs.append(best_i)
        return (idxs[0], idxs[1], idxs[2], idxs[3], idxs[4], idxs[5])

    def evaluate_state(self, state: State) -> Tuple[AtomizerResult, float]:
        cached = self._cache.get(state)
        if cached is not None:
            return cached
        res = evaluate_design(
            self.state_to_params(state),
            free_waste_heat=self.free_waste_heat,
            engine_type=self.engine_type,
            engine_power_mw=self.engine_power_mw,
            softened_seawater=self.softened_seawater,
            shrouded_rotor=self.shrouded_rotor,
            steam_assisted=self.steam_assisted,
        )
        reward = self.compute_reward(res)
        self._cache[state] = (res, reward)
        return res, reward

    def is_feasible(self, res: AtomizerResult) -> bool:
        return (
            res.clog_risk <= self.max_clog_risk + 1e-6
            and res.complexity <= self.max_complexity + 1e-6
            and res.footprint_m2 <= self.max_footprint_m2 + 1e-6
            and 25.0 <= res.d_dry_cmd_nm <= 180.0
        )

    def compute_reward(self, res: AtomizerResult) -> float:
        """Higher reward = lower net power (or higher climate leverage) while obeying ship constraints."""
        if self.objective == "leverage":
            cloud = simulate_plume_and_cloud(res, self.env)
            base_score = math.log10(max(1.0, cloud.climate_leverage_ratio))
        else:
            base_score = 4.0 - math.log10(max(0.5, res.p_total_kw))

        penalty = 0.0
        if res.clog_risk > self.max_clog_risk:
            d = res.clog_risk - self.max_clog_risk
            penalty += 2.5 * d + 2.0 * d * d
        if res.complexity > self.max_complexity:
            d = res.complexity - self.max_complexity
            penalty += 2.5 * d + 2.0 * d * d
        if res.footprint_m2 > self.max_footprint_m2:
            d = math.log10(res.footprint_m2 / max(1.0, self.max_footprint_m2))
            penalty += 4.0 * d + 3.0 * d * d
        if res.d_dry_cmd_nm < 25.0:
            penalty += 0.15 * (25.0 - res.d_dry_cmd_nm)
        elif res.d_dry_cmd_nm > 180.0:
            penalty += 3.0 * math.log10(res.d_dry_cmd_nm / 180.0)
        return base_score - penalty

    def step(self, state: State, action: int) -> Tuple[State, float, AtomizerResult]:
        if action == 12:
            next_state = state
        else:
            axis = action // 2
            delta = 1 if (action % 2 == 0) else -1
            coords = list(state)
            coords[axis] = max(0, min(len(self.grids[axis]) - 1, coords[axis] + delta))
            next_state = (coords[0], coords[1], coords[2], coords[3], coords[4], coords[5])
        res, reward = self.evaluate_state(next_state)
        return next_state, reward, res

    def random_state(self, rng: random.Random) -> State:
        return (
            rng.randrange(len(self.grids[0])),
            rng.randrange(len(self.grids[1])),
            rng.randrange(len(self.grids[2])),
            rng.randrange(len(self.grids[3])),
            rng.randrange(len(self.grids[4])),
            rng.randrange(len(self.grids[5])),
        )


class QLearningAgent:
    """Epsilon-greedy tabular Q-learning agent for the 6-lever MCB environment."""

    def __init__(
        self,
        n_actions: int = 13,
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

    def _q(self, state: State) -> List[float]:
        if state not in self.q_table:
            self.q_table[state] = [0.0] * self.n_actions
        return self.q_table[state]

    def select_action(self, state: State, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.n_actions)
        q_vals = self._q(state)
        max_q = max(q_vals)
        best_actions = [i for i, q in enumerate(q_vals) if q >= max_q - 1e-12]
        return self.rng.choice(best_actions)

    def update(self, state: State, action: int, reward: float, next_state: State) -> None:
        q_vals = self._q(state)
        next_max = max(self._q(next_state))
        td_target = reward + self.gamma * next_max
        q_vals[action] += self.alpha * (td_target - q_vals[action])


def run_qlearning_optimization(
    env: MCBTradeSpaceEnv,
    start_params: AtomizerParams,
    episodes: int = 2000,
    max_steps_per_episode: int = 26,
    seed: int = 42,
) -> OptimizationSummary:
    """Train a Q-learning agent on the 6-lever MDP and return the best strictly feasible design."""
    agent = QLearningAgent(n_actions=env.n_actions, alpha=0.35, gamma=0.92, seed=seed)
    start_state = env.nearest_state(start_params)

    best_res, best_reward = env.evaluate_state(start_state)
    best_feasible_res: AtomizerResult | None = best_res if env.is_feasible(best_res) else None
    best_feasible_reward = best_reward if best_feasible_res is not None else -1e9
    episode_best_power: List[float] = []

    for ep in range(episodes):
        frac = ep / max(1, episodes - 1)
        eps = agent.epsilon_start * ((agent.epsilon_end / agent.epsilon_start) ** frac)
        state = start_state if (ep % 3 == 0) else env.random_state(agent.rng)
        for _ in range(max_steps_per_episode):
            action = agent.select_action(state, eps)
            next_state, reward, res = env.step(state, action)
            agent.update(state, action, reward, next_state)
            if reward > best_reward:
                best_reward = reward
                best_res = res
            if env.is_feasible(res) and reward > best_feasible_reward:
                best_feasible_reward = reward
                best_feasible_res = res
            state = next_state
        tracked = best_feasible_res if best_feasible_res is not None else best_res
        episode_best_power.append(tracked.p_total_kw)

    final_best_res = best_feasible_res if best_feasible_res is not None else best_res
    final_best_reward = best_feasible_reward if best_feasible_res is not None else best_reward

    trajectory: List[AtomizerResult] = []
    state = start_state
    res, _ = env.evaluate_state(state)
    trajectory.append(res)
    visited = {state}
    for _ in range(20):
        action = agent.select_action(state, epsilon=0.0)
        next_state, _, res = env.step(state, action)
        if next_state in visited:
            break
        visited.add(next_state)
        trajectory.append(res)
        state = next_state
    if final_best_res.p_total_kw < trajectory[-1].p_total_kw:
        trajectory.append(final_best_res)

    return OptimizationSummary(
        best_result=final_best_res,
        best_reward=final_best_reward,
        trajectory=trajectory,
        episode_best_power_kw=episode_best_power,
        episodes=episodes,
    )


def run_projected_gradient_descent(
    free_waste_heat: bool = True,
    engine_type: str = "2stroke",
    engine_power_mw: float = 5.0,
    softened_seawater: bool = True,
    shrouded_rotor: bool = False,
    steam_assisted: bool = False,
    env: MarineEnvironment | None = None,
    objective: str = "power",
    max_clog_risk: float = 5.0,
    max_complexity: float = 6.0,
    max_footprint_m2: float = 40.0,
    max_iters: int = 65,
) -> OptimizationSummary:
    """Multi-start continuous 6D Projected Gradient Descent with Armijo backtracking line search."""
    e = env or MarineEnvironment()
    bounds = (
        (0.0, 20.0),    # air_pressure_mpa
        (0.1, 50.0),    # liquid_pressure_mpa
        (20.0, 380.0),  # temperature_c
        (0.0, 15.0),    # voltage_kv
        (5.0, 500.0),   # air_speed_ms
        (0.0, 2.0),     # glr
    )

    def to_params(u: Sequence[float]) -> AtomizerParams:
        return AtomizerParams(
            air_pressure_mpa=bounds[0][0] + u[0] * (bounds[0][1] - bounds[0][0]),
            liquid_pressure_mpa=bounds[1][0] + u[1] * (bounds[1][1] - bounds[1][0]),
            temperature_c=bounds[2][0] + u[2] * (bounds[2][1] - bounds[2][0]),
            voltage_kv=bounds[3][0] + u[3] * (bounds[3][1] - bounds[3][0]),
            air_speed_ms=bounds[4][0] + u[4] * (bounds[4][1] - bounds[4][0]),
            glr=bounds[5][0] + u[5] * (bounds[5][1] - bounds[5][0]),
        )

    def to_u(p: AtomizerParams) -> List[float]:
        raw = (
            p.air_pressure_mpa,
            p.liquid_pressure_mpa,
            p.temperature_c,
            p.voltage_kv,
            p.air_speed_ms,
            p.glr,
        )
        return [
            max(0.0, min(1.0, (raw[i] - bounds[i][0]) / (bounds[i][1] - bounds[i][0])))
            for i in range(6)
        ]

    def eval_loss(u: Sequence[float]) -> Tuple[float, AtomizerResult]:
        r = evaluate_design(
            to_params(u),
            free_waste_heat=free_waste_heat,
            engine_type=engine_type,
            engine_power_mw=engine_power_mw,
            softened_seawater=softened_seawater,
            shrouded_rotor=shrouded_rotor,
            steam_assisted=steam_assisted,
        )
        pen = 0.0
        if r.clog_risk > max_clog_risk:
            d = r.clog_risk - max_clog_risk
            pen += 3.0 * d * d + 2.0 * d
        if r.complexity > max_complexity:
            d = r.complexity - max_complexity
            pen += 3.0 * d * d + 2.0 * d
        if r.footprint_m2 > max_footprint_m2:
            d = math.log10(r.footprint_m2 / max(1.0, max_footprint_m2))
            pen += 4.0 * d * d + 3.0 * d
        if r.d_dry_cmd_nm < 28.0:
            pen += 0.2 * (28.0 - r.d_dry_cmd_nm)
        elif r.d_dry_cmd_nm > 180.0:
            pen += 3.0 * math.log10(r.d_dry_cmd_nm / 180.0)
        if objective == "leverage":
            c = simulate_plume_and_cloud(r, e)
            base = -math.log10(max(1.0, c.climate_leverage_ratio))
        else:
            base = math.log10(max(0.5, r.p_total_kw))
        return base + pen, r

    def is_feasible(r: AtomizerResult) -> bool:
        return (
            r.clog_risk <= max_clog_risk + 1e-6
            and r.complexity <= max_complexity + 1e-6
            and r.footprint_m2 <= max_footprint_m2 + 1e-6
            and 25.0 <= r.d_dry_cmd_nm <= 180.0
        )

    best_loss = float("inf")
    best_res: AtomizerResult | None = None
    best_path: List[AtomizerResult] = []
    best_feas_loss = float("inf")
    best_feas_res: AtomizerResult | None = None
    best_feas_path: List[AtomizerResult] = []

    for key, start_p in PRESETS.items():
        if key == "ultrasonic_90mhz":
            continue
        u = to_u(start_p)
        cur_loss, cur_r = eval_loss(u)
        path = [cur_r]
        lr = 0.12
        for _ in range(max_iters):
            eps = 1e-3
            grad = [0.0] * 6
            for i in range(6):
                up = list(u)
                um = list(u)
                up[i] = min(1.0, u[i] + eps)
                um[i] = max(0.0, u[i] - eps)
                lp, _ = eval_loss(up)
                lm, _ = eval_loss(um)
                grad[i] = (lp - lm) / max(1e-6, up[i] - um[i])
            gnorm = math.sqrt(sum(g * g for g in grad))
            if gnorm < 1e-5:
                break
            improved = False
            step = lr
            for _ in range(8):
                cand = [max(0.0, min(1.0, u[i] - step * (grad[i] / gnorm))) for i in range(6)]
                cl, cr = eval_loss(cand)
                if cl < cur_loss - 1e-6:
                    u, cur_loss, cur_r = cand, cl, cr
                    path.append(cur_r)
                    improved = True
                    break
                step *= 0.5
            if not improved:
                lr *= 0.5
                if lr < 1e-4:
                    break
        if cur_loss < best_loss:
            best_loss = cur_loss
            best_res = cur_r
            best_path = path
        if is_feasible(cur_r) and cur_loss < best_feas_loss:
            best_feas_loss = cur_loss
            best_feas_res = cur_r
            best_feas_path = path

    final_res = best_feas_res if best_feas_res is not None else best_res
    final_loss = best_feas_loss if best_feas_res is not None else best_loss
    final_path = best_feas_path if best_feas_res is not None else best_path
    assert final_res is not None
    return OptimizationSummary(
        best_result=final_res,
        best_reward=-final_loss,
        trajectory=final_path,
        episode_best_power_kw=[r.p_total_kw for r in final_path],
        episodes=len(final_path),
    )
