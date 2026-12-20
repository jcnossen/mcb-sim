"""Global mixed-architecture optimizer (Differential Evolution + Coordinate Polishing) for MCB.

Optimizes internal nozzle geometry, thermodynamics, pretreatment, and salinity dilution across
all 5 nozzle architectures to minimize **net ship electrical power per GW of reflected solar
cooling (`kw_per_gw_cooling`)** under strict shipboard reliability, clogging, and deck limits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple

from .cloud import MarineEnvironment
from .nozzle_sim import (
    SHIP_SCENARIOS,
    NozzleDesignResult,
    ShipScenario,
    evaluate_architecture,
)

# Parameter bounds (name, lo, hi) for each of the 5 architectures
ARCH_BOUNDS: Dict[str, List[Tuple[str, float, float]]] = {
    "flash_delaval": [
        ("temp_c", 135.0, 355.0),
        ("throat_um", 120.0, 550.0),
        ("area_ratio", 2.0, 22.0),
        ("div_half_angle_deg", 5.0, 20.0),
        ("p_over_psat", 1.08, 1.55),
        ("us_cavitation_w_per_l", 0.0, 55.0),
        ("nf_stages", 1.0, 2.0),
    ],
    "hot_ro_flash": [
        ("ro_temp_c", 160.0, 350.0),
        ("blend_ratio", 1.0, 11.0),
        ("throat_um", 120.0, 550.0),
        ("area_ratio", 2.0, 22.0),
        ("mix_len_mm", 0.5, 12.0),
        ("us_cavitation_w_per_l", 0.0, 55.0),
    ],
    "warm_effervescent": [
        ("air_p_mpa", 1.5, 22.0),
        ("glr", 0.14, 1.40),
        ("temp_c", 20.0, 255.0),
        ("orifice_um", 120.0, 320.0),
        ("l_over_d", 0.6, 5.0),
        ("softened", 0.0, 1.0),
        ("use_cyclone_cut", 0.0, 1.0),
    ],
    "flow_focusing": [
        ("d_orifice_um", 55.0, 220.0),
        ("h_over_d", 0.15, 1.45),
        ("dp_gas_mpa", 0.06, 2.20),
        ("q_ul_min", 0.05, 35.0),
        ("volt_kv", 0.0, 7.5),
        ("temp_c", 20.0, 155.0),
        ("blend_ratio", 0.0, 8.5),
    ],
    "crossflow_rayleigh": [
        ("liq_p_mpa", 6.0, 48.0),
        ("pore_um", 0.40, 2.40),
        ("blend_ratio", 0.0, 11.5),
        ("crossflow_vel_ms", 0.10, 1.40),
        ("recovery_frac", 0.25, 0.78),
        ("temp_c", 20.0, 92.0),
        ("piezo_lock", 0.0, 1.0),
    ],
}


@dataclass(frozen=True)
class ArchOptResult:
    """Optimization outcome for one nozzle architecture on one ship scenario."""

    architecture: str
    ship_name: str
    feasible: bool
    best_result: NozzleDesignResult
    evaluations: int
    robust_mean_kw_per_gw: float
    robust_worst_kw_per_gw: float


def _vec_to_dict(arch: str, vec: List[float]) -> Dict[str, float]:
    bounds = ARCH_BOUNDS[arch]
    return {bounds[i][0]: vec[i] for i in range(len(bounds))}


def _loss_fn(res: NozzleDesignResult, ship: ShipScenario) -> Tuple[float, bool]:
    """Strictly penalized objective: primary = kw_per_gw_cooling; infeasible designs penalized steeply."""
    viol = (
        max(0.0, res.clog_risk - ship.max_clog_risk) * 4.0
        + max(0.0, res.complexity - ship.max_complexity) * 4.0
        + max(0.0, res.footprint_m2 - ship.max_deck_m2) * 0.25
        + res.stability_penalty * 5.0
    )
    feasible = (
        res.clog_risk <= ship.max_clog_risk + 1e-6
        and res.complexity <= ship.max_complexity + 1e-6
        and res.footprint_m2 <= ship.max_deck_m2 + 1e-6
        and res.stability_penalty <= 1e-6
    )
    # Primary metric: kW per GW reflected solar cooling
    base = res.cloud.kw_per_gw_cooling
    if not feasible:
        return base + 1.0e5 + 5.0e4 * viol, False
    return base, True


def evaluate_weather_robustness(
    res: NozzleDesignResult,
    ship: ShipScenario,
) -> Tuple[float, float]:
    """Evaluate design across 9 marine stratocumulus weather regimes (updraft × RH × background N_d)."""
    weather_grid = [
        MarineEnvironment(updraft_ms=0.18, relative_humidity=0.75, bg_nd_cm3=50.0, exhaust_lofting=ship.exhaust_lofting),
        MarineEnvironment(updraft_ms=0.18, relative_humidity=0.85, bg_nd_cm3=110.0, exhaust_lofting=ship.exhaust_lofting),
        MarineEnvironment(updraft_ms=0.35, relative_humidity=0.72, bg_nd_cm3=80.0, exhaust_lofting=ship.exhaust_lofting),
        MarineEnvironment(updraft_ms=0.35, relative_humidity=0.80, bg_nd_cm3=80.0, exhaust_lofting=ship.exhaust_lofting),
        MarineEnvironment(updraft_ms=0.35, relative_humidity=0.88, bg_nd_cm3=120.0, exhaust_lofting=ship.exhaust_lofting),
        MarineEnvironment(updraft_ms=0.60, relative_humidity=0.80, bg_nd_cm3=50.0, exhaust_lofting=ship.exhaust_lofting),
        MarineEnvironment(updraft_ms=0.60, relative_humidity=0.85, bg_nd_cm3=110.0, exhaust_lofting=ship.exhaust_lofting),
    ]
    vals = []
    for env in weather_grid:
        r = evaluate_architecture(res.architecture, res.params, ship, env)
        vals.append(r.cloud.kw_per_gw_cooling)
    return sum(vals) / len(vals), max(vals)


def optimize_architecture(
    architecture: str,
    ship: ShipScenario,
    pop_size: int = 28,
    generations: int = 38,
    seed: int = 42,
    env: MarineEnvironment | None = None,
) -> ArchOptResult:
    """Run Differential Evolution + adaptive coordinate pattern search on one architecture."""
    rng = random.Random(seed)
    bounds = ARCH_BOUNDS[architecture]
    dim = len(bounds)
    evals = 0

    def eval_vec(vec: List[float]) -> Tuple[float, bool, NozzleDesignResult]:
        nonlocal evals
        evals += 1
        r = evaluate_architecture(architecture, _vec_to_dict(architecture, vec), ship, env)
        loss, feas = _loss_fn(r, ship)
        return loss, feas, r

    # Latin-hypercube-like stratified initial population
    pop: List[List[float]] = []
    for i in range(pop_size):
        vec = []
        for j, (_, lo, hi) in enumerate(bounds):
            u = (i + rng.random()) / pop_size
            vec.append(lo + u * (hi - lo))
        rng.shuffle(pop)
        pop.append(vec)
    # Shuffle column-wise stratification properly
    for j in range(dim):
        col = [pop[i][j] for i in range(pop_size)]
        rng.shuffle(col)
        for i in range(pop_size):
            pop[i][j] = col[i]

    scores = [eval_vec(v) for v in pop]
    best_feas_loss = float("inf")
    best_feas_vec: List[float] | None = None
    best_feas_res: NozzleDesignResult | None = None
    best_any_idx = min(range(pop_size), key=lambda k: scores[k][0])

    for i, (loss, feas, res) in enumerate(scores):
        if feas and loss < best_feas_loss:
            best_feas_loss = loss
            best_feas_vec = list(pop[i])
            best_feas_res = res

    # Differential Evolution (DE/current-to-best/1/bin)
    for gen in range(generations):
        best_idx = min(range(pop_size), key=lambda k: scores[k][0])
        best_v = pop[best_idx]
        for i in range(pop_size):
            idxs = [k for k in range(pop_size) if k != i]
            r1, r2 = rng.sample(idxs, 2)
            f_mut = rng.uniform(0.45, 0.85)
            cr = 0.78
            j_rand = rng.randrange(dim)
            trial = list(pop[i])
            for j, (_, lo, hi) in enumerate(bounds):
                if rng.random() < cr or j == j_rand:
                    val = pop[i][j] + 0.5 * (best_v[j] - pop[i][j]) + f_mut * (pop[r1][j] - pop[r2][j])
                    # Reflect at boundaries
                    if val < lo:
                        val = lo + rng.random() * 0.1 * (hi - lo)
                    elif val > hi:
                        val = hi - rng.random() * 0.1 * (hi - lo)
                    trial[j] = val
            t_loss, t_feas, t_res = eval_vec(trial)
            if t_loss < scores[i][0]:
                pop[i] = trial
                scores[i] = (t_loss, t_feas, t_res)
                if t_feas and t_loss < best_feas_loss:
                    best_feas_loss = t_loss
                    best_feas_vec = list(trial)
                    best_feas_res = t_res

    # Local coordinate pattern-search polish around best feasible (or best overall)
    best_any_idx = min(range(pop_size), key=lambda k: scores[k][0])
    cur_vec = list(best_feas_vec) if best_feas_vec is not None else list(pop[best_any_idx])
    cur_loss, cur_feas, cur_res = eval_vec(cur_vec)

    step_frac = 0.08
    for _ in range(5):
        improved = False
        for j, (_, lo, hi) in enumerate(bounds):
            delta = step_frac * (hi - lo)
            for sgn in (-1.0, 1.0):
                cand = list(cur_vec)
                cand[j] = max(lo, min(hi, cand[j] + sgn * delta))
                c_loss, c_feas, c_res = eval_vec(cand)
                if c_loss < cur_loss - 1e-6:
                    cur_vec, cur_loss, cur_feas, cur_res = cand, c_loss, c_feas, c_res
                    improved = True
        if not improved:
            step_frac *= 0.45

    mean_w, worst_w = evaluate_weather_robustness(cur_res, ship)
    return ArchOptResult(
        architecture=architecture,
        ship_name=ship.name,
        feasible=cur_feas,
        best_result=cur_res,
        evaluations=evals,
        robust_mean_kw_per_gw=mean_w,
        robust_worst_kw_per_gw=worst_w,
    )


def _opt_worker(args: Tuple[str, str, int, int, int]) -> Tuple[str, ArchOptResult]:
    sk, arch, pop_size, generations, seed = args
    ship = SHIP_SCENARIOS[sk]
    return sk, optimize_architecture(arch, ship, pop_size=pop_size, generations=generations, seed=seed)


def run_global_benchmark(
    scenarios: List[str] | None = None,
    pop_size: int = 24,
    generations: int = 32,
    seed: int = 42,
) -> Dict[str, List[ArchOptResult]]:
    """Optimize all 5 architectures across selected ship scenarios in parallel and rank by kW/GW."""
    from concurrent.futures import ProcessPoolExecutor

    scen_keys = scenarios or list(SHIP_SCENARIOS.keys())
    tasks = []
    for sk in scen_keys:
        for idx, arch in enumerate(ARCH_BOUNDS.keys()):
            tasks.append((sk, arch, pop_size, generations, seed + idx * 17))

    out: Dict[str, List[ArchOptResult]] = {sk: [] for sk in scen_keys}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for sk, res in pool.map(_opt_worker, tasks):
            out[sk].append(res)

    for sk in scen_keys:
        out[sk].sort(key=lambda r: (0 if r.feasible else 1, r.best_result.cloud.kw_per_gw_cooling))
    return out


if __name__ == "__main__":
    summary = run_global_benchmark()
    for sk, items in summary.items():
        ship = SHIP_SCENARIOS[sk]
        print(f"\n=== {ship.name} (max clog {ship.max_clog_risk}, comp {ship.max_complexity}, deck {ship.max_deck_m2} m2) ===")
        for r in items:
            d = r.best_result
            c = d.cloud
            tag = "FEAS" if r.feasible else "INFEAS"
            print(
                f"  [{tag:6s}] {r.architecture:18s} ({d.mfg_tier:14s}) | {c.kw_per_gw_cooling:6.2f} kW/GW (COP {c.climate_leverage_cop:8.0f}x) "
                f"| {d.p_total_kw:6.1f} kW ({c.kw_per_1e15_activated:5.1f} kW/1e15act) "
                f"| dry={d.d_dry_cmd_nm:5.1f}nm GSD={d.gsd:.2f} orif={d.min_orifice_um:5.1f}um N={d.n_nozzles:<7d} "
                f"| clog={d.clog_risk:.1f} comp={d.complexity:.1f} area={d.footprint_m2:4.1f}m2 "
                f"| weather={r.robust_mean_kw_per_gw:5.2f}/{r.robust_worst_kw_per_gw:5.2f} | {d.regime}"
            )
