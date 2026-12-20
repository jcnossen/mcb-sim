"""Weather-robust global mixed-integer optimizer & C++17 OpenMP Monte Carlo suite for MCB.

Iteration 2 (Post-Round-1 Critic Audit):
- Optimizes all 9 MCB architectures (6 CNC/DMLS/COTS + 3 micro/cleanroom benchmarks).
- Explicitly enumerates discrete binary hardware choices (`nf_stages`, `use_heat_pump`,
  `use_steam`, `use_cyclone_cut`, `softened`) so Differential Evolution never stalls on jumps.
- Optimizes a **5-point marine stratocumulus weather-robust objective** (`0.75 * mean + 0.25 * worst`
  of `kw_per_gw_cooling` across updraft, RH, background N_d, wind, and cloud fraction).
- Separates Tier 1 (`cnc_dmls_cots`) practical winners from Tier 2 (`precision_micro_array` /
  `cleanroom_mems`) exotic benchmarks.
- Runs a **1,000-sample OpenMP C++17 Monte Carlo epistemic + weather uncertainty sweep**
  (±25% coarse tail, ±0.10 GSD, 0.25–4x coagulation turbulence, ±8 K HX pinch, ±0.15 cloud fraction)
  on the top feasible Tier 1 designs per ship scenario to verify ranking robustness.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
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
from .parcel_cloud import evaluate_mc_batch_native, has_native_kernel

# Continuous parameter bounds per architecture
ARCH_BOUNDS: Dict[str, List[Tuple[str, float, float]]] = {
    "flash_delaval": [
        ("temp_c", 135.0, 350.0),
        ("throat_um", 220.0, 550.0),
        ("area_ratio", 2.0, 22.0),
        ("div_half_angle_deg", 5.0, 18.0),
        ("p_over_psat", 1.08, 1.45),
        ("us_j_per_l", 0.0, 350.0),
    ],
    "hot_ro_flash": [
        ("ro_temp_c", 170.0, 345.0),
        ("blend_ratio", 1.0, 10.5),
        ("throat_um", 220.0, 550.0),
        ("area_ratio", 2.0, 22.0),
        ("mix_l_over_d", 2.0, 12.0),
    ],
    "steam_ejector_flash": [
        ("p_steam_mpa", 0.55, 1.75),
        ("glr_steam", 0.18, 1.15),
        ("water_temp_c", 65.0, 175.0),
        ("throat_um", 220.0, 600.0),
    ],
    "hybrid_flash_effervescent": [
        ("temp_c", 115.0, 258.0),
        ("air_p_mpa", 0.35, 4.50),
        ("glr", 0.03, 0.38),
        ("throat_um", 220.0, 550.0),
        ("area_ratio", 2.0, 18.0),
    ],
    "preheated_flow_blurring": [
        ("d_orifice_um", 220.0, 800.0),
        ("dp_gas_mpa", 0.25, 1.95),
        ("glr", 0.20, 1.40),
        ("temp_c", 20.0, 180.0),
    ],
    "warm_effervescent": [
        ("air_p_mpa", 1.5, 22.0),
        ("glr", 0.14, 1.40),
        ("temp_c", 20.0, 255.0),
        ("orifice_um", 150.0, 320.0),
        ("l_over_d", 0.8, 4.5),
    ],
    "flow_focusing": [
        ("d_orifice_um", 55.0, 220.0),
        ("h_over_d", 0.35, 1.40),
        ("dp_gas_mpa", 0.08, 2.10),
        ("q_ul_min", 0.05, 35.0),
        ("volt_kv", 0.0, 7.2),
        ("temp_c", 20.0, 140.0),
        ("blend_ratio", 0.0, 8.0),
    ],
    "cots_membrane_rayleigh": [
        ("liq_p_mpa", 2.0, 8.0),
        ("pore_um", 0.45, 1.45),
        ("blend_ratio", 0.5, 11.5),
        ("crossflow_vel_ms", 0.15, 1.35),
        ("recovery_frac", 0.22, 0.72),
        ("temp_c", 20.0, 78.0),
    ],
    "crossflow_rayleigh": [
        ("liq_p_mpa", 8.0, 48.0),
        ("pore_um", 0.40, 2.30),
        ("blend_ratio", 0.0, 11.5),
        ("crossflow_vel_ms", 0.15, 1.35),
        ("recovery_frac", 0.25, 0.75),
        ("temp_c", 20.0, 90.0),
        ("piezo_lock", 0.0, 1.0),
    ],
}

# Explicit discrete hardware mode combinations per architecture
ARCH_DISCRETE_MODES: Dict[str, List[Dict[str, float]]] = {
    "flash_delaval": [{"nf_stages": 1.0}, {"nf_stages": 2.0}],
    "hot_ro_flash": [{}],
    "steam_ejector_flash": [{"softened": 0.0}, {"softened": 1.0}],
    "hybrid_flash_effervescent": [
        {"nf_stages": 1.0, "use_heat_pump": 0.0},
        {"nf_stages": 2.0, "use_heat_pump": 0.0},
        {"nf_stages": 1.0, "use_heat_pump": 1.0},
        {"nf_stages": 2.0, "use_heat_pump": 1.0},
    ],
    "preheated_flow_blurring": [
        {"use_steam": 0.0, "softened": 0.0},
        {"use_steam": 0.0, "softened": 1.0},
        {"use_steam": 1.0, "softened": 1.0},
    ],
    "warm_effervescent": [
        {"softened": 0.0, "use_cyclone_cut": 0.0},
        {"softened": 1.0, "use_cyclone_cut": 0.0},
        {"softened": 1.0, "use_cyclone_cut": 1.0},
    ],
    "flow_focusing": [{}],
    "cots_membrane_rayleigh": [{}],
    "crossflow_rayleigh": [{}],
}

# 5-point marine stratocumulus quadrature: (updraft_ms, rh, bg_nd_cm3, mbl_wind_ms, cloud_fraction)
WEATHER_QUADRATURE: Tuple[Tuple[float, float, float, float, float], ...] = (
    (0.35, 0.80, 80.0, 8.0, 0.75),   # Nominal stratocumulus
    (0.18, 0.74, 110.0, 6.0, 0.65),  # Weak updraft, polluted, dry air (hardest activation & lofting)
    (0.22, 0.86, 55.0, 7.0, 0.80),   # Low updraft, clean, humid
    (0.55, 0.82, 95.0, 11.0, 0.85),  # Strong updraft, breezy marine layer
    (0.42, 0.72, 60.0, 9.0, 0.60),   # Moderate updraft, drier & lower cloud cover
)


@dataclass(frozen=True)
class ArchOptResult:
    """Optimization outcome for one nozzle architecture on one ship scenario."""

    architecture: str
    ship_name: str
    feasible: bool
    best_result: NozzleDesignResult
    evaluations: int
    robust_obj_kw_per_gw: float
    robust_mean_kw_per_gw: float
    robust_worst_kw_per_gw: float
    mc_p10_kw_per_gw: float = 0.0
    mc_p50_kw_per_gw: float = 0.0
    mc_p90_kw_per_gw: float = 0.0


def _vec_to_dict(arch: str, vec: List[float], fixed: Dict[str, float]) -> Dict[str, float]:
    bounds = ARCH_BOUNDS[arch]
    d = dict(fixed)
    for i, (k, _, _) in enumerate(bounds):
        d[k] = vec[i]
    return d


def _eval_weather_robust(
    arch: str,
    params: Dict[str, float],
    ship: ShipScenario,
) -> Tuple[float, bool, NozzleDesignResult, float, float]:
    """Evaluate design across 5-point weather quadrature (0.75*mean + 0.25*worst) with strict constraints."""
    # First evaluate nominal point (index 0)
    w0, rh0, bg0, wnd0, cf0 = WEATHER_QUADRATURE[0]
    env0 = MarineEnvironment(
        updraft_ms=w0, relative_humidity=rh0, bg_nd_cm3=bg0, mbl_wind_ms=wnd0, exhaust_lofting=ship.exhaust_lofting
    )
    res0 = evaluate_architecture(arch, params, ship, env0, cloud_fraction=cf0)

    viol = (
        max(0.0, res0.clog_risk - ship.max_clog_risk) * 4.0
        + max(0.0, res0.complexity - ship.max_complexity) * 4.0
        + max(0.0, res0.footprint_m2 - ship.max_deck_m2) * 0.25
        + res0.stability_penalty * 5.0
    )
    feasible = (
        res0.clog_risk <= ship.max_clog_risk + 1e-6
        and res0.complexity <= ship.max_complexity + 1e-6
        and res0.footprint_m2 <= ship.max_deck_m2 + 1e-6
        and res0.stability_penalty <= 1e-6
    )

    if not feasible:
        base = res0.cloud.kw_per_gw_cooling
        return base + 1.0e5 + 5.0e4 * viol, False, res0, base, base

    # Evaluate remaining 4 quadrature weather points using fast C++17 batch/calls
    vals = [res0.cloud.kw_per_gw_cooling]
    for w, rh, bg, wnd, cf in WEATHER_QUADRATURE[1:]:
        e = MarineEnvironment(
            updraft_ms=w, relative_humidity=rh, bg_nd_cm3=bg, mbl_wind_ms=wnd, exhaust_lofting=ship.exhaust_lofting
        )
        r = evaluate_architecture(arch, params, ship, e, cloud_fraction=cf)
        vals.append(r.cloud.kw_per_gw_cooling)

    mean_v = sum(vals) / len(vals)
    worst_v = max(vals)
    obj = 0.75 * mean_v + 0.25 * worst_v
    return obj, True, res0, mean_v, worst_v


def optimize_architecture(
    architecture: str,
    ship: ShipScenario,
    pop_size: int = 34,
    generations: int = 48,
    seed: int = 42,
) -> ArchOptResult:
    """Explicitly enumerate discrete modes and run DE + coordinate polish per mode."""
    bounds = ARCH_BOUNDS[architecture]
    dim = len(bounds)
    modes = ARCH_DISCRETE_MODES[architecture]
    # Skip heat-pump mode on fueled ships (waste heat is already free!)
    active_modes = [
        m for m in modes if not (m.get("use_heat_pump", 0.0) >= 0.5 and ship.engine_type != "none")
    ]
    if not active_modes:
        active_modes = modes

    total_evals = 0
    global_best: Tuple[float, bool, NozzleDesignResult, float, float] | None = None

    for m_idx, fixed in enumerate(active_modes):
        rng = random.Random(seed + m_idx * 131)
        pop_n = max(18, pop_size // max(1, min(2, len(active_modes))))
        gens = max(28, generations - (6 if len(active_modes) > 2 else 0))

        # Stratified Latin-hypercube init
        pop: List[List[float]] = [[0.0] * dim for _ in range(pop_n)]
        for j, (_, lo, hi) in enumerate(bounds):
            col = [lo + ((i + rng.random()) / pop_n) * (hi - lo) for i in range(pop_n)]
            rng.shuffle(col)
            for i in range(pop_n):
                pop[i][j] = col[i]

        def eval_v(vec: List[float]):
            nonlocal total_evals
            total_evals += 1
            return _eval_weather_robust(architecture, _vec_to_dict(architecture, vec, fixed), ship)

        scores = [eval_v(v) for v in pop]
        best_feas_obj = float("inf")
        best_feas_vec: List[float] | None = None

        for i, sc in enumerate(scores):
            if sc[1] and sc[0] < best_feas_obj:
                best_feas_obj = sc[0]
                best_feas_vec = list(pop[i])

        for _ in range(gens):
            best_idx = min(range(pop_n), key=lambda k: scores[k][0])
            best_v = pop[best_idx]
            for i in range(pop_n):
                idxs = [k for k in range(pop_n) if k != i]
                r1, r2 = rng.sample(idxs, 2)
                f_mut = rng.uniform(0.45, 0.85)
                cr = 0.78
                j_rand = rng.randrange(dim)
                trial = list(pop[i])
                for j, (_, lo, hi) in enumerate(bounds):
                    if rng.random() < cr or j == j_rand:
                        val = pop[i][j] + 0.5 * (best_v[j] - pop[i][j]) + f_mut * (pop[r1][j] - pop[r2][j])
                        if val < lo:
                            val = lo + rng.random() * 0.08 * (hi - lo)
                        elif val > hi:
                            val = hi - rng.random() * 0.08 * (hi - lo)
                        trial[j] = val
                t_sc = eval_v(trial)
                if t_sc[0] < scores[i][0]:
                    pop[i] = trial
                    scores[i] = t_sc
                    if t_sc[1] and t_sc[0] < best_feas_obj:
                        best_feas_obj = t_sc[0]
                        best_feas_vec = list(trial)

        # Coordinate pattern-search polish
        best_any_idx = min(range(pop_n), key=lambda k: scores[k][0])
        cur_vec = list(best_feas_vec) if best_feas_vec is not None else list(pop[best_any_idx])
        cur_sc = eval_v(cur_vec)

        step_frac = 0.08
        for _ in range(5):
            improved = False
            for j, (_, lo, hi) in enumerate(bounds):
                delta = step_frac * (hi - lo)
                for sgn in (-1.0, 1.0):
                    cand = list(cur_vec)
                    cand[j] = max(lo, min(hi, cand[j] + sgn * delta))
                    c_sc = eval_v(cand)
                    if c_sc[0] < cur_sc[0] - 1e-6:
                        cur_vec, cur_sc = cand, c_sc
                        improved = True
            if not improved:
                step_frac *= 0.45

        if global_best is None or (cur_sc[1] and not global_best[1]) or (cur_sc[1] == global_best[1] and cur_sc[0] < global_best[0]):
            global_best = cur_sc

    assert global_best is not None
    obj, feas, res0, mean_v, worst_v = global_best
    return ArchOptResult(
        architecture=architecture,
        ship_name=ship.name,
        feasible=feas,
        best_result=res0,
        evaluations=total_evals,
        robust_obj_kw_per_gw=obj if feas else res0.cloud.kw_per_gw_cooling,
        robust_mean_kw_per_gw=mean_v,
        robust_worst_kw_per_gw=worst_v,
    )


def run_monte_carlo_sensitivity(
    res: NozzleDesignResult,
    ship: ShipScenario,
    n_samples: int = 1000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    """Run N-sample epistemic + weather Monte Carlo perturbation using C++17 OpenMP batch kernel.

    Perturbs simultaneously:
      - coarse_tail_vol ± 25% (log-uniform / uniform [0.75, 1.25])
      - gsd ± 0.10
      - coag_eps_mult in [0.25, 4.0] (log-uniform)
      - hx_pinch_shift_k in [-8, +8] K
      - cloud_fraction in [0.55, 0.90]
      - updraft in [0.18, 0.58] m/s, RH in [0.70, 0.90], bg_nd in [45, 125] cm^-3, wind in [5, 13] m/s
    Returns (P10, P50, P90) of `kw_per_gw_cooling`.
    """
    rng = random.Random(seed)
    # Build 80 distinct physics perturbations (tail, gsd, hx_pinch) × weather draws -> batched into C++17!
    # For full joint sampling, evaluate nozzle BoP on n_phys=200 draws and expand 5 weather draws each = 1000!
    n_phys = max(50, n_samples // 5)
    n_w_per_p = max(1, n_samples // n_phys)

    bins_l, mdot_l, hin_l, pnet_l, span_l, vel_l, exh_l, nnoz_l = [], [], [], [], [], [], [], []
    up_l, rh_l, bg_l, alb_l, cb_l, wnd_l, cf_l, loft_l, eps_l = [], [], [], [], [], [], [], [], []

    nom_env = MarineEnvironment(exhaust_lofting=ship.exhaust_lofting)
    for _ in range(n_phys):
        tm_p = rng.uniform(0.75, 1.25)
        gsd_s = rng.uniform(-0.10, 0.10)
        hx_s = rng.uniform(-8.0, 8.0)
        r_p = evaluate_architecture(
            res.architecture, res.params, ship, nom_env,
            tail_mult_perturb=tm_p, gsd_shift=gsd_s, hx_pinch_shift_k=hx_s,
        )
        b_list = list(r_p.emitted_bins)
        for _ in range(n_w_per_p):
            bins_l.append(b_list)
            mdot_l.append(r_p.m_dot_water_kg_s)
            hin_l.append(r_p.spray_enthalpy_kj_kg)
            pnet_l.append(r_p.p_total_kw)
            span_l.append(r_p.plume_span_m2)
            vel_l.append(r_p.exit_velocity_ms)
            exh_l.append(r_p.exhaust_heat_remaining_kw)
            nnoz_l.append(r_p.n_nozzles)
            up_l.append(rng.uniform(0.18, 0.58))
            rh_l.append(rng.uniform(0.70, 0.90))
            bg_l.append(rng.uniform(45.0, 125.0))
            alb_l.append(rng.uniform(0.38, 0.52))
            cb_l.append(rng.uniform(420.0, 620.0))
            wnd_l.append(rng.uniform(5.0, 13.0))
            cf_l.append(rng.uniform(0.55, 0.90))
            loft_l.append(1 if (ship.exhaust_lofting and ship.engine_type != "none") else 0)
            eps_l.append(math.exp(rng.uniform(math.log(0.25), math.log(4.0))))

    kw_vals, _ = evaluate_mc_batch_native(
        bins_l, mdot_l, hin_l, pnet_l, span_l, vel_l, exh_l, nnoz_l,
        up_l, rh_l, bg_l, alb_l, cb_l, wnd_l, cf_l, loft_l, eps_l,
    )
    kw_vals.sort()
    n = len(kw_vals)
    return kw_vals[int(0.10 * n)], kw_vals[int(0.50 * n)], kw_vals[int(0.90 * n)]


def _opt_worker(args: Tuple[str, str, int, int, int]) -> Tuple[str, ArchOptResult]:
    sk, arch, pop_size, generations, seed = args
    ship = SHIP_SCENARIOS[sk]
    return sk, optimize_architecture(arch, ship, pop_size=pop_size, generations=generations, seed=seed)


def run_global_benchmark(
    scenarios: List[str] | None = None,
    pop_size: int = 34,
    generations: int = 48,
    seed: int = 42,
    mc_samples: int = 1000,
) -> Dict[str, List[ArchOptResult]]:
    """Optimize all 9 architectures across all ship scenarios in parallel + run MC sensitivity on top winners."""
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
        out[sk].sort(key=lambda r: (0 if r.feasible else 1, r.robust_obj_kw_per_gw))
        # Run 1,000-sample C++17 OpenMP Monte Carlo uncertainty test on top 4 feasible designs per ship
        ship = SHIP_SCENARIOS[sk]
        enriched: List[ArchOptResult] = []
        mc_count = 0
        for r in out[sk]:
            if r.feasible and mc_count < 4:
                p10, p50, p90 = run_monte_carlo_sensitivity(r.best_result, ship, n_samples=mc_samples)
                enriched.append(
                    ArchOptResult(
                        architecture=r.architecture,
                        ship_name=r.ship_name,
                        feasible=r.feasible,
                        best_result=r.best_result,
                        evaluations=r.evaluations,
                        robust_obj_kw_per_gw=r.robust_obj_kw_per_gw,
                        robust_mean_kw_per_gw=r.robust_mean_kw_per_gw,
                        robust_worst_kw_per_gw=r.robust_worst_kw_per_gw,
                        mc_p10_kw_per_gw=p10,
                        mc_p50_kw_per_gw=p50,
                        mc_p90_kw_per_gw=p90,
                    )
                )
                mc_count += 1
            else:
                enriched.append(r)
        out[sk] = enriched
    return out


if __name__ == "__main__":
    print(f"MCB Global Optimizer | Native C++17 OpenMP Kernel Active: {has_native_kernel()}")
    summary = run_global_benchmark()
    for sk, items in summary.items():
        ship = SHIP_SCENARIOS[sk]
        print(f"\n================ {ship.name} (clog≤{ship.max_clog_risk}, comp≤{ship.max_complexity}, deck≤{ship.max_deck_m2}m²) ================")
        t1 = [r for r in items if r.best_result.mfg_tier == "cnc_dmls_cots"]
        t2 = [r for r in items if r.best_result.mfg_tier != "cnc_dmls_cots"]
        print("  --- TIER 1: Shop-Buildable CNC / 3D-Printed Metal + COTS ---")
        for r in t1:
            d = r.best_result
            c = d.cloud
            tag = "FEAS" if r.feasible else "INFEAS"
            mc_str = f"MC[P10={r.mc_p10_kw_per_gw:4.1f}, P50={r.mc_p50_kw_per_gw:4.1f}, P90={r.mc_p90_kw_per_gw:4.1f}]" if r.mc_p50_kw_per_gw > 0 else ""
            print(
                f"  [{tag:6s}] {r.architecture:25s} | rob={r.robust_obj_kw_per_gw:6.2f} kW/GW (nom {c.kw_per_gw_cooling:5.2f}, COP {c.climate_leverage_cop:7.0f}x) "
                f"| {d.p_total_kw:6.1f} kW ({c.kw_per_1e15_activated:5.1f} kW/1e15act) "
                f"| Q={d.q_water_l_min:5.1f}L/m dry={d.d_dry_cmd_nm:4.1f}nm GSD={d.gsd:.2f} orif={d.min_orifice_um:5.1f}um N={d.n_nozzles:<5d} "
                f"| clog={d.clog_risk:.1f} comp={d.complexity:.1f} area={d.footprint_m2:4.1f}m² {mc_str} | {d.regime}"
            )
        print("  --- TIER 2: Exotic / Precision Micro-Array / Cleanroom MEMS Benchmarks ---")
        for r in t2:
            d = r.best_result
            c = d.cloud
            tag = "FEAS" if r.feasible else "INFEAS"
            print(
                f"  [{tag:6s}] {r.architecture:25s} ({d.mfg_tier:14s}) | rob={r.robust_obj_kw_per_gw:6.2f} kW/GW (nom {c.kw_per_gw_cooling:5.2f}) "
                f"| {d.p_total_kw:6.1f} kW | Q={d.q_water_l_min:5.1f}L/m dry={d.d_dry_cmd_nm:4.1f}nm GSD={d.gsd:.2f} orif={d.min_orifice_um:5.1f}um N={d.n_nozzles:<8d} "
                f"| clog={d.clog_risk:.1f} comp={d.complexity:.1f} area={d.footprint_m2:4.1f}m² | {d.regime}"
            )
