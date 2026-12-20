"""Weather-robust global mixed-integer optimizer & 10,000-sample CUDA GPU Monte Carlo suite for MCB.

Iteration 3 (Post-Round-2 Critic Audit):
- Optimizes all 9 MCB architectures (6 Tier 1 CNC/DMLS/COTS metal + 3 Tier 2 exotic/cleanroom benchmarks).
- Explicitly enumerates discrete binary hardware choices (`nf_stages`, `use_heat_pump`,
  `use_steam`, `use_cyclone_cut`, `softened`) so Differential Evolution never stalls on jumps.
- Optimizes a **5-point marine stratocumulus weather-robust objective** (`0.75 * mean + 0.25 * worst`
  of `kw_per_gw_cooling` across updraft, RH, background N_d, wind, and cloud fraction).
- Runs a **10,000-sample INDEPENDENT JOINT NVIDIA CUDA GPU (40-bin) Monte Carlo** epistemic +
  weather uncertainty sweep on the top feasible Tier 1 winners + Tier 2 benchmarks per ship scenario:
    * d_wet calibration uncertainty (±15% anchored; ±22-25% unvalidated hybrids)
    * coarse_tail_vol ±25%, GSD ±0.10, compressor/pump efficiency ±6%, HX pinch ±8 K
    * coagulation turbulence 0.25x-4x (log-uniform), updraft, RH, bg N_d, albedo, cloud base, wind, cloud fraction
  reporting P10 / P50 / P90 / P95 of `kw_per_gw_cooling`, P50 of `kw_per_1e15_activated`,
  and Monte Carlo constraint feasibility rate (%).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

from .cloud import MarineEnvironment
from .nozzle_sim import (
    ARCH_DWET_UNCERTAINTY,
    PRIMARY_REGIME_KEYS,
    SHIP_SCENARIOS,
    NozzleDesignResult,
    ShipScenario,
    evaluate_architecture,
)
from .parcel_cloud import evaluate_mc_batch_native, has_native_kernel, native_backend

TIER1_ARCHS = frozenset({
    "flash_delaval",
    "hot_ro_flash",
    "steam_ejector_flash",
    "hybrid_flash_effervescent",
    "preheated_flow_blurring",
    "warm_effervescent",
})

# Continuous parameter bounds per architecture
ARCH_BOUNDS: Dict[str, List[Tuple[str, float, float]]] = {
    "flash_delaval": [
        ("temp_c", 135.0, 345.0),
        ("throat_um", 220.0, 550.0),
        ("area_ratio", 2.0, 22.0),
        ("div_half_angle_deg", 5.0, 18.0),
        ("p_over_psat", 1.15, 1.55),
        ("us_j_per_l", 0.0, 350.0),
    ],
    "hot_ro_flash": [
        ("ro_temp_c", 170.0, 345.0),
        ("blend_ratio", 1.0, 10.5),
        ("throat_um", 220.0, 550.0),
        ("area_ratio", 2.0, 22.0),
        ("mix_l_over_d", 2.0, 12.0),
        ("us_j_per_l", 0.0, 350.0),
    ],
    "steam_ejector_flash": [
        ("p_steam_mpa", 0.55, 1.80),
        ("glr_steam", 0.20, 1.30),
        ("water_temp_c", 65.0, 195.0),
        ("throat_um", 220.0, 950.0),
    ],
    "hybrid_flash_effervescent": [
        ("temp_c", 115.0, 258.0),
        ("p_over_psat", 1.15, 1.55),
        ("glr", 0.03, 0.30),
        ("throat_um", 220.0, 550.0),
        ("area_ratio", 2.0, 18.0),
    ],
    "preheated_flow_blurring": [
        ("d_orifice_um", 600.0, 1000.0),  # H = 0.25*D >= 150 um for rugged Tier 1 CNC/DMLS!
        ("dp_gas_mpa", 0.35, 4.80),
        ("glr", 0.22, 1.45),
        ("temp_c", 20.0, 195.0),
    ],
    "warm_effervescent": [
        ("air_p_mpa", 1.5, 22.0),
        ("glr", 0.20, 1.45),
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
    "flash_delaval": [
        {"nf_stages": 1.0, "use_heat_pump": 0.0},
        {"nf_stages": 2.0, "use_heat_pump": 0.0},
        {"nf_stages": 1.0, "use_heat_pump": 1.0},
        {"nf_stages": 2.0, "use_heat_pump": 1.0},
    ],
    "hot_ro_flash": [{}],
    "steam_ejector_flash": [{"softened": 0.0}, {"softened": 1.0}],
    "hybrid_flash_effervescent": [
        {"nf_stages": 1.0, "use_heat_pump": 0.0},
        {"nf_stages": 2.0, "use_heat_pump": 0.0},
        {"nf_stages": 1.0, "use_heat_pump": 1.0},
        {"nf_stages": 2.0, "use_heat_pump": 1.0},
    ],
    "preheated_flow_blurring": [
        {"use_steam": 0.0, "softened": 0.0, "use_heat_pump": 0.0},
        {"use_steam": 0.0, "softened": 1.0, "use_heat_pump": 0.0},
        {"use_steam": 0.0, "softened": 1.0, "use_heat_pump": 1.0},
        {"use_steam": 1.0, "softened": 1.0, "use_heat_pump": 0.0},
    ],
    "warm_effervescent": [
        {"softened": 0.0, "use_cyclone_cut": 0.0, "use_heat_pump": 0.0},
        {"softened": 1.0, "use_cyclone_cut": 0.0, "use_heat_pump": 0.0},
        {"softened": 1.0, "use_cyclone_cut": 1.0, "use_heat_pump": 0.0},
        {"softened": 1.0, "use_cyclone_cut": 0.0, "use_heat_pump": 1.0},
        {"softened": 1.0, "use_cyclone_cut": 1.0, "use_heat_pump": 1.0},
    ],
    "flow_focusing": [{}],
    "cots_membrane_rayleigh": [{}],
    "crossflow_rayleigh": [{}],
}

# 5-point marine stratocumulus quadrature: (updraft_ms, rh, bg_nd_cm3, mbl_wind_ms, cloud_fraction)
WEATHER_QUADRATURE: Tuple[Tuple[float, float, float, float, float], ...] = (
    (0.35, 0.80, 80.0, 8.0, 0.75),   # Nominal stratocumulus
    (0.18, 0.74, 110.0, 6.0, 0.65),  # Weak updraft, polluted, dry air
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
    adverse_feasible: bool
    best_result: NozzleDesignResult
    evaluations: int
    robust_obj_kw_per_gw: float
    robust_mean_kw_per_gw: float
    robust_worst_kw_per_gw: float
    mc_samples: int = 0
    mc_p10_kw_per_gw: float = 0.0
    mc_p50_kw_per_gw: float = 0.0
    mc_p90_kw_per_gw: float = 0.0
    mc_p95_kw_per_gw: float = 0.0
    mc_p50_kw_per_1e15_act: float = 0.0
    mc_feas_pct: float = 0.0


def _vec_to_dict(arch: str, vec: List[float], fixed: Dict[str, float]) -> Dict[str, float]:
    bounds = ARCH_BOUNDS[arch]
    d = dict(fixed)
    for i, (k, _, _) in enumerate(bounds):
        d[k] = vec[i]
    return d


def _is_feasible(r: NozzleDesignResult, ship: ShipScenario, enforce_tier1: bool = True) -> bool:
    tier_ok = (r.mfg_tier == "cnc_dmls_cots") if (enforce_tier1 and r.architecture in TIER1_ARCHS) else True
    return (
        tier_ok
        and r.clog_risk <= ship.max_clog_risk + 1e-6
        and r.complexity <= ship.max_complexity + 1e-6
        and r.footprint_m2 <= ship.max_deck_m2 + 1e-6
        and r.stability_penalty <= 1e-6
    )


def _constraint_violation(r: NozzleDesignResult, ship: ShipScenario, enforce_tier1: bool = True) -> float:
    tier_viol = 0.0
    if enforce_tier1 and r.architecture in TIER1_ARCHS and r.mfg_tier != "cnc_dmls_cots":
        tier_viol = 4.0 + max(0.0, (r.n_nozzles - 3000) / 1000.0) + max(0.0, (150.0 - r.min_orifice_um) / 25.0)
    return (
        max(0.0, r.clog_risk - ship.max_clog_risk) * 4.0
        + max(0.0, r.complexity - ship.max_complexity) * 4.0
        + max(0.0, r.footprint_m2 - ship.max_deck_m2) * 0.25
        + r.stability_penalty * 5.0
        + tier_viol
    )


def _eval_weather_robust(
    arch: str,
    params: Dict[str, float],
    ship: ShipScenario,
) -> Tuple[float, bool, bool, NozzleDesignResult, float, float]:
    """Evaluate design across 5-point weather quadrature + chance-constrained adverse epistemic corner."""
    w0, rh0, bg0, wnd0, cf0 = WEATHER_QUADRATURE[0]
    env0 = MarineEnvironment(
        updraft_ms=w0, relative_humidity=rh0, bg_nd_cm3=bg0, mbl_wind_ms=wnd0, exhaust_lofting=ship.exhaust_lofting
    )
    res0 = evaluate_architecture(arch, params, ship, env0, cloud_fraction=cf0)
    viol0 = _constraint_violation(res0, ship, enforce_tier1=True)
    feas0 = _is_feasible(res0, ship, enforce_tier1=True)

    if not feas0:
        base = res0.cloud.kw_per_gw_cooling
        return base + 1.0e5 + 5.0e4 * viol0, False, False, res0, base, base

    # Always compute true 5-point weather quadrature whenever nominal point is feasible
    # (Critic Round 4 #3 Fix: never return single-point nominal `base` as `robust_obj`!)
    vals = [res0.cloud.kw_per_gw_cooling]
    for w, rh, bg, wnd, cf in WEATHER_QUADRATURE[1:]:
        e = MarineEnvironment(
            updraft_ms=w, relative_humidity=rh, bg_nd_cm3=bg, mbl_wind_ms=wnd, exhaust_lofting=ship.exhaust_lofting
        )
        r = evaluate_architecture(arch, params, ship, e, cloud_fraction=cf)
        vals.append(r.cloud.kw_per_gw_cooling)

    mean_v = sum(vals) / len(vals)
    worst_v = max(vals)
    rob_val = 0.75 * mean_v + 0.25 * worst_v

    # Chance-constrained adverse epistemic corner (~85-95% MC feasibility guarantee; Critic Round 3 & 4):
    dw_unc = ARCH_DWET_UNCERTAINTY.get(arch, 0.20)
    res_adv = evaluate_architecture(
        arch, params, ship, env0, cloud_fraction=cf0,
        d_wet_mult=1.0 + 0.65 * dw_unc,
        tail_mult_perturb=1.15,
        eta_mech_mult=0.96,
        hx_pinch_shift_k=5.0,
        clog_shift=0.25,
        comp_shift=0.12,
        skip_cloud=True,
    )
    viol_adv = _constraint_violation(res_adv, ship, enforce_tier1=True)
    if viol_adv > 1e-6:
        return rob_val + 2.0e4 + 1.5e4 * viol_adv, True, False, res0, mean_v, worst_v

    return rob_val, True, True, res0, mean_v, worst_v


def optimize_architecture(
    architecture: str,
    ship: ShipScenario,
    pop_size: int = 56,
    generations: int = 68,
    seed: int = 42,
) -> ArchOptResult:
    """Explicitly enumerate discrete modes and run DE + coordinate polish per mode."""
    bounds = ARCH_BOUNDS[architecture]
    dim = len(bounds)
    modes = ARCH_DISCRETE_MODES[architecture]
    active_modes = [
        m for m in modes
        if not (m.get("use_heat_pump", 0.0) >= 0.5 and ship.engine_type != "none")
        and not (m.get("use_steam", 0.0) >= 0.5 and ship.engine_type == "none")
    ]
    if not active_modes:
        active_modes = modes

    total_evals = 0
    global_best: Tuple[float, bool, bool, NozzleDesignResult, float, float] | None = None

    for m_idx, fixed in enumerate(active_modes):
        rng = random.Random(seed + m_idx * 131)
        pop_n = max(48, pop_size)
        gens = max(58, generations - (6 if len(active_modes) > 2 else 0))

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
    obj, feas, adv_feas, res0, mean_v, worst_v = global_best
    clean_rob = (0.75 * mean_v + 0.25 * worst_v) if feas else res0.cloud.kw_per_gw_cooling
    return ArchOptResult(
        architecture=architecture,
        ship_name=ship.name,
        feasible=feas,
        adverse_feasible=adv_feas,
        best_result=res0,
        evaluations=total_evals,
        robust_obj_kw_per_gw=clean_rob,
        robust_mean_kw_per_gw=mean_v,
        robust_worst_kw_per_gw=worst_v,
    )


def run_monte_carlo_sensitivity(
    res: NozzleDesignResult,
    ship: ShipScenario,
    n_samples: int = 10000,
    seed: int = 2026,
) -> Tuple[float, float, float, float, float, float]:
    """Run N-sample INDEPENDENT JOINT epistemic + weather Monte Carlo on NVIDIA CUDA GPU (40-bin).

    Every single sample independently draws ALL epistemic and weather variables:
      - d_wet_mult: ±15% (Harrison/Medcraft anchored) or ±22-25% (unvalidated hybrids)
      - coarse_tail_vol: ±25%
      - gsd_shift: ±0.10
      - eta_mech_mult: ±6% (compressor & pump efficiency)
      - hx_pinch_shift_k: ±8 K
      - coag_eps_mult: log-uniform [0.25, 4.0]
      - weather: updraft [0.18, 0.58] m/s, RH [0.70, 0.90], bg_nd [45, 125] cm^-3,
                 base_albedo [0.38, 0.52], cloud_base [420, 620] m, wind [5, 13] m/s,
                 cloud_fraction [0.55, 0.90].
    Returns (P10, P50, P90, P95 of kw_per_gw_cooling, P50 of kw_per_1e15_act, mc_feas_pct).
    """
    rng = random.Random(seed)
    dw_unc = ARCH_DWET_UNCERTAINTY.get(res.architecture, 0.22)

    bins_l, mdot_l, hin_l, pnet_l, span_l, vel_l, exh_l, nnoz_l, jetd_l = [], [], [], [], [], [], [], [], []
    up_l, rh_l, bg_l, alb_l, cb_l, wnd_l, cf_l, loft_l, eps_l = [], [], [], [], [], [], [], [], []

    nom_env = MarineEnvironment(exhaust_lofting=ship.exhaust_lofting)
    feas_hits = 0
    loft_flag = 1 if (ship.exhaust_lofting and ship.engine_type != "none") else 0

    for _ in range(n_samples):
        dw_p = rng.uniform(1.0 - dw_unc, 1.0 + dw_unc)
        tm_p = rng.uniform(0.75, 1.25)
        gsd_s = rng.uniform(-0.10, 0.10)
        eta_p = rng.uniform(0.94, 1.06)
        hx_s = rng.uniform(-8.0, 8.0)
        clog_s = rng.uniform(-0.35, 0.35)
        comp_s = rng.uniform(-0.15, 0.15)

        r_p = evaluate_architecture(
            res.architecture, res.params, ship, nom_env,
            d_wet_mult=dw_p, tail_mult_perturb=tm_p, gsd_shift=gsd_s,
            eta_mech_mult=eta_p, hx_pinch_shift_k=hx_s, clog_shift=clog_s, comp_shift=comp_s, skip_cloud=True,
        )
        if _is_feasible(r_p, ship, enforce_tier1=True):
            feas_hits += 1

        bins_l.append(list(r_p.emitted_bins))
        mdot_l.append(r_p.m_dot_plume_kg_s)
        hin_l.append(r_p.spray_enthalpy_kj_kg)
        pnet_l.append(r_p.p_total_kw)
        span_l.append(r_p.plume_span_m2)
        vel_l.append(r_p.exit_velocity_ms)
        exh_l.append(r_p.exhaust_heat_remaining_kw)
        nnoz_l.append(r_p.n_nozzles)
        jetd_l.append(r_p.jet_diam_m)

        up_l.append(rng.uniform(0.18, 0.58))
        rh_l.append(rng.uniform(0.70, 0.90))
        bg_l.append(rng.uniform(45.0, 125.0))
        alb_l.append(rng.uniform(0.38, 0.52))
        cb_l.append(rng.uniform(420.0, 620.0))
        wnd_l.append(rng.uniform(5.0, 13.0))
        cf_l.append(rng.uniform(0.55, 0.90))
        loft_l.append(loft_flag)
        eps_l.append(math.exp(rng.uniform(math.log(0.25), math.log(4.0))))

    kw_vals, _, act_vals = evaluate_mc_batch_native(
        bins_l, mdot_l, hin_l, pnet_l, span_l, vel_l, exh_l, nnoz_l, jetd_l,
        up_l, rh_l, bg_l, alb_l, cb_l, wnd_l, cf_l, loft_l, eps_l,
    )
    kw_vals.sort()
    act_vals.sort()
    n = len(kw_vals)
    feas_pct = 100.0 * feas_hits / max(1, n_samples)
    return (
        kw_vals[int(0.10 * n)],
        kw_vals[int(0.50 * n)],
        kw_vals[int(0.90 * n)],
        kw_vals[int(0.95 * n)],
        act_vals[int(0.50 * n)],
        feas_pct,
    )


def _opt_worker(args: Tuple[str, str, int, int, int]) -> Tuple[str, ArchOptResult]:
    sk, arch, pop_size, generations, seed = args
    ship = SHIP_SCENARIOS[sk]
    return sk, optimize_architecture(arch, ship, pop_size=pop_size, generations=generations, seed=seed)


def run_global_benchmark(
    scenarios: List[str] | None = None,
    pop_size: int = 56,
    generations: int = 68,
    seed: int = 42,
    mc_samples: int = 10000,
    mc_top_tier1: int = 6,
) -> Dict[str, List[ArchOptResult]]:
    """Optimize all 9 architectures across the 3 scale-invariant thermodynamic regimes + GPU 10k MC."""
    scen_keys = scenarios or list(PRIMARY_REGIME_KEYS)
    tasks = []
    for sk in scen_keys:
        for idx, arch in enumerate(ARCH_BOUNDS.keys()):
            tasks.append((sk, arch, pop_size, generations, seed + idx * 17))

    out: Dict[str, List[ArchOptResult]] = {sk: [] for sk in scen_keys}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for sk, res in pool.map(_opt_worker, tasks):
            out[sk].append(res)

    for sk in scen_keys:
        out[sk].sort(key=lambda r: (0 if r.adverse_feasible else (1 if r.feasible else 2), r.robust_obj_kw_per_gw))
        ship = SHIP_SCENARIOS[sk]
        enriched: List[ArchOptResult] = []
        t1_mc_done = 0
        for r in out[sk]:
            is_t1 = r.best_result.mfg_tier == "cnc_dmls_cots"
            run_mc = (is_t1 and r.feasible and t1_mc_done < mc_top_tier1) or (not is_t1 and r.architecture == "crossflow_rayleigh")
            if run_mc and mc_samples > 0:
                p10, p50, p90, p95, act50, feas_pct = run_monte_carlo_sensitivity(
                    r.best_result, ship, n_samples=mc_samples, seed=seed + 1000
                )
                enriched.append(
                    ArchOptResult(
                        architecture=r.architecture,
                        ship_name=r.ship_name,
                        feasible=r.feasible,
                        adverse_feasible=r.adverse_feasible,
                        best_result=r.best_result,
                        evaluations=r.evaluations,
                        robust_obj_kw_per_gw=r.robust_obj_kw_per_gw,
                        robust_mean_kw_per_gw=r.robust_mean_kw_per_gw,
                        robust_worst_kw_per_gw=r.robust_worst_kw_per_gw,
                        mc_samples=mc_samples,
                        mc_p10_kw_per_gw=p10,
                        mc_p50_kw_per_gw=p50,
                        mc_p90_kw_per_gw=p90,
                        mc_p95_kw_per_gw=p95,
                        mc_p50_kw_per_1e15_act=act50,
                        mc_feas_pct=feas_pct,
                    )
                )
                if is_t1:
                    t1_mc_done += 1
            else:
                enriched.append(r)
        out[sk] = enriched
    return out


def export_benchmark_json(summary: Dict[str, List[ArchOptResult]], out_path: Path) -> None:
    """Serialize full optimization + 10k-sample GPU Monte Carlo benchmark to JSON."""
    payload: Dict[str, object] = {
        "backend": native_backend(),
        "scenarios": {},
    }
    scen_dict: Dict[str, object] = {}
    for sk, items in summary.items():
        scen_list = []
        for r in items:
            d = asdict(r)
            # Drop large 40-bin array from JSON summary to keep it concise
            d["best_result"].pop("emitted_bins", None)
            scen_list.append(d)
        scen_dict[sk] = scen_list
    payload["scenarios"] = scen_dict
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MCB Global Optimizer + 10k-sample CUDA GPU Monte Carlo")
    parser.add_argument("--mc-samples", type=int, default=10000, help="Independent joint Monte Carlo samples per design")
    parser.add_argument("--save-json", type=str, default="", help="Optional path to save full JSON benchmark report")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"MCB Global Optimizer (40-bin) | Native Backend: {native_backend()} (active={has_native_kernel()}) | MC samples={args.mc_samples}")
    summary = run_global_benchmark(mc_samples=args.mc_samples)
    elapsed = time.perf_counter() - t_start
    print(f"Completed full {len(summary)}-regime x 9-arch optimization + {args.mc_samples}-sample GPU MC in {elapsed:.1f} s")

    if args.save_json:
        export_benchmark_json(summary, Path(args.save_json))
        print(f"Saved JSON report to {args.save_json}")

    for sk, items in summary.items():
        ship = SHIP_SCENARIOS[sk]
        print(f"\n================ {ship.name} (clog≤{ship.max_clog_risk}, comp≤{ship.max_complexity}, deck≤{ship.max_deck_m2}m²) ================")
        t1 = [r for r in items if r.best_result.mfg_tier == "cnc_dmls_cots"]
        t2 = [r for r in items if r.best_result.mfg_tier != "cnc_dmls_cots"]
        print("  --- TIER 1: Shop-Buildable CNC / 3D-Printed Metal + COTS ---")
        for r in t1:
            d = r.best_result
            c = d.cloud
            tag = "ROBUST" if r.adverse_feasible else ("MARG" if r.feasible else "INFEAS")
            mc_str = (
                f"MC({r.mc_samples})[P10={r.mc_p10_kw_per_gw:5.1f}, P50={r.mc_p50_kw_per_gw:5.1f}, P90={r.mc_p90_kw_per_gw:5.1f}, P95={r.mc_p95_kw_per_gw:5.1f} | feas={r.mc_feas_pct:4.1f}%]"
                if r.mc_samples > 0 else ""
            )
            print(
                f"  [{tag:6s}] {r.architecture:25s} | rob={r.robust_obj_kw_per_gw:6.2f} kW/GW (nom {c.kw_per_gw_cooling:5.2f}, COP {c.climate_leverage_cop:7.0f}x) "
                f"| {d.p_total_kw:6.1f} kW ({c.kw_per_1e15_activated:6.1f} kW/1e15act) "
                f"| Q={d.q_water_l_min:5.1f}L/m dry={d.d_dry_cmd_nm:4.1f}nm GSD={d.gsd:.2f} orif={d.min_orifice_um:5.1f}um N={d.n_nozzles:<5d} "
                f"| clog={d.clog_risk:.1f} comp={d.complexity:.1f} area={d.footprint_m2:4.1f}m² {mc_str} | {d.regime}"
            )
        print("  --- TIER 2: Exotic / Track-Etched Membrane / Precision Micro-Array / Cleanroom MEMS Benchmarks ---")
        for r in t2:
            d = r.best_result
            c = d.cloud
            tag = "FEAS" if r.feasible else "INFEAS"
            mc_str = (
                f"MC({r.mc_samples})[P50={r.mc_p50_kw_per_gw:5.1f}, P90={r.mc_p90_kw_per_gw:5.1f}]"
                if r.mc_samples > 0 else ""
            )
            print(
                f"  [{tag:6s}] {r.architecture:25s} ({d.mfg_tier:21s}) | rob={r.robust_obj_kw_per_gw:6.2f} kW/GW (nom {c.kw_per_gw_cooling:5.2f}) "
                f"| {d.p_total_kw:6.1f} kW ({c.kw_per_1e15_activated:6.1f} kW/1e15act) | Q={d.q_water_l_min:5.1f}L/m dry={d.d_dry_cmd_nm:4.1f}nm GSD={d.gsd:.2f} orif={d.min_orifice_um:5.1f}um N={d.n_nozzles:<9d} "
                f"| clog={d.clog_risk:.1f} comp={d.complexity:.1f} area={d.footprint_m2:4.1f}m² {mc_str} | {d.regime}"
            )
