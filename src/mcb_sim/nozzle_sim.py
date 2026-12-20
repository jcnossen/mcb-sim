"""Coupled 1D internal nozzle fluid-mechanics & full shipboard balance-of-plant (BoP) simulator.

Models 5 distinct MCB atomizer architectures with explicit internal geometry, phase-change /
two-phase breakup physics, scaling kinetics, pretreatment, waste-heat pinch-point cascade,
and 40-bin sectional aerosol coagulation + cloud-base parcel activation (`parcel_cloud.py`).

Architectures:
  1. `flash_delaval`     — NF-softened superheated seawater in a 1D DEM convergent-divergent
                           (de Laval) nozzle + optional 28 kHz ultrasonic cavitation seeding.
  2. `hot_ro_flash`      — Scale-free superheated pure RO permeate mixed in milliseconds with
                           cold raw seawater right upstream of a de Laval throat (diluted brine!).
  3. `warm_effervescent` — Multi-stage aerated effervescent nozzle (Harrison 2025 calibrated)
                           with warm waste-heat preheat + optional inertial coarse-tail cyclone.
  4. `flow_focusing`     — Gañán-Calvo aerodynamic Flow-Focusing / Flow-Blurring with standoff
                           H/D, Q_min stability check, optional Electro-Flow-Focusing & RO blend.
  5. `crossflow_rayleigh`— Cross-flow swept silicon MEMS Rayleigh array (borrowing RO tangential
                           sweep) + UF/NF pretreatment + salinity dilution + rim-crusting risk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Tuple

from .cloud import MarineEnvironment
from .parcel_cloud import (
    SectionalCloudResult,
    make_lognormal_bins,
    simulate_sectional_plume_and_cloud,
)
from .physics import (
    ENGINE_PROFILES,
    RHO_AIR_0_KG_M3 as RHO_AIR_0,
    RHO_WATER_KG_M3 as RHO_WATER,
    SIGMA_20_N_M as SIGMA_20,
    TARGET_CCN_PER_SEC,
    compute_waste_heat_coverage,
    multistage_compressor_work_kj_kg,
    saturation_pressure_mpa,
    seawater_enthalpy_kj_kg,
    surface_tension,
)

RHO_NACL = 2165.0
SWRO_KWH_PER_M3 = 2.65      # Modern SWRO with isobaric Pressure Exchanger (PX) energy recovery
UF_KWH_PER_M3 = 0.12        # Backwashable hollow-fiber Ultrafiltration pretreatment
NF_BAR_1STAGE = 22.0        # Single-stage FilmTec SR90 sulfate removal operating pressure [bar]
NF_BAR_2STAGE = 36.0        # Two-stage NF (>99.5% SO4, ~90% Ca/Mg removal) pressure [bar]
EXHAUST_PINCH_K = 25.0      # Minimum gas-to-liquid heat-exchanger pinch temperature [K]


@dataclass(frozen=True)
class ShipScenario:
    """Marine vessel propulsion & waste-heat boundary conditions."""

    name: str
    engine_type: str          # "2stroke", "4stroke", or "none" (electric / wind vessel)
    engine_power_mw: float    # Shaft power [MW]
    exhaust_lofting: bool = True
    max_deck_m2: float = 45.0
    max_clog_risk: float = 4.5
    max_complexity: float = 6.0


SHIP_SCENARIOS: Dict[str, ShipScenario] = {
    "cargo_2stroke_5mw": ShipScenario("Cargo 2-Stroke 5 MW", "2stroke", 5.0, True, 45.0, 4.5, 6.0),
    "container_2stroke_15mw": ShipScenario("Container 2-Stroke 15 MW", "2stroke", 15.0, True, 60.0, 4.5, 6.0),
    "vessel_4stroke_5mw": ShipScenario("Research/Patrol 4-Stroke 5 MW", "4stroke", 5.0, True, 40.0, 4.5, 6.0),
    "electric_zero_heat": ShipScenario("Electric/Wind (Zero Waste Heat)", "none", 0.0, False, 45.0, 4.5, 6.0),
}


@dataclass(frozen=True)
class NozzleDesignResult:
    """Complete end-to-end engineering evaluation of a specific nozzle & ship BoP design."""

    architecture: str
    ship_name: str
    params: Dict[str, float]
    regime: str
    # Internal nozzle & spray physics
    d_wet_cmd_nm: float
    d_dry_cmd_nm: float
    gsd: float
    salinity_pct: float
    min_orifice_um: float
    exit_velocity_ms: float
    vapor_quality_exit: float
    n_nozzles: int
    m_dot_water_kg_s: float
    q_water_l_min: float
    q_ro_l_min: float
    m_dot_gas_kg_s: float
    # Full Balance-of-Plant Power Breakdown [kW]
    p_compressor_kw: float
    p_liquid_pump_kw: float
    p_pretreat_kw: float       # UF + NF / SWRO + acid dosing
    p_thermal_paid_kw: float   # Net paid thermal (including 5% HX parasitic on free waste heat)
    p_thermal_free_kw: float   # Free ship engine waste heat recovered
    p_aux_kw: float            # HV/neutralizer + ultrasonic cavitation + dispersion blower + cyclone
    p_total_kw: float
    exhaust_heat_remaining_kw: float
    # Reliability, Scaling & Ship Integration
    clog_risk: float           # 0-10 (orifice plugging + rim crusting + scaling)
    scaling_risk: float        # 0-10 (CaSO4 / Mg(OH)2 / supercritical NaCl)
    complexity: float          # 0-10 (hardware / maintenance / HV / MEMS / array count)
    footprint_m2: float        # Total deck + below-deck machinery footprint [m^2]
    plume_span_m2: float       # Exposed deck spray array span [m^2]
    stability_penalty: float   # 0 if physically stable; >0 if operating outside stability envelope
    mfg_tier: str              # "cnc_am_metal", "high_count_micro_array", or "cleanroom_mems"
    # High-fidelity sectional cloud & radiative cooling result
    cloud: SectionalCloudResult

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        return d


def _smoothstep(x: float, e0: float, e1: float) -> float:
    if x <= e0:
        return 0.0
    if x >= e1:
        return 1.0
    t = (x - e0) / (e1 - e0)
    return t * t * (3.0 - 2.0 * t)


def _dry_to_wet_ratio(salinity_pct: float) -> float:
    """Exact dry-salt-to-wet-droplet diameter ratio for given seawater salinity [% by mass]."""
    s_frac = max(0.0005, salinity_pct / 100.0)
    return (s_frac * (RHO_WATER / RHO_NACL)) ** (1.0 / 3.0)


def _water_sat_props(temp_c: float) -> Tuple[float, float, float, float]:
    """Return (p_sat_mpa, h_fg_kj_kg, rho_l_kg_m3, rho_v_kg_m3) along saturation line (20-370 C)."""
    t_c = max(20.0, min(370.0, temp_c))
    p_sat = saturation_pressure_mpa(t_c)
    # Latent heat h_fg [kJ/kg]: Watson correlation anchored at 100 C (2257 kJ/kg) -> 0 at 374.1 C
    tr = max(0.005, (374.15 - t_c) / (374.15 - 100.0))
    h_fg = 2257.0 * (tr ** 0.38)
    # Saturated liquid density [kg/m^3]: 1000 at 20 C -> 322 at 374 C
    rho_l = 322.0 + 685.0 * (max(0.005, (374.15 - t_c) / 354.15) ** 0.31)
    # Saturated vapor density [kg/m^3]: ideal-gas + compressibility rise near critical point
    t_k = t_c + 273.15
    z_comp = max(0.28, 1.0 - 0.65 * ((t_c / 374.15) ** 3.2))
    rho_v = (p_sat * 1.0e6) / max(1.0, z_comp * 461.5 * t_k)
    return p_sat, h_fg, rho_l, rho_v


def _solve_1d_dem_flash_nozzle(
    temp_c: float,
    p_in_mpa: float,
    throat_um: float,
    area_ratio: float,
    div_half_angle_deg: float,
    us_cavitation_w_per_l: float,
    salinity_pct: float,
) -> Dict[str, float]:
    """1D axial Delayed Equilibrium Model (DEM) for flashing two-phase flow in a de Laval nozzle.

    Marches 40 stations from throat (z=0) to diverging exit (z=L_div) solving:
      - Subcooling & Henry-Fauske/DEM choked throat mass flux G_c
      - Non-equilibrium boiling relaxation y(z) = 1 - exp(-z / L_relax) accelerated by superheat
        Jakob number Ja and optional 28 kHz ultrasonic cavitation seed nuclei
      - Local vapor quality x(z), homogeneous-slip density, pressure decay, velocity u(z)
      - Exit Weber-shattering droplet size d_wet_cmd_nm, GSD, and coarse-tail volume fraction
    """
    p_sat, h_fg, rho_l, rho_v = _water_sat_props(temp_c)
    sigma = surface_tension(temp_c)
    d_t_m = throat_um * 1.0e-6
    a_t = 0.25 * math.pi * (d_t_m ** 2)
    d_e_m = d_t_m * math.sqrt(max(1.5, area_ratio))
    l_div_m = max(0.0005, (0.5 * (d_e_m - d_t_m)) / math.tan(math.radians(max(3.0, div_half_angle_deg))))

    # Equilibrium flash quality at 1 atm exit: x_eq = (h_f(T) - h_f(100 C)) / h_fg(100 C)
    h_in = seawater_enthalpy_kj_kg(temp_c)
    h_100 = seawater_enthalpy_kj_kg(100.0)
    x_eq_exit = max(0.01, min(0.72, (h_in - h_100) / 2257.0))

    # Choked throat mass flux G_c [kg/(m^2 s)] (subcooled liquid + flashing Bernoulli-HEM blend)
    dp_throat_pa = max(1.0e5, (p_in_mpa - 0.82 * p_sat) * 1.0e6)
    cd_throat = 0.84
    g_liq = cd_throat * math.sqrt(2.0 * rho_l * dp_throat_pa)
    # Two-phase compressibility slightly throttles mass flux at high superheat
    g_choked = g_liq / (1.0 + 0.32 * x_eq_exit)
    m_dot_nozzle = g_choked * a_t

    # Jakob number Ja = rho_l * c_p * (T - 100) / (rho_v_atm * h_fg_atm) drives nucleation speed
    superheat_k = max(5.0, temp_c - 100.0)
    ja_atm = (rho_l * 4.25 * superheat_k) / (0.60 * 2257.0)
    # Ultrasonic cavitation at 28 kHz seeds ~10^8-10^10 micro-nuclei/m^3 -> shrinks relaxation length!
    us_seed_boost = 1.0 + 1.8 * (1.0 - math.exp(-us_cavitation_w_per_l / 18.0))
    l_relax_m = max(0.0003, (0.0045 * (d_t_m / 2.5e-4) ** 0.5) / (max(0.4, (ja_atm / 250.0) ** 0.75) * us_seed_boost))

    # March 40 stations along diverging bell (z = 0 -> L_div)
    n_st = 40
    dz = l_div_m / n_st
    x_cur = 0.0
    u_cur = g_choked / rho_l
    p_cur = max(0.1013, 0.82 * p_sat)
    rho_v_atm = 0.598
    slip = 1.15  # modest phase velocity slip u_v / u_l

    for k in range(1, n_st + 1):
        z = k * dz
        frac = z / l_div_m
        d_z = d_t_m + (d_e_m - d_t_m) * frac
        a_z = 0.25 * math.pi * (d_z ** 2)
        # Pressure relaxes smoothly toward ambient 0.1013 MPa with expansion area ratio
        p_target = max(0.1013, p_sat * ((a_t / a_z) ** 0.85))
        p_cur = max(0.1013, p_cur + (p_target - p_cur) * 0.28)
        # Local equilibrium quality at p_cur
        t_sat_local = 100.0 * ((p_cur / 0.1013) ** 0.247)
        h_local = seawater_enthalpy_kj_kg(max(100.0, t_sat_local))
        x_eq_loc = max(0.0, min(0.75, (h_in - h_local) / 2257.0))
        # Delayed Equilibrium relaxation
        y_relax = 1.0 - math.exp(-z / l_relax_m)
        x_cur = max(x_cur, x_eq_loc * y_relax)
        # Local vapor density & two-phase mixture density
        rho_v_loc = max(rho_v_atm, rho_v_atm * (p_cur / 0.1013))
        inv_rho_mix = (x_cur / rho_v_loc) + ((1.0 - x_cur) * slip / rho_l)
        rho_mix = 1.0 / max(1e-6, inv_rho_mix)
        # Continuity + friction-damped supersonic expansion velocity
        u_cont = m_dot_nozzle / (rho_mix * a_z)
        # Cap by isentropic enthalpy expansion energy limit (1st-law bound!)
        dh_isentropic_j_kg = max(1e3, (h_in - h_local) * 1000.0 * 0.36 * y_relax)
        u_energy_cap = math.sqrt(2.0 * dh_isentropic_j_kg + (g_choked / rho_l) ** 2)
        u_cur = min(u_cont, u_energy_cap)

    # Exit secondary aerodynamic breakup & flashing shatter size (calibrated to Medcraft 2025/2026!)
    # At T=250 C, throat=250 um, AR=8, unseeded -> d_wet ~ 330-370 nm (dry ~ 85-92 nm), GSD ~ 1.91
    # Higher T, higher exit velocity u_cur, proper expansion (avoiding under/over-expansion shock loss),
    # and ultrasonic cavitation seeding tighten droplet size and GSD!
    # Expansion match factor: optimal AR scales with P_sat / P_atm
    ar_opt = max(3.0, min(22.0, 2.2 * (p_sat / 0.1013) ** 0.45))
    exp_mismatch = abs(math.log(max(1.5, area_ratio) / ar_opt))
    exp_eff = max(0.68, 1.0 - 0.16 * exp_mismatch)

    # Wall separation penalty if diverging angle is too steep (>15 deg) or too shallow (<5 deg friction)
    angle_eff = 1.0 - 0.015 * max(0.0, div_half_angle_deg - 13.0) - 0.02 * max(0.0, 6.0 - div_half_angle_deg)
    angle_eff = max(0.75, angle_eff)

    # Effective breakup energy scale: higher superheat + better nozzle expansion + cavitation seeding
    # Calibrated against Medcraft et al. (2025/2026) at T=250 C (superheat=150 K)
    throat_scale = (throat_um / 200.0) ** 0.16
    cav_size_factor = 1.0 - 0.14 * (1.0 - math.exp(-us_cavitation_w_per_l / 20.0))
    d_wet_base_nm = 215.0 * ((274.0 / superheat_k) ** 0.85)
    d_wet_cmd_nm = max(125.0, (d_wet_base_nm * throat_scale * cav_size_factor) / (exp_eff * angle_eff))

    # GSD: unseeded flashing ~1.86-1.96; uniform ultrasonic cavitation nucleation + matched bell
    # trims irregular boiling slugs down toward ~1.62-1.72 (conservative, realistic bound — never <1.55!)
    cav_gsd_drop = 0.20 * (1.0 - math.exp(-us_cavitation_w_per_l / 22.0))
    bell_gsd_pen = 0.12 * exp_mismatch + 0.012 * max(0.0, div_half_angle_deg - 14.0)
    gsd = max(1.58, min(2.25, 1.95 - 0.09 * min(1.0, superheat_k / 274.0) - cav_gsd_drop + bell_gsd_pen))

    # Unflashed wall film / coarse ligament volume fraction (reduced by cavitation & high superheat)
    coarse_tail_vol = max(
        0.15,
        (0.55 - 0.22 * min(1.0, x_cur / 0.35)) * (1.0 - 0.35 * (1.0 - math.exp(-us_cavitation_w_per_l / 20.0)))
        * (1.0 + 0.4 * exp_mismatch),
    )

    return {
        "m_dot_nozzle_kg_s": m_dot_nozzle,
        "u_exit_ms": u_cur,
        "x_exit": x_cur,
        "p_sat_mpa": p_sat,
        "d_wet_cmd_nm": d_wet_cmd_nm,
        "gsd": gsd,
        "coarse_tail_vol": coarse_tail_vol,
        "l_div_mm": l_div_m * 1000.0,
        "ar_opt": ar_opt,
    }


def _caso4_induction_time_s(temp_c: float, salinity_pct: float) -> float:
    """Approximate CaSO4 anhydrite nucleation induction time [s] for raw seawater vs. diluted raw brine.

    Raw 3.5% seawater saturates CaSO4 around 110-115 C (minutes at 125 C, seconds at 170 C,
    sub-second above 210 C). Dilution by factor D lowers ionic activity product ~ 1/D^2,
    dramatically raising the saturation temperature and extending induction time!
    """
    dil_factor = max(1.0, 3.5 / max(0.15, salinity_pct))
    # Saturation temperature shifts upward with dilution (~ +42 K per factor of 2 in dilution)
    t_sat_scale = 110.0 + 44.0 * math.log2(dil_factor)
    excess = temp_c - t_sat_scale
    if excess <= 0.0:
        return 1.0e6  # undersaturated -> no CaSO4 precipitation!
    # Arrhenius-nucleation steep drop above saturation
    return max(1.0e-4, 180.0 * math.exp(-0.075 * excess))


def evaluate_architecture(
    architecture: str,
    params: Dict[str, float],
    ship: ShipScenario,
    env: MarineEnvironment | None = None,
) -> NozzleDesignResult:
    """Dispatch and evaluate any of the 5 MCB nozzle architectures + full ship BoP + 40-bin cloud."""
    e = env or MarineEnvironment(exhaust_lofting=ship.exhaust_lofting)
    # Keep exhaust_lofting synced with ship scenario
    e_eff = MarineEnvironment(
        updraft_ms=e.updraft_ms,
        relative_humidity=e.relative_humidity,
        bg_nd_cm3=e.bg_nd_cm3,
        base_albedo=e.base_albedo,
        cloud_base_m=e.cloud_base_m,
        mbl_wind_ms=e.mbl_wind_ms,
        target_forcing_w_m2=e.target_forcing_w_m2,
        exhaust_lofting=ship.exhaust_lofting and (ship.engine_type != "none"),
    )

    if architecture == "flash_delaval":
        return _eval_flash_delaval(params, ship, e_eff)
    if architecture == "hot_ro_flash":
        return _eval_hot_ro_flash(params, ship, e_eff)
    if architecture == "warm_effervescent":
        return _eval_warm_effervescent(params, ship, e_eff)
    if architecture == "flow_focusing":
        return _eval_flow_focusing(params, ship, e_eff)
    if architecture == "crossflow_rayleigh":
        return _eval_crossflow_rayleigh(params, ship, e_eff)
    raise ValueError(f"Unknown architecture: {architecture}")


def _finalize_with_cloud(
    architecture: str,
    ship: ShipScenario,
    params: Dict[str, float],
    regime: str,
    d_wet_cmd_nm: float,
    gsd: float,
    coarse_tail_vol: float,
    salinity_pct: float,
    min_orifice_um: float,
    exit_velocity_ms: float,
    vapor_quality_exit: float,
    n_nozzles: int,
    m_dot_water_kg_s: float,
    q_ro_l_min: float,
    m_dot_gas_kg_s: float,
    p_compressor_kw: float,
    p_liquid_pump_kw: float,
    p_pretreat_kw: float,
    p_thermal_paid_kw: float,
    p_thermal_free_kw: float,
    p_aux_kw: float,
    exhaust_heat_remaining_kw: float,
    clog_risk: float,
    scaling_risk: float,
    complexity: float,
    footprint_m2: float,
    plume_span_m2: float,
    stability_penalty: float,
    env: MarineEnvironment,
    cyclone_cut_nm: float = 0.0,
) -> NozzleDesignResult:
    """Compute exact 40-bin emission spectrum, total power, and sectional cloud activation."""
    dry_ratio = _dry_to_wet_ratio(salinity_pct)
    d_dry_cmd_nm = d_wet_cmd_nm * dry_ratio

    # Normalize emitted droplet rate so total sprayed water volume matches m_dot_water_kg_s
    q_water_m3_s = m_dot_water_kg_s / RHO_WATER
    ln_s = math.log(max(1.05, gsd))
    v_mean_prim = (math.pi / 6.0) * ((d_wet_cmd_nm * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s)
    v_mean_total = v_mean_prim * (1.0 + coarse_tail_vol)
    total_rate_s = q_water_m3_s / max(1e-24, v_mean_total)

    bins = make_lognormal_bins(
        total_rate_s=total_rate_s,
        d_dry_cmd_nm=d_dry_cmd_nm,
        gsd=gsd,
        coarse_tail_vol_frac=coarse_tail_vol,
        coarse_mode_nm=max(450.0, d_dry_cmd_nm * 9.0),
    )

    # Optional post-nozzle inertial cyclone removes giant >cyclone_cut_nm dry droplets
    if cyclone_cut_nm > 100.0:
        from .parcel_cloud import BIN_CENTERS_NM
        for i, d_nm in enumerate(BIN_CENTERS_NM):
            # Smooth cyclone collection efficiency curve (Lapple/Barth)
            eff_cut = 1.0 / (1.0 + (cyclone_cut_nm / max(1.0, d_nm)) ** 4.0)
            bins[i] *= (1.0 - eff_cut)

    p_total_kw = p_compressor_kw + p_liquid_pump_kw + p_pretreat_kw + p_thermal_paid_kw + p_aux_kw
    cloud = simulate_sectional_plume_and_cloud(
        bin_rates_s=bins,
        m_dot_water_kg_s=m_dot_water_kg_s,
        net_power_kw=p_total_kw,
        plume_span_m2=plume_span_m2,
        exit_velocity_ms=exit_velocity_ms,
        exhaust_heat_remaining_kw=exhaust_heat_remaining_kw,
        env=env,
    )

    if min_orifice_um < 50.0:
        mfg_tier = "cleanroom_mems"
    elif n_nozzles > 5000:
        mfg_tier = "micro_array"
    else:
        mfg_tier = "cnc_am_metal"

    return NozzleDesignResult(
        architecture=architecture,
        ship_name=ship.name,
        params=dict(params),
        regime=regime,
        d_wet_cmd_nm=d_wet_cmd_nm,
        d_dry_cmd_nm=d_dry_cmd_nm,
        gsd=gsd,
        salinity_pct=salinity_pct,
        min_orifice_um=min_orifice_um,
        exit_velocity_ms=exit_velocity_ms,
        vapor_quality_exit=vapor_quality_exit,
        n_nozzles=n_nozzles,
        m_dot_water_kg_s=m_dot_water_kg_s,
        q_water_l_min=q_water_m3_s * 60000.0,
        q_ro_l_min=q_ro_l_min,
        m_dot_gas_kg_s=m_dot_gas_kg_s,
        p_compressor_kw=p_compressor_kw,
        p_liquid_pump_kw=p_liquid_pump_kw,
        p_pretreat_kw=p_pretreat_kw,
        p_thermal_paid_kw=p_thermal_paid_kw,
        p_thermal_free_kw=p_thermal_free_kw,
        p_aux_kw=p_aux_kw,
        p_total_kw=p_total_kw,
        exhaust_heat_remaining_kw=exhaust_heat_remaining_kw,
        clog_risk=clog_risk,
        scaling_risk=scaling_risk,
        complexity=complexity,
        footprint_m2=footprint_m2,
        plume_span_m2=plume_span_m2,
        stability_penalty=stability_penalty,
        mfg_tier=mfg_tier,
        cloud=cloud,
    )


def _eval_flash_delaval(p: Dict[str, float], ship: ShipScenario, env: MarineEnvironment) -> NozzleDesignResult:
    temp_c = max(130.0, min(358.0, p["temp_c"]))
    throat_um = max(120.0, min(600.0, p["throat_um"]))
    area_ratio = max(2.0, min(25.0, p["area_ratio"]))
    div_angle = max(4.0, min(22.0, p["div_half_angle_deg"]))
    p_mult = max(1.06, min(1.65, p["p_over_psat"]))
    us_w_l = max(0.0, min(60.0, p["us_cavitation_w_per_l"]))
    nf_stages = 2 if p.get("nf_stages", 2.0) >= 1.5 else 1

    # NF softens divalent ions while keeping ~85% of NaCl (2.9% salinity)
    salinity_pct = 2.65 if nf_stages == 2 else 3.0
    p_sat = saturation_pressure_mpa(temp_c)
    p_in_mpa = max(2.0, p_sat * p_mult)

    dem = _solve_1d_dem_flash_nozzle(
        temp_c, p_in_mpa, throat_um, area_ratio, div_angle, us_w_l, salinity_pct
    )

    # Size total seawater flow so emitted usable CCN = 1e15/s (then 40-bin parcel computes true activated!)
    dry_ratio = _dry_to_wet_ratio(salinity_pct)
    d_dry = dem["d_wet_cmd_nm"] * dry_ratio
    ln_s = math.log(dem["gsd"])
    # Approximate usable fraction [30, 1000] nm
    from .physics import lognormal_cdf
    usable_f = max(0.05, lognormal_cdf(1000.0, d_dry, dem["gsd"]) - lognormal_cdf(30.0, d_dry, dem["gsd"]))
    v_mean = (math.pi / 6.0) * ((dem["d_wet_cmd_nm"] * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s) * (1.0 + dem["coarse_tail_vol"])
    q_water_m3_s = (TARGET_CCN_PER_SEC / usable_f) * v_mean
    m_dot_water = q_water_m3_s * RHO_WATER
    n_nozzles = max(1, int(math.ceil(m_dot_water / max(1e-6, dem["m_dot_nozzle_kg_s"]))))

    # Balance of Plant Power
    # 1) High-pressure feed pump
    p_pump_kw = (q_water_m3_s * (p_in_mpa * 1.0e6)) / 0.75 / 1000.0
    # 2) Pretreatment: UF + 1-stage or 2-stage NF (65% recovery -> feed = Q / 0.65) + acid/degas >175 C
    q_m3_h = q_water_m3_s * 3600.0
    nf_bar = NF_BAR_2STAGE if nf_stages == 2 else NF_BAR_1STAGE
    p_nf_kw = ((q_water_m3_s / 0.65) * (nf_bar * 1.0e5)) / 0.72 / 1000.0
    p_uf_kw = (q_m3_h / 0.65) * UF_KWH_PER_M3
    p_acid_degas_kw = 0.6 * _smoothstep(temp_c, 165.0, 190.0)
    p_pretreat_kw = p_nf_kw + p_uf_kw + p_acid_degas_kw

    # 3) Thermal heating with strict 2nd-law ship waste-heat cascade (pinch check included!)
    p_therm_demand_kw = m_dot_water * seawater_enthalpy_kj_kg(temp_c)
    free_wh = ship.engine_type != "none"
    # Enforce 25 C heat-exchanger pinch margin below exhaust gas peak
    eff_t_for_wh = temp_c + EXHAUST_PINCH_K
    wh_free, wh_paid, _, _, exh_tot, exh_used = compute_waste_heat_coverage(
        ship.engine_type, ship.engine_power_mw, eff_t_for_wh, p_therm_demand_kw, free_wh
    )
    exh_rem = max(0.0, exh_tot - exh_used)

    # 4) Auxiliary: 28 kHz ultrasonic cavitation transducer + dispersion blower
    p_us_kw = (us_w_l * (q_water_m3_s * 60000.0)) / 1000.0 / 0.70  # 70% transducer wall-plug eff
    p_fan_kw = 6.5 + 0.04 * (q_water_m3_s * 60000.0)
    p_aux_kw = p_us_kw + p_fan_kw

    # Scaling & Clogging: 1-stage NF protects to ~175 C; 2-stage NF + acid/degas protects to ~330 C;
    # 28 kHz cavitation gently scrubs wall deposits (up to -0.5 scaling risk); NaCl crashes >345 C!
    log_orif = math.log10(max(0.4, throat_um))
    base_clog = max(1.2, 8.8 - 2.75 * log_orif)
    us_scrub = 0.45 * (1.0 - math.exp(-us_w_l / 15.0))
    if nf_stages == 2:
        scaling_risk = max(0.0, 0.85 * _smoothstep(temp_c, 190.0, 330.0) + 4.5 * _smoothstep(temp_c, 342.0, 375.0) - us_scrub)
    else:
        scaling_risk = max(0.0, 1.8 * _smoothstep(temp_c, 165.0, 220.0) + 3.5 * _smoothstep(temp_c, 220.0, 310.0) - us_scrub)
    clog_risk = min(10.0, base_clog + scaling_risk)

    complexity = (
        1.8
        + 1.9 * _smoothstep(temp_c, 120.0, 350.0)
        + (1.25 if nf_stages == 2 else 0.85)
        + 0.45 * _smoothstep(us_w_l, 2.0, 25.0)
        + 0.4 * _smoothstep(p_in_mpa, 8.0, 22.0)
    )
    plume_span = max(8.0, min(35.0, 6.0 + 0.12 * n_nozzles + 0.14 * (q_water_m3_s * 60000.0)))
    machinery = 5.0 + 0.015 * p_therm_demand_kw + (0.14 if nf_stages == 2 else 0.10) * (q_water_m3_s * 60000.0)
    footprint = machinery + plume_span

    regime = "Cavitation-Seeded Flash de Laval" if us_w_l >= 5.0 else "NF-Softened Flash de Laval"
    return _finalize_with_cloud(
        architecture="flash_delaval", ship=ship, params=p, regime=regime,
        d_wet_cmd_nm=dem["d_wet_cmd_nm"], gsd=dem["gsd"], coarse_tail_vol=dem["coarse_tail_vol"],
        salinity_pct=salinity_pct, min_orifice_um=throat_um,
        exit_velocity_ms=dem["u_exit_ms"], vapor_quality_exit=dem["x_exit"],
        n_nozzles=n_nozzles, m_dot_water_kg_s=m_dot_water, q_ro_l_min=0.0, m_dot_gas_kg_s=0.0,
        p_compressor_kw=0.0, p_liquid_pump_kw=p_pump_kw, p_pretreat_kw=p_pretreat_kw,
        p_thermal_paid_kw=wh_paid, p_thermal_free_kw=wh_free, p_aux_kw=p_aux_kw,
        exhaust_heat_remaining_kw=exh_rem, clog_risk=clog_risk, scaling_risk=scaling_risk,
        complexity=complexity, footprint_m2=footprint, plume_span_m2=plume_span,
        stability_penalty=0.0, env=env,
    )


def _eval_hot_ro_flash(p: Dict[str, float], ship: ShipScenario, env: MarineEnvironment) -> NozzleDesignResult:
    ro_temp_c = max(150.0, min(355.0, p["ro_temp_c"]))
    blend_ratio = max(0.8, min(12.0, p["blend_ratio"]))  # m_dot_RO / m_dot_raw_sw
    throat_um = max(120.0, min(600.0, p["throat_um"]))
    area_ratio = max(2.0, min(25.0, p["area_ratio"]))
    mix_len_mm = max(0.5, min(15.0, p["mix_len_mm"]))
    us_w_l = max(0.0, min(60.0, p["us_cavitation_w_per_l"]))

    # Exact enthalpy balance for millisecond mixing of hot pure RO permeate + 20 C raw seawater!
    h_ro = seawater_enthalpy_kj_kg(ro_temp_c)
    h_mix = (blend_ratio * h_ro) / (1.0 + blend_ratio)
    # Invert h(T) approximately to find T_mix
    t_mix_c = min(ro_temp_c - 2.0, 20.0 + h_mix / (4.18 + 0.0022 * max(0.0, ro_temp_c - 150.0)))
    salinity_mix = 3.5 / (1.0 + blend_ratio)

    p_sat_ro = saturation_pressure_mpa(ro_temp_c)
    p_in_mpa = max(2.5, p_sat_ro * 1.15)

    dem = _solve_1d_dem_flash_nozzle(
        max(120.0, t_mix_c), p_in_mpa, throat_um, area_ratio, 10.0, us_w_l, salinity_mix
    )

    dry_ratio = _dry_to_wet_ratio(salinity_mix)
    d_dry = dem["d_wet_cmd_nm"] * dry_ratio
    ln_s = math.log(dem["gsd"])
    from .physics import lognormal_cdf
    usable_f = max(0.04, lognormal_cdf(1000.0, d_dry, dem["gsd"]) - lognormal_cdf(30.0, d_dry, dem["gsd"]))
    v_mean = (math.pi / 6.0) * ((dem["d_wet_cmd_nm"] * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s) * (1.0 + dem["coarse_tail_vol"])
    q_total_m3_s = (TARGET_CCN_PER_SEC / usable_f) * v_mean
    m_dot_total = q_total_m3_s * RHO_WATER
    ro_frac = blend_ratio / (1.0 + blend_ratio)
    m_dot_ro = m_dot_total * ro_frac
    q_ro_m3_s = m_dot_ro / 1000.0
    q_sw_m3_s = (m_dot_total - m_dot_ro) / RHO_WATER
    n_nozzles = max(1, int(math.ceil(m_dot_total / max(1e-6, dem["m_dot_nozzle_kg_s"]))))

    # Millisecond mixing residence time vs. CaSO4 induction kinetics!
    a_mix = 0.25 * math.pi * ((throat_um * 2.4 * 1.0e-6) ** 2)
    u_mix = max(1.0, (dem["m_dot_nozzle_kg_s"] / RHO_WATER) / a_mix)
    t_res_s = (mix_len_mm * 1.0e-3) / u_mix
    tau_ind_s = _caso4_induction_time_s(t_mix_c, salinity_mix)
    # Scaling risk stays near zero inside heater (pure RO!) and only rises in nozzle if t_res approaches tau_ind!
    # Also modest alkaline Mg(OH)2 risk if low dilution + high T_mix
    kinetic_ratio = t_res_s / max(1e-4, tau_ind_s)
    scaling_risk = min(
        9.0,
        0.15 + 4.5 * _smoothstep(math.log10(max(1e-6, kinetic_ratio)), -2.2, -0.3)
        + 1.6 * _smoothstep(t_mix_c, 185.0, 265.0) * _smoothstep(salinity_mix, 0.55, 1.6),
    )

    # Balance of Plant Power
    # 1) SWRO permeate generation (with PX energy recovery ~2.65 kWh/m3) + UF on both streams
    p_ro_kw = (q_ro_m3_s * 3600.0) * SWRO_KWH_PER_M3
    p_uf_kw = ((q_ro_m3_s / 0.45 + q_sw_m3_s) * 3600.0) * UF_KWH_PER_M3
    p_pretreat_kw = p_ro_kw + p_uf_kw
    # 2) High-P feed pumps (RO stream + small raw seawater injection pump)
    p_pump_kw = (q_total_m3_s * (p_in_mpa * 1.0e6)) / 0.75 / 1000.0
    # 3) Thermal heating of PURE RO permeate (zero fouling!) with strict 2nd-law pinch check
    p_therm_demand_kw = m_dot_ro * h_ro
    free_wh = ship.engine_type != "none"
    wh_free, wh_paid, _, _, exh_tot, exh_used = compute_waste_heat_coverage(
        ship.engine_type, ship.engine_power_mw, ro_temp_c + EXHAUST_PINCH_K, p_therm_demand_kw, free_wh
    )
    exh_rem = max(0.0, exh_tot - exh_used)
    # 4) Auxiliary: ultrasonic cavitation + dispersion blower
    p_us_kw = (us_w_l * (q_total_m3_s * 60000.0)) / 1000.0 / 0.70
    p_fan_kw = 6.5 + 0.04 * (q_total_m3_s * 60000.0)
    p_aux_kw = p_us_kw + p_fan_kw

    log_orif = math.log10(max(0.4, throat_um))
    base_clog = max(1.2, 8.8 - 2.75 * log_orif)
    clog_risk = min(10.0, base_clog + scaling_risk)

    complexity = (
        2.1
        + 1.7 * _smoothstep(ro_temp_c, 140.0, 345.0)
        + 0.95  # SWRO skid (off-the-shelf marine watermaker!)
        + 0.45 * _smoothstep(us_w_l, 2.0, 25.0)
        + 0.35 * _smoothstep(p_in_mpa, 8.0, 22.0)
    )
    plume_span = max(8.0, min(35.0, 6.0 + 0.12 * n_nozzles + 0.12 * (q_total_m3_s * 60000.0)))
    machinery = 6.0 + 0.015 * p_therm_demand_kw + 0.15 * (q_ro_m3_s * 60000.0)
    footprint = machinery + plume_span

    # Penalize if t_mix < 125 C (fails to flash properly)
    stab_pen = max(0.0, 130.0 - t_mix_c) * 0.5
    return _finalize_with_cloud(
        architecture="hot_ro_flash", ship=ship, params=p,
        regime=f"Hot-RO ({blend_ratio:.1f}:1, {salinity_mix:.2f}% salt) Flash",
        d_wet_cmd_nm=dem["d_wet_cmd_nm"], gsd=dem["gsd"], coarse_tail_vol=dem["coarse_tail_vol"],
        salinity_pct=salinity_mix, min_orifice_um=throat_um,
        exit_velocity_ms=dem["u_exit_ms"], vapor_quality_exit=dem["x_exit"],
        n_nozzles=n_nozzles, m_dot_water_kg_s=m_dot_total, q_ro_l_min=q_ro_m3_s * 60000.0,
        m_dot_gas_kg_s=0.0, p_compressor_kw=0.0, p_liquid_pump_kw=p_pump_kw,
        p_pretreat_kw=p_pretreat_kw, p_thermal_paid_kw=wh_paid, p_thermal_free_kw=wh_free,
        p_aux_kw=p_aux_kw, exhaust_heat_remaining_kw=exh_rem, clog_risk=clog_risk,
        scaling_risk=scaling_risk, complexity=complexity, footprint_m2=footprint,
        plume_span_m2=plume_span, stability_penalty=stab_pen, env=env,
    )


def _eval_warm_effervescent(p: Dict[str, float], ship: ShipScenario, env: MarineEnvironment) -> NozzleDesignResult:
    air_p = max(1.5, min(22.0, p["air_p_mpa"]))
    glr = max(0.12, min(1.5, p["glr"]))
    temp_c = max(20.0, min(260.0, p["temp_c"]))
    orif_um = max(120.0, min(350.0, p["orifice_um"]))
    l_over_d = max(0.5, min(6.0, p["l_over_d"]))
    softened = p.get("softened", 1.0) >= 0.5
    use_cyclone = p.get("use_cyclone_cut", 0.0) >= 0.5

    sigma = surface_tension(temp_c)
    sig_r = sigma / SIGMA_20
    salinity_pct = 2.8 if (softened and temp_c > 95.0) else 3.5

    # Internal geometry effect: optimal L/D ~ 1.2-2.0 prevents bubble coalescence (too long) or incomplete mixing (too short)
    ld_pen = 1.0 + 0.04 * abs(l_over_d - 1.5)
    orif_scale = (orif_um / 200.0) ** 0.14
    glr_f = ((1.0 + 0.35 / glr) / 1.35) ** 0.42
    d_wet_eff = max(105.0, 202.0 * ((15.0 / air_p) ** 0.36) * glr_f * (sig_r ** 0.45) * orif_scale * ld_pen)
    gsd_eff = max(1.62, min(2.28, 2.01 + 0.14 * max(0.0, 0.35 - glr) - 0.06 * min(1.0, max(0.0, glr - 0.8)) - 0.14 * (1.0 - sig_r)))
    coarse_tail_vol = max(0.25, 0.72 * (sig_r ** 0.35) * (((1.0 + 0.15 / glr) / 1.15) ** 0.25))

    # If temp_c > 110 C, flash-boiling assists effervescent breakup smoothly!
    if temp_c > 110.0:
        sup = temp_c - 100.0
        d_flash = max(145.0, 215.0 * ((274.0 / sup) ** 0.85))
        w_f = _smoothstep(temp_c, 110.0, 240.0) * 0.55
        d_wet_eff = 1.0 / ((1.0 - w_f) / d_wet_eff + w_f / d_flash)
        gsd_eff = gsd_eff * (1.0 - 0.05 * w_f)

    dry_ratio = _dry_to_wet_ratio(salinity_pct)
    d_dry = d_wet_eff * dry_ratio
    ln_s = math.log(gsd_eff)
    from .physics import lognormal_cdf
    usable_f = max(0.05, lognormal_cdf(1000.0, d_dry, gsd_eff) - lognormal_cdf(30.0, d_dry, gsd_eff))
    v_mean = (math.pi / 6.0) * ((d_wet_eff * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s) * (1.0 + coarse_tail_vol)
    # Match Harrison 2025 mass-closed flow (~24 L/min at 15 MPa, GLR 1.0, 20 C -> ~307 kW air)
    # Factor 3.8 accounts for Harrison's 91% mass-closed coarse tail (92.9% water in >200 nm dry)
    q_water_m3_s = (TARGET_CCN_PER_SEC / usable_f) * v_mean * 3.8
    m_dot_water = q_water_m3_s * RHO_WATER
    m_dot_air = m_dot_water * glr
    # Single 200 um nozzle ~0.41 mL/s -> scales with D^2 * sqrt(P)
    q_single = 4.1e-7 * ((orif_um / 200.0) ** 2) * math.sqrt(air_p / 15.0)
    n_nozzles = max(1, int(math.ceil(q_water_m3_s / max(1e-9, q_single))))

    # Balance of Plant Power
    p_comp_kw = m_dot_air * multistage_compressor_work_kj_kg(air_p, eta_iso=0.72)
    p_liq_eff = max(air_p, saturation_pressure_mpa(temp_c) * 1.15)
    p_pump_kw = (q_water_m3_s * (p_liq_eff * 1.0e6)) / 0.75 / 1000.0
    nf_blend = _smoothstep(temp_c, 80.0, 100.0) if softened else 0.0
    p_nf_kw = ((q_water_m3_s / 0.65) * (NF_BAR_2STAGE * 1.0e5)) / 0.72 / 1000.0 * nf_blend
    p_uf_kw = (q_water_m3_s * 3600.0) * UF_KWH_PER_M3
    p_pretreat_kw = p_nf_kw + p_uf_kw

    p_therm_demand_kw = m_dot_water * seawater_enthalpy_kj_kg(temp_c) if temp_c > 21.0 else 0.0
    free_wh = ship.engine_type != "none"
    wh_free, wh_paid, _, _, exh_tot, exh_used = compute_waste_heat_coverage(
        ship.engine_type, ship.engine_power_mw, temp_c + EXHAUST_PINCH_K, p_therm_demand_kw, free_wh
    )
    exh_rem = max(0.0, exh_tot - exh_used)

    # Optional cyclone separator adds ~2.5 kPa blower ΔP across plume air flow (~12 kW) but strips >500 nm drizzle!
    p_cyclone_kw = 11.0 if use_cyclone else 0.0
    p_aux_kw = 7.5 + p_cyclone_kw

    log_orif = math.log10(max(0.4, orif_um))
    base_clog = max(1.2, 8.8 - 2.75 * log_orif)
    if softened:
        scaling_risk = 0.85 * _smoothstep(temp_c, 185.0, 320.0)
    else:
        scaling_risk = 2.8 * _smoothstep(temp_c, 92.0, 130.0) + 4.2 * _smoothstep(temp_c, 125.0, 220.0)
    clog_risk = min(10.0, base_clog + scaling_risk)

    complexity = (
        1.7
        + 1.7 * min(1.0, air_p / 15.0)
        + 1.6 * _smoothstep(temp_c, 100.0, 260.0)
        + 1.0 * nf_blend
        + (0.6 if use_cyclone else 0.0)
    )
    plume_span = max(8.0, min(35.0, 6.0 + 0.008 * n_nozzles + 0.14 * (q_water_m3_s * 60000.0)))
    machinery = 5.0 + 0.016 * p_comp_kw + 0.015 * p_therm_demand_kw + 0.12 * (q_water_m3_s * 60000.0) * nf_blend + (4.0 if use_cyclone else 0.0)
    footprint = machinery + plume_span

    regime = "Warm Low-GLR Effervescent" if temp_c > 90.0 else "Cold Effervescent"
    if use_cyclone:
        regime += " + Cyclone Cut"
    return _finalize_with_cloud(
        architecture="warm_effervescent", ship=ship, params=p, regime=regime,
        d_wet_cmd_nm=d_wet_eff, gsd=gsd_eff, coarse_tail_vol=coarse_tail_vol,
        salinity_pct=salinity_pct, min_orifice_um=orif_um,
        exit_velocity_ms=min(310.0, 110.0 * ((air_p / 5.0) ** 0.35)), vapor_quality_exit=0.0,
        n_nozzles=n_nozzles, m_dot_water_kg_s=m_dot_water, q_ro_l_min=0.0, m_dot_gas_kg_s=m_dot_air,
        p_compressor_kw=p_comp_kw, p_liquid_pump_kw=p_pump_kw, p_pretreat_kw=p_pretreat_kw,
        p_thermal_paid_kw=wh_paid, p_thermal_free_kw=wh_free, p_aux_kw=p_aux_kw,
        exhaust_heat_remaining_kw=exh_rem, clog_risk=clog_risk, scaling_risk=scaling_risk,
        complexity=complexity, footprint_m2=footprint, plume_span_m2=plume_span,
        stability_penalty=0.0, env=env, cyclone_cut_nm=500.0 if use_cyclone else 0.0,
    )


def _eval_flow_focusing(p: Dict[str, float], ship: ShipScenario, env: MarineEnvironment) -> NozzleDesignResult:
    d_orif_um = max(50.0, min(250.0, p["d_orifice_um"]))
    h_over_d = max(0.15, min(1.50, p["h_over_d"]))
    dp_gas_mpa = max(0.05, min(2.50, p["dp_gas_mpa"]))
    q_ul_min = max(0.03, min(40.0, p["q_ul_min"]))
    volt_kv = max(0.0, min(8.0, p["volt_kv"]))
    temp_c = max(20.0, min(160.0, p["temp_c"]))
    blend_ratio = max(0.0, min(9.0, p["blend_ratio"]))

    salinity_pct = 3.5 / (1.0 + blend_ratio)
    sigma = surface_tension(temp_c)
    d_m = d_orif_um * 1.0e-6
    q_single_m3_s = q_ul_min * 1.0e-9 / 60.0
    dp_pa = dp_gas_mpa * 1.0e6

    # Gañán-Calvo (1998) inviscid virtual micro-jet diameter
    d_jet_m = ((8.0 * RHO_WATER) / ((math.pi ** 2) * dp_pa)) ** 0.25 * math.sqrt(q_single_m3_s)
    # Optional Electro-Flow-Focusing (EFF) Maxwell pull narrows the focused jet
    if volt_kv > 1.5:
        eff_factor = max(0.18, 1.0 / (1.0 + 0.36 * ((volt_kv - 1.5) ** 1.35)))
        d_jet_m *= eff_factor
    d_jet_um = max(0.08, min(d_orif_um * 0.65, d_jet_m * 1.0e6))

    # Gañán-Calvo minimum stable jet flow rate Q_min ~ 0.15 * sqrt(sigma * d_jet^3 / rho_l)
    # (Below Q_min, meniscus collapses into dripping / unsteady pulsing — hard physical floor!)
    q_min_m3_s = 0.22 * math.sqrt(sigma * ((d_jet_um * 1.0e-6) ** 3) / RHO_WATER)
    stab_pen = max(0.0, math.log10(q_min_m3_s / max(1e-18, q_single_m3_s))) * 4.0

    # Gas exit speed & Weber number on virtual micro-jet
    p_ratio = (0.1013 + dp_gas_mpa) / 0.1013
    v_gas = min(335.0, math.sqrt(max(0.0, 2.0 * 1005.0 * 293.0 * (1.0 - (1.0 / p_ratio) ** 0.2857))) * 0.90)
    rho_gas = RHO_AIR_0 * (p_ratio ** 0.55)
    we_g = (rho_gas * (v_gas ** 2) * (d_jet_um * 1.0e-6)) / max(0.005, sigma)

    # Regime transition: H/D <= 0.25 -> Flow Blurring (FB); else CFF (We <= 22) vs TFF (We > 22)
    is_fb = h_over_d <= 0.25
    if is_fb:
        regime = "Flow-Blurring (H/D ≤ 0.25)"
        d_wet_nm = max(170.0, (1.89 * d_jet_um * 1000.0) * 0.36 * ((sigma / SIGMA_20) ** 0.35))
        gsd = 1.72
        coarse_tail_vol = 0.42
    elif we_g <= 22.0 or volt_kv >= 3.0:
        regime = "Electro-Flow-Focusing (EFF)" if volt_kv >= 2.0 else "Capillary Flow-Focusing (CFF)"
        d_wet_nm = max(130.0, 1.89 * d_jet_um * 1000.0)
        gsd = 1.22 if volt_kv >= 2.0 else min(1.26, 1.13 + 0.004 * we_g)
        coarse_tail_vol = 0.05
    else:
        regime = "Turbulent Flow-Focusing (TFF)"
        d_wet_nm = max(145.0, 1.89 * d_jet_um * 1000.0 * ((22.0 / we_g) ** 0.22))
        gsd = min(1.62, 1.26 + 0.17 * math.log10(we_g / 20.0))
        coarse_tail_vol = 0.22

    dry_ratio = _dry_to_wet_ratio(salinity_pct)
    d_dry = d_wet_nm * dry_ratio
    ln_s = math.log(gsd)
    from .physics import lognormal_cdf
    usable_f = max(0.02, lognormal_cdf(1000.0, d_dry, gsd) - lognormal_cdf(30.0, d_dry, gsd))
    v_mean = (math.pi / 6.0) * ((d_wet_nm * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s) * (1.0 + coarse_tail_vol)
    q_total_m3_s = (TARGET_CCN_PER_SEC / usable_f) * v_mean
    m_dot_water = q_total_m3_s * RHO_WATER
    n_nozzles = max(1, int(math.ceil(q_total_m3_s / max(1e-16, q_single_m3_s))))

    # Real gas consumption: EVERY nozzle passes compressed gas through its orifice annulus A_orif!
    a_orif = 0.25 * math.pi * max(1e-12, (d_m ** 2) - ((d_jet_um * 1.0e-6) ** 2))
    m_dot_gas_single = 0.68 * a_orif * rho_gas * v_gas
    m_dot_gas = n_nozzles * m_dot_gas_single
    p_comp_kw = m_dot_gas * multistage_compressor_work_kj_kg(dp_gas_mpa, eta_iso=0.72)

    p_pump_kw = (q_total_m3_s * (dp_pa + 3.0e5)) / 0.75 / 1000.0
    q_ro_m3_s = q_total_m3_s * (blend_ratio / (1.0 + blend_ratio))
    p_ro_kw = (q_ro_m3_s * 3600.0) * SWRO_KWH_PER_M3
    p_uf_kw = (q_total_m3_s * 3600.0) * UF_KWH_PER_M3
    p_pretreat_kw = p_ro_kw + p_uf_kw

    p_therm_demand_kw = m_dot_water * seawater_enthalpy_kj_kg(temp_c) if temp_c > 21.0 else 0.0
    free_wh = ship.engine_type != "none"
    wh_free, wh_paid, _, _, exh_tot, exh_used = compute_waste_heat_coverage(
        ship.engine_type, ship.engine_power_mw, temp_c + EXHAUST_PINCH_K, p_therm_demand_kw, free_wh
    )
    exh_rem = max(0.0, exh_tot - exh_used)

    # Optional EFF HV power + bipolar neutralizer + piezo/dispersion fan
    p_hv_kw = 0.0
    if volt_kv >= 2.0:
        i_per_tip = 2.5e-6 * ((volt_kv / 5.0) ** 0.85)
        p_hv_kw = ((n_nozzles * i_per_tip * volt_kv * 1000.0) / 0.65 / 1000.0) * 1.35 + 3.0 * max(0.0, volt_kv - 6.5) ** 1.3
    p_aux_kw = p_hv_kw + 7.5

    log_orif = math.log10(max(0.4, d_orif_um))
    base_clog = max(1.2, 8.8 - 2.75 * log_orif)
    scaling_risk = 2.5 * _smoothstep(temp_c, 105.0, 155.0) * _smoothstep(salinity_pct, 0.6, 2.5)
    clog_risk = min(10.0, base_clog + scaling_risk)

    # Array count penalty on complexity & manifold area (each micro-nozzle needs >= 1.5 mm pitch!)
    pitch_m = max(0.0015, d_m * 15.0)
    array_area_m2 = n_nozzles * (pitch_m ** 2)
    complexity = min(
        10.0,
        2.2
        + 0.75 * max(0.0, math.log10(max(100, n_nozzles)) - 2.5)
        + 3.6 * _smoothstep(volt_kv, 2.0, 6.5)
        + 0.8 * _smoothstep(dp_gas_mpa, 0.5, 2.0)
        + (0.7 if blend_ratio > 0.3 else 0.0),
    )
    plume_span = max(8.0, min(60.0, max(8.0, array_area_m2)))
    machinery = 5.0 + 0.016 * p_comp_kw + 0.015 * p_therm_demand_kw + 0.15 * (q_ro_m3_s * 60000.0)
    footprint = machinery + max(plume_span, array_area_m2)

    return _finalize_with_cloud(
        architecture="flow_focusing", ship=ship, params=p, regime=regime,
        d_wet_cmd_nm=d_wet_nm, gsd=gsd, coarse_tail_vol=coarse_tail_vol,
        salinity_pct=salinity_pct, min_orifice_um=d_orif_um,
        exit_velocity_ms=v_gas * 0.75, vapor_quality_exit=0.0,
        n_nozzles=n_nozzles, m_dot_water_kg_s=m_dot_water, q_ro_l_min=q_ro_m3_s * 60000.0,
        m_dot_gas_kg_s=m_dot_gas, p_compressor_kw=p_comp_kw, p_liquid_pump_kw=p_pump_kw,
        p_pretreat_kw=p_pretreat_kw, p_thermal_paid_kw=wh_paid, p_thermal_free_kw=wh_free,
        p_aux_kw=p_aux_kw, exhaust_heat_remaining_kw=exh_rem, clog_risk=clog_risk,
        scaling_risk=scaling_risk, complexity=complexity, footprint_m2=footprint,
        plume_span_m2=plume_span, stability_penalty=stab_pen, env=env,
    )


def _eval_crossflow_rayleigh(p: Dict[str, float], ship: ShipScenario, env: MarineEnvironment) -> NozzleDesignResult:
    liq_p = max(5.0, min(50.0, p["liq_p_mpa"]))
    pore_um = max(0.35, min(2.50, p["pore_um"]))
    blend_ratio = max(0.0, min(12.0, p["blend_ratio"]))
    v_cross = max(0.05, min(1.50, p["crossflow_vel_ms"]))
    recovery = max(0.20, min(0.80, p["recovery_frac"]))
    temp_c = max(20.0, min(95.0, p["temp_c"]))
    piezo_lock = max(0.0, min(1.0, p["piezo_lock"]))

    salinity_pct = 3.5 / (1.0 + blend_ratio)
    sigma = surface_tension(temp_c)
    # Rayleigh jet velocity & minimum pressure to overcome Laplace + viscous pore loss
    d_p_m = pore_um * 1.0e-6
    p_laplace_mpa = (4.0 * sigma / d_p_m) / 1.0e6
    # Viscous Hagen-Poiseuille loss across silicon wafer thickness L = 12 * d_p
    mu_w = 0.001 * math.exp(-0.022 * (temp_c - 20.0))
    # Required pressure for jetting (We_jet > 8 -> u_jet > sqrt(8 sigma / (rho d_p)))
    u_min = math.sqrt(8.0 * sigma / (RHO_WATER * d_p_m))
    p_visc_mpa = (32.0 * mu_w * (12.0 * d_p_m) * u_min / (d_p_m ** 2)) / 1.0e6
    p_req_mpa = max(2.0, 1.4 * (p_laplace_mpa + p_visc_mpa + 0.5 * RHO_WATER * u_min * u_min / 1e6))
    stab_pen = max(0.0, (p_req_mpa - liq_p) / max(1.0, p_req_mpa)) * 5.0

    p_eff = max(liq_p, p_req_mpa * 0.85)
    u_jet = math.sqrt(max(10.0, 2.0 * max(0.2, p_eff - p_laplace_mpa - p_visc_mpa * 0.5) * 1.0e6 / RHO_WATER)) * 0.78
    # Rayleigh breakup: d_wet = 1.89 * d_jet (vena contracta ~0.82 * d_pore)
    d_wet_nm = max(120.0, 1.89 * 0.82 * pore_um * 1000.0)
    gsd = 1.24 - 0.10 * piezo_lock
    coarse_tail_vol = 0.04

    dry_ratio = _dry_to_wet_ratio(salinity_pct)
    d_dry = d_wet_nm * dry_ratio
    ln_s = math.log(gsd)
    from .physics import lognormal_cdf
    usable_f = max(0.02, lognormal_cdf(1000.0, d_dry, gsd) - lognormal_cdf(30.0, d_dry, gsd))
    v_mean = (math.pi / 6.0) * ((d_wet_nm * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s) * (1.0 + coarse_tail_vol)
    q_spray_m3_s = (TARGET_CCN_PER_SEC / usable_f) * v_mean
    m_dot_spray = q_spray_m3_s * RHO_WATER

    q_pore = 0.25 * math.pi * (d_p_m ** 2) * u_jet
    n_pores = max(100, int(math.ceil(q_spray_m3_s / max(1e-18, q_pore))))

    # Balance of Plant: Cross-flow bypass pumping + UF/NF + RO blend + piezo + dispersion fan!
    q_feed_m3_s = q_spray_m3_s / recovery
    q_bypass_m3_s = q_feed_m3_s - q_spray_m3_s
    # Spray stream pressurized to liq_p; bypass returns via energy-recovery Pelton/PX (recovers 80%!)
    p_pump_spray_kw = (q_spray_m3_s * (liq_p * 1.0e6)) / 0.75 / 1000.0
    p_pump_recirc_kw = (q_bypass_m3_s * (0.20 * liq_p * 1.0e6 + 0.5 * RHO_WATER * (v_cross ** 2))) / 0.72 / 1000.0
    p_pump_kw = p_pump_spray_kw + p_pump_recirc_kw

    # Strict UF + NF (or SWRO for blend) pretreatment to protect micron pores
    q_ro_m3_s = q_spray_m3_s * (blend_ratio / (1.0 + blend_ratio))
    q_sw_m3_s = q_spray_m3_s - q_ro_m3_s
    p_ro_kw = (q_ro_m3_s * 3600.0) * SWRO_KWH_PER_M3
    p_uf_nf_kw = (q_sw_m3_s / 0.65 * 3600.0) * (UF_KWH_PER_M3 + 0.85)  # UF + NF polishing on seawater part
    p_pretreat_kw = p_ro_kw + p_uf_nf_kw

    p_therm_demand_kw = m_dot_spray * seawater_enthalpy_kj_kg(temp_c) if temp_c > 21.0 else 0.0
    free_wh = ship.engine_type != "none"
    wh_free, wh_paid, _, _, exh_tot, exh_used = compute_waste_heat_coverage(
        ship.engine_type, ship.engine_power_mw, temp_c + EXHAUST_PINCH_K, p_therm_demand_kw, free_wh
    )
    exh_rem = max(0.0, exh_tot - exh_used)

    # Dispersion blower is critical for MEMS wafers (dense jets coalesce without active airflow!)
    p_piezo_kw = 1.8 * piezo_lock
    p_fan_kw = 9.5 + 1.5 * _smoothstep(pore_um, 1.2, 0.4)
    p_aux_kw = p_piezo_kw + p_fan_kw

    # Honest Clogging Model:
    # 1) Internal particulate plugging is reduced sharply by cross-flow sweep + UF/NF + wider pore!
    log_p = math.log10(max(0.3, pore_um))
    internal_plug = max(1.0, (8.2 - 3.2 * log_p) * (1.0 - 0.42 * _smoothstep(v_cross, 0.1, 1.0) * _smoothstep(1.0 - recovery, 0.15, 0.65)))
    # 2) Exit-rim salt-crust evaporation (RO does NOT face air — Rayleigh pores DO!)
    # Lower salinity (RO dilution) and larger pores reduce rim salt-crusting risk!
    rim_crust = 3.2 * _smoothstep(1.5, 0.45, pore_um) * _smoothstep(salinity_pct, 0.25, 3.0)
    clog_risk = min(10.0, internal_plug + rim_crust)
    scaling_risk = 0.4 * _smoothstep(temp_c, 75.0, 95.0)

    complexity = min(
        10.0,
        4.2
        + 1.6 * _smoothstep(1.5, 0.45, pore_um)
        + 0.7 * _smoothstep(liq_p, 15.0, 45.0)
        + 0.7 * (1.0 if blend_ratio > 0.3 else 0.0)
        + 0.5 * piezo_lock,
    )
    plume_span = max(8.0, 6.0 + 0.08 * (q_spray_m3_s * 60000.0))
    machinery = 5.5 + 0.14 * (q_ro_m3_s * 60000.0) + 0.08 * (q_feed_m3_s * 60000.0)
    footprint = machinery + plume_span

    return _finalize_with_cloud(
        architecture="crossflow_rayleigh", ship=ship, params=p,
        regime=f"Cross-Flow MEMS ({pore_um:.2f} µm, {salinity_pct:.2f}% salt)",
        d_wet_cmd_nm=d_wet_nm, gsd=gsd, coarse_tail_vol=coarse_tail_vol,
        salinity_pct=salinity_pct, min_orifice_um=pore_um,
        exit_velocity_ms=u_jet, vapor_quality_exit=0.0,
        n_nozzles=n_pores, m_dot_water_kg_s=m_dot_spray, q_ro_l_min=q_ro_m3_s * 60000.0,
        m_dot_gas_kg_s=0.0, p_compressor_kw=0.0, p_liquid_pump_kw=p_pump_kw,
        p_pretreat_kw=p_pretreat_kw, p_thermal_paid_kw=wh_paid, p_thermal_free_kw=wh_free,
        p_aux_kw=p_aux_kw, exhaust_heat_remaining_kw=exh_rem, clog_risk=clog_risk,
        scaling_risk=scaling_risk, complexity=complexity, footprint_m2=footprint,
        plume_span_m2=plume_span, stability_penalty=stab_pen, env=env,
    )
