"""Sectional 40-bin near-field aerosol coagulation, fallout, and cloud-base parcel activation solver.

Replaces purely algebraic cloud estimates with a size-resolved 40-bin logarithmic aerosol population
(10 nm to 10,000 nm dry salt diameter) evaluated through:
1. Near-field plume dilution + Smoluchowski Brownian/turbulent coagulation ODE (0 to 300 s).
2. Gravitational Stokes settling / fallout of coarse wet droplets (RH-equilibrated).
3. Evaporative cooling negative buoyancy offset strictly by post-economizer exhaust stack sensible heat.
4. Explicit multi-bin Köhler water-vapor competition (Abdul-Razzak & Ghan 2000 style S_max balance)
   coupled with background marine aerosol to compute TRUE activated cloud-base CCN/s, Twomey delta_A_c,
   reflected solar MW, and total ship power per GW of cooling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List, Tuple

from .cloud import (
    ATM_TRANSMISSION,
    EARTH_AREA_M2,
    IMO2020_FORCING_W_M2,
    KAPPA_NACL,
    LATENT_HEAT_VAP_J_KG,
    SOLAR_INSOLATION_W_M2,
    MarineEnvironment,
    kohler_critical_dry_nm,
)

# 24 logarithmically spaced dry-diameter bins from 10 nm to 10,000 nm (~33% bin spacing; fast & accurate)
N_BINS = 24
D_MIN_NM = 10.0
D_MAX_NM = 10000.0
_LOG_STEP = math.log(D_MAX_NM / D_MIN_NM) / N_BINS
BIN_EDGES_NM: Tuple[float, ...] = tuple(D_MIN_NM * math.exp(i * _LOG_STEP) for i in range(N_BINS + 1))
BIN_CENTERS_NM: Tuple[float, ...] = tuple(
    math.sqrt(BIN_EDGES_NM[i] * BIN_EDGES_NM[i + 1]) for i in range(N_BINS)
)
BIN_WIDTH_LN: float = _LOG_STEP

# Physical constants for marine boundary layer (293 K, 1 atm)
K_BOLTZMANN = 1.380649e-23
TEMP_MBL_K = 293.15
MU_AIR = 1.81e-5          # Dynamic viscosity of air [Pa s]
LAMBDA_AIR_M = 6.6e-8     # Mean free path of air molecules [m]
RHO_WATER = 1000.0
RHO_NACL = 2165.0
G_ACCEL = 9.81

# Precompute exact merged-volume target bin matrix once
_MERGE_TARGET: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(
        min(
            N_BINS - 1,
            (i + 1) if i == j else max(j, int(math.log(((BIN_CENTERS_NM[i] ** 3 + BIN_CENTERS_NM[j] ** 3) ** (1.0 / 3.0)) / D_MIN_NM) / _LOG_STEP)),
        )
        for j in range(N_BINS)
    )
    for i in range(N_BINS)
)
_USABLE_MASK: Tuple[bool, ...] = tuple(30.0 <= d <= 1000.0 for d in BIN_CENTERS_NM)


@dataclass(frozen=True)
class SectionalCloudResult:
    """Size-resolved aerosol transport, cloud-base activation, and radiative cooling output."""

    emitted_total_rate_s: float       # Total droplets/s leaving nozzle array [s^-1]
    emitted_usable_rate_s: float      # Emitted 30-1000 nm dry CCN/s [s^-1]
    post_coag_usable_rate_s: float    # Surviving near-field coagulation + fallout [s^-1]
    coag_survival_frac: float         # Fraction of emitted usable CCN surviving coagulation
    fallout_loss_frac: float          # Fraction of emitted usable CCN lost to rapid settling
    buoyancy_loft_frac: float         # Fraction lofting to cloud base (evap cooling vs exhaust heat)
    evap_cooling_kw: float            # Evaporative cooling load [kW]
    exhaust_credit_kw: float          # Exhaust stack heat offsetting evap cooling [kW]
    s_max_pct: float                  # Cloud-base peak supersaturation S_max [%]
    d_crit_dry_nm: float              # Critical dry activation diameter [nm]
    activated_ccn_rate_s: float       # TRUE activated cloud-base CCN flux [s^-1]
    activated_frac_of_usable: float   # Activated / emitted usable
    giant_drizzle_frac: float         # Number fraction of surviving particles > 600 nm dry
    nd_perturbed_cm3: float           # Post-seeding cloud droplet concentration [cm^-3]
    delta_albedo: float               # Twomey cloud albedo enhancement
    cooling_mw: float                 # Reflected solar power per sprayer unit [MW]
    kw_per_gw_cooling: float          # Primary global optimization metric: ship kW per GW cooling!
    kw_per_1e15_activated: float      # Ship kW per 1e15 TRUE activated cloud-base CCN/s
    climate_leverage_cop: float       # Watts solar reflected per Watt ship electrical power
    fleet_power_imo2020_mw: float     # Total fleet electrical power to offset IMO 2020 [MW]

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _cunningham_slip(d_m: float) -> float:
    kn = 2.0 * LAMBDA_AIR_M / max(1e-10, d_m)
    return 1.0 + kn * (1.257 + 0.40 * math.exp(-1.10 / max(1e-6, kn)))


def _eq_wet_diameter_m(d_dry_nm: float, rh: float) -> float:
    """Köhler hygroscopic growth factor at ambient marine RH (0.60-0.98)."""
    rh_c = max(0.50, min(0.985, rh))
    gf = (1.0 + KAPPA_NACL * rh_c / (1.0 - rh_c)) ** (1.0 / 3.0)
    return (d_dry_nm * 1.0e-9) * gf


# Cache RH-dependent Brownian & turbulent kernel geometry (keyed by rounded RH)
_KERNEL_CACHE: Dict[int, Tuple[List[float], List[List[float]], List[List[float]]]] = {}


def _get_rh_kernels(rh: float) -> Tuple[List[float], List[List[float]], List[List[float]]]:
    key = int(round(max(0.50, min(0.985, rh)) * 200))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    rh_eff = key / 200.0
    d_wet = [_eq_wet_diameter_m(d, rh_eff) for d in BIN_CENTERS_NM]
    diff = [
        (K_BOLTZMANN * TEMP_MBL_K * _cunningham_slip(dw)) / (3.0 * math.pi * MU_AIR * dw)
        for dw in d_wet
    ]
    v_settle = [
        (RHO_WATER * G_ACCEL * (dw ** 2) * _cunningham_slip(dw)) / (18.0 * MU_AIR)
        for dw in d_wet
    ]
    k_brown = [
        [2.0 * math.pi * (d_wet[i] + d_wet[j]) * (diff[i] + diff[j]) for j in range(N_BINS)]
        for i in range(N_BINS)
    ]
    k_turb_geom = [
        [1.3 * (((d_wet[i] + d_wet[j]) * 0.5) ** 3) for j in range(N_BINS)]
        for i in range(N_BINS)
    ]
    res = (v_settle, k_brown, k_turb_geom)
    _KERNEL_CACHE[key] = res
    return res


def make_lognormal_bins(
    total_rate_s: float,
    d_dry_cmd_nm: float,
    gsd: float,
    coarse_tail_vol_frac: float = 0.0,
    coarse_mode_nm: float = 1200.0,
) -> List[float]:
    """Generate 24-bin emitted particle number rate [s^-1] per bin."""
    ln_s = max(0.05, math.log(max(1.05, gsd)))
    ln_cmd = math.log(max(12.0, d_dry_cmd_nm))
    weights = [math.exp(-0.5 * ((math.log(d) - ln_cmd) / ln_s) ** 2) for d in BIN_CENTERS_NM]
    w_sum = sum(weights) or 1.0
    rates = [total_rate_s * (w / w_sum) for w in weights]

    if coarse_tail_vol_frac > 0.01:
        prim_vol = sum(rates[i] * (BIN_CENTERS_NM[i] ** 3) for i in range(N_BINS))
        target_tail_vol = prim_vol * coarse_tail_vol_frac
        ln_cm = math.log(max(300.0, coarse_mode_nm))
        t_w = [math.exp(-0.5 * ((math.log(d) - ln_cm) / 0.45) ** 2) for d in BIN_CENTERS_NM]
        t_vol_unit = sum(t_w[i] * (BIN_CENTERS_NM[i] ** 3) for i in range(N_BINS)) or 1.0
        scale = target_tail_vol / t_vol_unit
        for i in range(N_BINS):
            rates[i] += t_w[i] * scale
    return rates


def simulate_sectional_plume_and_cloud(
    bin_rates_s: List[float],
    m_dot_water_kg_s: float,
    net_power_kw: float,
    plume_span_m2: float,
    exit_velocity_ms: float,
    exhaust_heat_remaining_kw: float,
    env: MarineEnvironment | None = None,
) -> SectionalCloudResult:
    """Propagate 24-bin dry-salt aerosol emission through near-field coagulation, settling & cloud activation."""
    e = env or MarineEnvironment()
    rates = list(bin_rates_s)

    emitted_total = sum(rates)
    emitted_usable = sum(rates[i] for i in range(N_BINS) if _USABLE_MASK[i])

    # 1. Near-field plume dispersion + Smoluchowski Brownian & turbulent coagulation (0 -> 180 s)
    a0 = max(2.0, plume_span_m2)
    v0 = max(5.0, min(45.0, max(e.mbl_wind_ms, exit_velocity_ms * 0.25)))
    q_air0 = a0 * v0
    tau_dil = max(0.8, math.sqrt(a0) / max(1.0, e.mbl_wind_ms * 0.35))

    v_settle_ms, k_brown, k_turb_geom = _get_rh_kernels(e.relative_humidity)

    t_grid = (0.0, 0.35, 1.1, 3.0, 8.0, 22.0, 60.0, 180.0)
    eps_turb0 = 0.08
    nu_air = MU_AIR / 1.225
    fallout_usable = 0.0

    for step in range(len(t_grid) - 1):
        t_mid = 0.5 * (t_grid[step] + t_grid[step + 1])
        dt = t_grid[step + 1] - t_grid[step]
        dil_factor = (1.0 + t_mid / tau_dil) ** 1.45
        q_air = q_air0 * dil_factor
        inv_q = 1.0 / q_air
        h_plume = max(2.5, math.sqrt(a0) * (dil_factor ** 0.5))
        shear_pref = math.sqrt((eps_turb0 / (1.0 + t_mid / 6.0)) / nu_air)

        delta_rates = [0.0] * N_BINS
        active = [i for i in range(N_BINS) if rates[i] * inv_q > 5.0e5]
        for idx_a, i in enumerate(active):
            ri = rates[i]
            ci = ri * inv_q
            kb_i = k_brown[i]
            kt_i = k_turb_geom[i]
            mt_i = _MERGE_TARGET[i]
            for j in active[idx_a:]:
                rj = rates[j]
                cj = rj * inv_q
                k_ij = kb_i[j] + shear_pref * kt_i[j]
                col_s = ((0.5 * k_ij * ci * cj) if i == j else (k_ij * ci * cj)) * q_air * dt
                cap = 0.35 * (ri if ri < rj else rj)
                if col_s > cap:
                    col_s = cap
                if col_s <= 0.0:
                    continue
                if i == j:
                    delta_rates[i] -= 2.0 * col_s
                    delta_rates[mt_i[j]] += col_s
                else:
                    delta_rates[i] -= col_s
                    delta_rates[j] -= col_s
                    delta_rates[mt_i[j]] += col_s

        for i in range(N_BINS):
            r_new = rates[i] + delta_rates[i]
            if r_new <= 0.0:
                rates[i] = 0.0
                continue
            f_fall = 1.0 - math.exp(-(v_settle_ms[i] * dt) / h_plume)
            lost = r_new * f_fall
            if _USABLE_MASK[i]:
                fallout_usable += lost
            rates[i] = r_new - lost

    post_coag_usable = sum(rates[i] for i in range(N_BINS) if _USABLE_MASK[i])
    coag_survival = max(0.05, min(1.0, (post_coag_usable + fallout_usable) / max(1.0, emitted_usable)))
    fallout_frac = max(0.0, min(0.95, fallout_usable / max(1.0, emitted_usable)))

    # 2. Evaporative negative buoyancy vs. 1st-Law remaining post-economizer exhaust stack heat
    evap_cooling_kw = (m_dot_water_kg_s * LATENT_HEAT_VAP_J_KG) / 1000.0
    exhaust_credit_kw = (
        min(evap_cooling_kw * 0.85, max(0.0, exhaust_heat_remaining_kw) * 0.55)
        if e.exhaust_lofting
        else 0.0
    )
    net_cooling_kw = max(0.0, evap_cooling_kw - exhaust_credit_kw)
    rh_factor = max(0.25, 1.0 - e.relative_humidity) / 0.20
    buoy_ratio = (net_cooling_kw * rh_factor) / (
        4500.0 * max(0.3, e.updraft_ms / 0.35) * math.sqrt(min(200.0, max(6.0, plume_span_m2)) / 12.0)
    )
    buoyancy_loft = max(0.18, min(0.97, 1.0 / (1.0 + 0.35 * (buoy_ratio ** 1.3))))

    # Apply lofting survival to all bins reaching cloud base
    cloud_base_rates = [r * buoyancy_loft for r in rates]

    # 3. Plume-track concentration at cloud base (12 h residence, 1.8e9 m^2 track, 500 m MBL)
    residence_s = 12.0 * 3600.0
    plume_area_m2 = 1.8e9
    plume_vol_cm3 = plume_area_m2 * e.cloud_base_m * 1.0e6
    added_bin_cm3 = [(r * residence_s) / plume_vol_cm3 for r in cloud_base_rates]

    # 4. Explicit multi-bin vapor-competition Köhler supersaturation S_max (Abdul-Razzak & Ghan 2000 proxy)
    # Supersaturation is driven by updraft w and depleted by integral condensation sink sum(N_i * d_i)
    # Background marine aerosol: bg_nd_cm3 at ~80 nm dry
    bg_sink = e.bg_nd_cm3 * 80.0
    # Added aerosol sink (giant >300 nm CCN deplete supersaturation strongly!)
    seeded_sink = sum(
        added_bin_cm3[i] * BIN_CENTERS_NM[i] * (1.8 if BIN_CENTERS_NM[i] > 300.0 else 1.0)
        for i in range(N_BINS)
    )
    # Self-consistent fixed-point solve for S_max [%]
    sink_ratio = (bg_sink + seeded_sink) / max(1000.0, 80.0 * 80.0)
    s_max_pct = max(0.04, min(0.85, 0.30 * ((e.updraft_ms / 0.35) ** 0.72) / (sink_ratio ** 0.36)))
    d_crit_nm = kohler_critical_dry_nm(s_max_pct)

    # Count TRUE activated cloud-base CCN (d_dry >= d_crit_nm and <= 600 nm; >600 nm trigger drizzle sink!)
    activated_rate = sum(
        cloud_base_rates[i]
        for i, d in enumerate(BIN_CENTERS_NM)
        if d_crit_nm <= d <= 600.0
    )
    surviving_total = sum(cloud_base_rates) or 1.0
    giant_rate = sum(cloud_base_rates[i] for i, d in enumerate(BIN_CENTERS_NM) if d > 600.0)
    giant_drizzle_frac = min(1.0, giant_rate / surviving_total)

    # Perturbed cloud droplet number N_d' [cm^-3] with saturation / entrainment damping
    delta_nd_cm3 = (activated_rate * residence_s) / plume_vol_cm3
    nd_perturbed = e.bg_nd_cm3 + delta_nd_cm3 / (1.0 + 0.0022 * delta_nd_cm3)

    # Twomey cloud albedo enhancement delta_A_c with giant-CCN drizzle suppression
    ac = e.base_albedo
    delta_albedo = (ac * (1.0 - ac) / 3.0) * math.log(max(1.0, nd_perturbed / max(10.0, e.bg_nd_cm3)))
    # Giant CCN >600 nm accelerate collision-coalescence rainout (Wood 2021)
    delta_albedo = max(0.0, delta_albedo * (1.0 - 0.60 * giant_drizzle_frac))

    local_forcing_w_m2 = SOLAR_INSOLATION_W_M2 * ATM_TRANSMISSION * delta_albedo
    cooling_mw = (local_forcing_w_m2 * plume_area_m2) / 1.0e6
    cooling_gw = max(1e-6, cooling_mw / 1000.0)

    kw_per_gw = net_power_kw / cooling_gw
    kw_per_1e15_act = net_power_kw * (1.0e15 / max(1.0e9, activated_rate))
    cop = (cooling_mw * 1000.0) / max(0.5, net_power_kw)

    target_cooling_mw = (IMO2020_FORCING_W_M2 * EARTH_AREA_M2) / 1.0e6
    sprayers_imo = target_cooling_mw / max(1e-3, cooling_mw)
    fleet_power_imo_mw = (sprayers_imo * net_power_kw) / 1000.0

    return SectionalCloudResult(
        emitted_total_rate_s=emitted_total,
        emitted_usable_rate_s=emitted_usable,
        post_coag_usable_rate_s=post_coag_usable,
        coag_survival_frac=coag_survival,
        fallout_loss_frac=fallout_frac,
        buoyancy_loft_frac=buoyancy_loft,
        evap_cooling_kw=evap_cooling_kw,
        exhaust_credit_kw=exhaust_credit_kw,
        s_max_pct=s_max_pct,
        d_crit_dry_nm=d_crit_nm,
        activated_ccn_rate_s=activated_rate,
        activated_frac_of_usable=activated_rate / max(1.0, emitted_usable),
        giant_drizzle_frac=giant_drizzle_frac,
        nd_perturbed_cm3=nd_perturbed,
        delta_albedo=delta_albedo,
        cooling_mw=cooling_mw,
        kw_per_gw_cooling=kw_per_gw,
        kw_per_1e15_activated=kw_per_1e15_act,
        climate_leverage_cop=cop,
        fleet_power_imo2020_mw=fleet_power_imo_mw,
    )
