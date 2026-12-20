"""Marine boundary-layer plume dispersion, Köhler activation, Twomey albedo, and fleet scaling.

Extends the multi-factor atomizer physics to end-to-end cloud brightening with strict
1st-law energy conservation and non-double-counted particle accounting:
1. Near-field coagulation survival using true emitter span (`plume_span_m2`, not machinery area).
2. Evaporative negative buoyancy optionally offset ONLY by *remaining* post-economizer exhaust
   stack sensible heat (`exhaust_heat_remaining_kw` — no double-spending waste heat).
3. Conditional Köhler activation over the true emitted particle flux (eliminates double-penalizing
   30–50 nm dry CCN and triple-penalizing giant CCN).
4. Twomey cloud albedo enhancement delta_A_c, Climate Leverage Ratio (COP), and IMO 2020 / 2xCO2
   fleet scaling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict

from .physics import AtomizerResult, TARGET_CCN_PER_SEC, lognormal_cdf

KAPPA_NACL = 1.28             # Hygroscopicity parameter for sea salt (NaCl)
LATENT_HEAT_VAP_J_KG = 2.45e6 # Latent heat of vaporization of water [J/kg]
SOLAR_INSOLATION_W_M2 = 340.0 # Global mean TOA solar insolation [W/m^2]
ATM_TRANSMISSION = 0.70       # Two-way atmospheric transmission factor (Wood 2021)
IMO2020_FORCING_W_M2 = 0.139  # Jordan & Henry (2024) Earth's Future estimate [W/m^2]
EARTH_AREA_M2 = 5.10e14       # Earth surface area [m^2]


@dataclass(frozen=True)
class MarineEnvironment:
    """Marine stratocumulus boundary-layer conditions."""

    updraft_ms: float = 0.35          # Cloud-base updraft speed w [m/s] (0.1–1.0)
    relative_humidity: float = 0.80   # Ambient near-surface RH (0.60–0.95)
    bg_nd_cm3: float = 80.0           # Background cloud droplet concentration N_d0 [cm^-3]
    base_albedo: float = 0.45         # Unperturbed cloud albedo A_c (0.25–0.70)
    cloud_base_m: float = 500.0       # Marine stratocumulus cloud base height [m]
    mbl_wind_ms: float = 8.0          # Ambient MBL horizontal wind speed [m/s]
    target_forcing_w_m2: float = IMO2020_FORCING_W_M2  # Radiative cooling target [W/m^2]
    exhaust_lofting: bool = False     # Co-inject spray into remaining warm ship exhaust stack


@dataclass(frozen=True)
class CloudPlumeResult:
    """End-to-end plume transport, cloud activation, albedo, and fleet scaling metrics."""

    coagulation_survival: float       # Fraction surviving near-field coagulation (0–1)
    evap_cooling_kw: float            # Latent evaporative cooling load of sprayed water [kW]
    exhaust_buoyancy_credit_kw: float # Post-economizer exhaust heat actually offsetting evap cooling [kW]
    buoyancy_loft_frac: float         # Fraction of plume lofting to cloud base vs. stalling (0–1)
    peak_supersat_pct: float          # Cloud-base peak supersaturation S_max [%]
    d_crit_dry_nm: float              # Köhler critical dry activation diameter [nm]
    activation_frac: float            # Conditional fraction of usable CCN activating into cloud drops
    nd_perturbed_cm3: float           # Post-seeding cloud droplet concentration N_d' [cm^-3]
    delta_albedo: float               # Twomey cloud albedo increase delta_A_c
    cooling_per_sprayer_mw: float     # Reflected solar power per 1e15 CCN/s sprayer [MW]
    climate_leverage_ratio: float     # Watts solar reflected per Watt sprayer power (COP)
    sprayers_needed: float            # Number of 1e15 CCN/s units to meet target global forcing
    fleet_power_mw: float             # Total fleet sprayer power for target forcing [MW]
    fleet_seawater_m3_s: float        # Total fleet seawater flow rate [m^3/s]

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def kohler_critical_dry_nm(supersat_pct: float, kappa: float = KAPPA_NACL) -> float:
    """Critical dry diameter [nm] for NaCl activation at supersaturation S [%]."""
    s_frac = max(1e-4, supersat_pct / 100.0)
    a_param = 2.1e-9  # Kelvin parameter A = 4 sigma M_w / (R T rho_w) [m]
    d_m = ((4.0 * (a_param ** 3)) / (27.0 * kappa * (s_frac ** 2))) ** (1.0 / 3.0)
    return max(12.0, min(500.0, d_m * 1.0e9))


def simulate_plume_and_cloud(
    atomizer: AtomizerResult,
    env: MarineEnvironment | None = None,
) -> CloudPlumeResult:
    """Couple atomizer output to MBL plume dynamics, Köhler activation, and Twomey albedo."""
    e = env or MarineEnvironment()

    # 1. Near-field coagulation survival using true emitter span (never below-deck machinery area)
    dilution_area = max(6.0, atomizer.plume_span_m2)
    dilution_vel = max(4.0, min(40.0, max(e.mbl_wind_ms, atomizer.params.air_speed_ms * 0.25)))
    n_total_rate = TARGET_CCN_PER_SEC / max(0.0005, atomizer.usable_ccn_frac)
    conc_index = (n_total_rate / TARGET_CCN_PER_SEC) / ((dilution_area / 12.0) * (dilution_vel / 10.0))
    coag_survival = max(0.35, min(0.98, 1.0 / (1.0 + 0.14 * conc_index)))

    # 2. Evaporative cooling & 1st-Law exhaust buoyancy credit (uses ONLY remaining post-economizer heat!)
    evap_cooling_kw = (atomizer.m_dot_water_kg_s * LATENT_HEAT_VAP_J_KG) / 1000.0
    if e.exhaust_lofting:
        # Up to 55% of remaining post-economizer exhaust stack sensible heat couples into plume buoyancy
        exhaust_credit_kw = min(evap_cooling_kw * 0.85, atomizer.exhaust_heat_remaining_kw * 0.55)
    else:
        exhaust_credit_kw = 0.0
    net_cooling_kw = max(0.0, evap_cooling_kw - exhaust_credit_kw)

    rh_factor = max(0.25, 1.0 - e.relative_humidity) / 0.20
    buoy_ratio = (net_cooling_kw * rh_factor) / (
        4500.0 * max(0.3, e.updraft_ms / 0.35) * math.sqrt(min(200.0, dilution_area) / 12.0)
    )
    buoyancy_loft = max(0.20, min(0.97, 1.0 / (1.0 + 0.35 * (buoy_ratio ** 1.3))))

    # 3. Cloud-base peak supersaturation S_max [%] with vapor-competition suppression
    giant_frac = max(0.0, 1.0 - lognormal_cdf(300.0, atomizer.d_dry_cmd_nm, atomizer.gsd))
    vapor_sink = 1.0 + 1.8 * giant_frac + 0.35 * (e.bg_nd_cm3 / 80.0)
    s_max_pct = max(0.05, min(0.85, 0.28 * ((e.updraft_ms / 0.35) ** 0.72) / math.sqrt(vapor_sink)))

    # 4. Conditional Köhler activation over the normalized 1e15 usable [30, 1000] nm window
    # (No double-penalization of 30-50 nm CCN, and single physical drizzle-sink penalty for >600 nm!)
    d_crit_nm = kohler_critical_dry_nm(s_max_pct)
    lo_act = max(30.0, d_crit_nm)
    p_act_in_window = max(
        0.0,
        lognormal_cdf(600.0, atomizer.d_dry_cmd_nm, atomizer.gsd)
        - lognormal_cdf(lo_act, atomizer.d_dry_cmd_nm, atomizer.gsd),
    )
    activation_frac = max(0.01, min(0.99, p_act_in_window / max(0.0005, atomizer.usable_ccn_frac)))

    # Single drizzle-trigger penalty for giant CCN > 600 nm (Wood 2021)
    f_giant_drizzle = max(0.0, 1.0 - lognormal_cdf(600.0, atomizer.d_dry_cmd_nm, atomizer.gsd))

    # 5. Plume track dilution over ~12 h residence time -> cloud droplet perturbation N_d'
    effective_ccn_rate = TARGET_CCN_PER_SEC * coag_survival * buoyancy_loft * activation_frac
    residence_s = 12.0 * 3600.0
    plume_area_m2 = 1.8e9
    plume_vol_cm3 = plume_area_m2 * e.cloud_base_m * 1.0e6
    delta_nd_cm3 = (effective_ccn_rate * residence_s) / plume_vol_cm3
    nd_perturbed = e.bg_nd_cm3 + delta_nd_cm3 / (1.0 + 0.0025 * delta_nd_cm3)

    # 6. Twomey cloud albedo brightening (delta_A_c = A_c (1 - A_c) / 3 * ln(N_d' / N_d0))
    ac = max(0.15, min(0.85, e.base_albedo))
    delta_albedo = (ac * (1.0 - ac) / 3.0) * math.log(max(1.0, nd_perturbed / max(10.0, e.bg_nd_cm3)))
    delta_albedo = max(0.0, delta_albedo * (1.0 - 0.55 * f_giant_drizzle))

    # 7. Reflected solar power per 1e15 CCN/s sprayer [MW] & Climate Leverage Ratio (COP)
    local_forcing_w_m2 = SOLAR_INSOLATION_W_M2 * ATM_TRANSMISSION * delta_albedo
    cooling_per_sprayer_mw = (local_forcing_w_m2 * plume_area_m2) / 1.0e6
    climate_leverage = (cooling_per_sprayer_mw * 1000.0) / max(0.5, atomizer.p_total_kw)

    # 8. Global fleet scaling for target radiative forcing
    target_cooling_mw = (e.target_forcing_w_m2 * EARTH_AREA_M2) / 1.0e6
    sprayers_needed = target_cooling_mw / max(1e-3, cooling_per_sprayer_mw)
    fleet_power_mw = (sprayers_needed * atomizer.p_total_kw) / 1000.0
    fleet_seawater_m3_s = (sprayers_needed * atomizer.q_water_l_min) / 60000.0

    return CloudPlumeResult(
        coagulation_survival=coag_survival,
        evap_cooling_kw=evap_cooling_kw,
        exhaust_buoyancy_credit_kw=exhaust_credit_kw,
        buoyancy_loft_frac=buoyancy_loft,
        peak_supersat_pct=s_max_pct,
        d_crit_dry_nm=d_crit_nm,
        activation_frac=activation_frac,
        nd_perturbed_cm3=nd_perturbed,
        delta_albedo=delta_albedo,
        cooling_per_sprayer_mw=cooling_per_sprayer_mw,
        climate_leverage_ratio=climate_leverage,
        sprayers_needed=sprayers_needed,
        fleet_power_mw=fleet_power_mw,
        fleet_seawater_m3_s=fleet_seawater_m3_s,
    )
