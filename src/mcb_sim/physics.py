"""First-principles 5-factor atomization physics model for Marine Cloud Brightening (MCB).

Maps five independent, nozzle-geometry-agnostic physical energy levers to droplet size
distribution, usable CCN yield, power breakdown, clogging risk, complexity, and deck
footprint—normalized to a standard output of 1e15 usable CCN/s (30–200 nm dry sea-salt
target window; ~3.5% salinity seawater).

Literature calibration anchors:
- Harrison et al. (2025), Environ. Sci.: Atmos. 5, 1071 — 15 MPa effervescent benchmark
  (~49.5 nm dry CMD, GSD ~2.01, ~20 L/min seawater, ~417 kW per 1e15 CCN/s).
- Connolly et al. (2014), Phil. Trans. R. Soc. A 372, 20140056 — comparative energy
  scaling of Rayleigh jet, effervescent, Taylor cone electrospray, and supercritical spray.
- Medcraft et al. (2025), J. Aerosol Sci. 191, 106677 — subcritical flash-boiling
  saltwater atomization through convergent-divergent (de Laval) nozzles.
- Wood (2021), Atmos. Chem. Phys. 21, 14507 — optimal 30–60 nm dry sea-salt CCN size.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Dict, List

SIGMA_20_N_M = 0.0728          # Seawater surface tension at 20 C [N/m]
RHO_WATER_KG_M3 = 1025.0       # Seawater density [kg/m^3]
RHO_AIR_0_KG_M3 = 1.2          # Ambient marine air density [kg/m^3]
CP_WATER_J_KG_K = 4000.0       # Seawater specific heat [J/(kg K)]
DRY_TO_WET_RATIO = 0.245       # d_dry / d_wet for ~3.5% salinity seawater
TARGET_CCN_PER_SEC = 1.0e15    # Standard reference flux [usable CCN / s]
THERMODYNAMIC_FLOOR_KW = 0.73  # Surface-energy minimum for 20 L/min @ 200 nm wet [kW]


@dataclass(frozen=True)
class AtomizerParams:
    """Five independent physical energy levers for seawater atomization."""

    air_pressure_mpa: float     # 0.0 to 20.0 MPa (0.02–0.4 = low-P bubble sparging; >0.4 = effervescent)
    liquid_pressure_mpa: float  # 0.1 to 50.0 MPa (seawater pressurization / Rayleigh micro-jet)
    temperature_c: float        # 20.0 to 380.0 C (ambient -> flash-boiling -> supercritical)
    voltage_kv: float           # 0.0 to 15.0 kV (electrostatic Taylor cone-jet / electrospray)
    air_speed_ms: float         # 5.0 to 500.0 m/s (natural wind -> ducted blower -> high-speed rotor)

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class AtomizerResult:
    """Evaluated physical & systems-engineering metrics for 1e15 usable CCN/s."""

    params: AtomizerParams
    free_waste_heat: bool
    dominant_regime: str
    d_wet_cmd_nm: float
    d_dry_cmd_nm: float
    gsd: float
    usable_ccn_frac: float
    usable_vol_frac: float
    q_water_l_min: float
    m_dot_water_kg_s: float
    min_orifice_um: float
    surface_tension_n_m: float
    p_air_kw: float
    p_liq_kw: float
    p_therm_kw: float
    p_therm_net_kw: float
    p_therm_free_kw: float
    engine_preheat_c: float
    engine_heat_avail_pct: float
    p_volt_kw: float
    p_aero_kw: float
    rotor_drag_kw: float
    rotor_euler_kw: float
    rotor_tip_air_bar: float
    rotor_centrif_liq_mpa: float
    p_total_kw: float
    p_gross_kw: float
    clog_risk: float
    complexity: float
    footprint_m2: float
    durability: float

    def to_flat_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for k, v in asdict(self.params).items():
            out[k] = v
        for k, v in asdict(self).items():
            if k != "params":
                out[k] = v
        return out


@dataclass(frozen=True)
class _Mechanism:
    name: str
    d_wet_nm: float
    gsd: float
    orifice_um: float
    tail_mult: float
    strength: float


# Marine diesel engine waste-heat streams (% of rated shaft power rejected over [t_min, t_max])
# Calibrated to MAN B&W / WinGD 2-stroke slow-speed (~50% shaft eff) and Wärtsilä 4-stroke (~45% eff).
ENGINE_PROFILES: Dict[str, Dict[str, object]] = {
    "2stroke": {
        "name": "2-Stroke Slow-Speed Diesel (Cargo)",
        "pinch_c": 15.0,
        "hx_eff": 0.80,
        "streams": (
            ("exhaust", 270.0, 110.0, 0.46),
            ("charge_air", 185.0, 45.0, 0.30),
            ("jacket", 90.0, 72.0, 0.16),
            ("lube_oil", 62.0, 45.0, 0.08),
        ),
    },
    "4stroke": {
        "name": "4-Stroke Medium-Speed Diesel (Vessel/Ferry)",
        "pinch_c": 15.0,
        "hx_eff": 0.80,
        "streams": (
            ("exhaust", 380.0, 120.0, 0.56),
            ("charge_air", 195.0, 50.0, 0.28),
            ("jacket", 92.0, 75.0, 0.22),
            ("lube_oil", 65.0, 48.0, 0.10),
        ),
    },
}


def _seawater_enthalpy_rel(temp_c: float) -> float:
    """Relative seawater enthalpy rise from 20 C (including near-critical cp boost above 280 C)."""
    if temp_c <= 20.0:
        return 0.0
    boost = 1.0 + 1.15 * ((temp_c - 280.0) / 100.0) if temp_c > 280.0 else 1.0
    return (temp_c - 20.0) * boost


def engine_heat_availability(engine_type: str, temp_c: float) -> Dict[str, float]:
    """Fraction of rated engine shaft power available as waste heat at seawater delivery temp >= temp_c.

    Lower delivery temperatures unlock charge-air, jacket-water, and lube-oil streams in addition
    to post-turbocharger exhaust gas.
    """
    prof = ENGINE_PROFILES.get(engine_type, ENGINE_PROFILES["2stroke"])
    pinch = float(prof["pinch_c"])  # type: ignore[arg-type]
    streams = prof["streams"]  # type: ignore[assignment]
    out: Dict[str, float] = {}
    total = 0.0
    for name, t_max, t_min, frac in streams:
        share = max(0.0, min(1.0, (t_max - (temp_c + pinch)) / (t_max - t_min)))
        val = frac * share
        out[name] = val
        total += val
    out["total"] = total
    return out


_CASCADED_CAP_CACHE: Dict[tuple[str, int], float] = {}


def engine_cascaded_capacity_frac(engine_type: str, temp_c: float) -> float:
    """Maximum seawater heating power (as fraction of shaft power) deliverable from 20 C -> temp_c
    via multi-stage preheating (oil -> jacket -> charge-air -> exhaust) with finite-NTU economizer."""
    key = (engine_type, int(round(temp_c * 2.0)))
    cached = _CASCADED_CAP_CACHE.get(key)
    if cached is not None:
        return cached

    prof = ENGINE_PROFILES.get(engine_type, ENGINE_PROFILES["2stroke"])
    pinch = float(prof["pinch_c"])  # type: ignore[arg-type]
    hx_eff = float(prof["hx_eff"])  # type: ignore[arg-type]
    streams = prof["streams"]  # type: ignore[assignment]
    t_cap = streams[0][1] - pinch

    if temp_c <= 20.0:
        val = engine_heat_availability(engine_type, 20.0)["total"] * hx_eff
    elif temp_c >= t_cap:
        val = 0.0
    else:
        h_target = _seawater_enthalpy_rel(temp_c)
        pinch_lim = engine_heat_availability(engine_type, 20.0)["total"]
        for i in range(1, 16):
            t_star = 20.0 + (temp_c - 20.0) * (i / 16.0)
            f_above = (h_target - _seawater_enthalpy_rel(t_star)) / h_target
            if f_above > 0.01:
                pinch_lim = min(pinch_lim, engine_heat_availability(engine_type, t_star)["total"] / f_above)
        margin = max(0.0, t_cap - temp_c)
        ntu_factor = margin / (margin + 20.0)
        val = hx_eff * pinch_lim * ntu_factor

    _CASCADED_CAP_CACHE[key] = val
    return val


def compute_waste_heat_coverage(
    engine_type: str,
    engine_power_mw: float,
    temp_c: float,
    demand_kw: float,
) -> tuple[float, float, float, float]:
    """Compute (free_kw, net_paid_kw, preheat_temp_c, avail_pct_at_t) for a marine engine."""
    avail_pct = engine_heat_availability(engine_type, temp_c)["total"] * 100.0
    if demand_kw <= 0.0 or temp_c <= 22.0 or engine_power_mw <= 0.0:
        return 0.0, demand_kw, 20.0, avail_pct

    prof = ENGINE_PROFILES.get(engine_type, ENGINE_PROFILES["2stroke"])
    pinch = float(prof["pinch_c"])  # type: ignore[arg-type]
    streams = prof["streams"]  # type: ignore[assignment]
    t_cap = streams[0][1] - pinch
    t_hi = min(temp_c, t_cap)
    h_tot = _seawater_enthalpy_rel(temp_c)
    p_eng_kw = engine_power_mw * 1000.0

    best_free_kw = 0.0
    best_t_pre = 20.0
    if t_hi > 20.0 and h_tot > 0.0:
        for i in range(1, 25):
            t_pre = 20.0 + (t_hi - 20.0) * (i / 24.0)
            cap_kw = p_eng_kw * engine_cascaded_capacity_frac(engine_type, t_pre)
            req_kw = demand_kw * (_seawater_enthalpy_rel(t_pre) / h_tot)
            got = min(cap_kw, req_kw)
            if got > best_free_kw:
                best_free_kw = got
                best_t_pre = t_pre

    # 5% parasitic pumping/HX overhead on free recovered heat + 100% of any unpaid top-up heat
    net_paid_kw = (demand_kw - best_free_kw) + 0.05 * best_free_kw
    return best_free_kw, net_paid_kw, best_t_pre, avail_pct


def lognormal_cdf(d_nm: float, cmd_nm: float, gsd: float) -> float:
    """Cumulative probability P(D <= d_nm) for a lognormal size distribution."""
    s = max(0.05, math.log(gsd))
    z = (math.log(max(1e-9, d_nm)) - math.log(max(1e-9, cmd_nm))) / (s * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def surface_tension(temp_c: float) -> float:
    """Seawater surface tension sigma(T) [N/m], vanishing near T_c = 374 C."""
    if temp_c >= 374.0:
        return 0.0012
    t_r = (temp_c + 273.15) / 647.15
    t_r0 = 293.15 / 647.15
    ratio = max(0.001, (1.0 - t_r) / (1.0 - t_r0))
    return max(0.0012, SIGMA_20_N_M * (ratio ** 1.256))


def saturation_pressure_mpa(temp_c: float) -> float:
    """Approximate water vapor saturation pressure [MPa] for T > 100 C."""
    if temp_c <= 100.0:
        return 0.1013
    t_k = temp_c + 273.15
    p = 0.1013 * math.exp(13.55 * (1.0 - 373.15 / t_k))
    return min(26.0, p)


def evaluate_design(
    params: AtomizerParams,
    free_waste_heat: bool = False,
    engine_type: str = "2stroke",
    engine_power_mw: float = 15.0,
) -> AtomizerResult:
    """Evaluate a 5-lever operating point normalized to 1e15 usable CCN/s."""
    air_p = max(0.0, params.air_pressure_mpa)
    liq_p = max(0.05, params.liquid_pressure_mpa)
    temp_c = max(0.0, min(400.0, params.temperature_c))
    volt_kv = max(0.0, params.voltage_kv)
    wind_v = max(1.0, params.air_speed_ms)

    sigma = surface_tension(temp_c)
    sig_ratio = sigma / SIGMA_20_N_M
    p_sat = saturation_pressure_mpa(temp_c)

    # Liquid pressure must stay above vapor pressure before the flash throat when heated > 100 C
    liq_p_eff = max(liq_p, p_sat * 1.12) if temp_c > 102.0 else liq_p

    # Low-pressure bubble-bursting sparging regime (Cambridge CCR / natural sea-spray analog)
    is_bubble = (
        0.02 <= air_p <= 0.4
        and liq_p <= 1.2
        and temp_c <= 80.0
        and volt_kv <= 1.5
        and wind_v <= 35.0
    )

    mechanisms: List[_Mechanism] = []

    # Lever 1: Compressed Air (Effervescent)
    if air_p > 0.4:
        d_wet_eff = 202.0 * ((15.0 / air_p) ** 0.36) * (sig_ratio ** 0.45)
        gsd_eff = 2.01 - 0.16 * (1.0 - sig_ratio)
        mechanisms.append(
            _Mechanism(
                name="Effervescent",
                d_wet_nm=max(105.0, d_wet_eff),
                gsd=max(1.62, gsd_eff),
                orifice_um=200.0,
                tail_mult=7.4 * (sig_ratio ** 0.4),
                strength=(air_p / 4.5) ** 1.35,
            )
        )

    # Lever 1b + 5: Low-pressure Bubble Bursting + Wind Transport
    if is_bubble:
        d_wet_bub = 265.0 * (sig_ratio ** 0.35) * ((max(0.05, air_p) / 0.12) ** -0.1)
        mechanisms.append(
            _Mechanism(
                name="Bubble-Bursting + Wind",
                d_wet_nm=max(160.0, d_wet_bub),
                gsd=1.72,
                orifice_um=500.0,
                tail_mult=1.85,
                strength=2.5,
            )
        )

    # Lever 2: Seawater Pressurization (Rayleigh micro-jet through sub-micron orifices)
    if liq_p >= 2.0 and air_p <= 0.4 and temp_c < 120.0 and volt_kv < 1.5 and wind_v < 60.0:
        d_wet_ray = 265.0 * ((20.0 / liq_p) ** 0.70) * (sig_ratio ** 0.45)
        orif_ray = max(0.5, (d_wet_ray / 1.89) / 1000.0 * 3.0)
        mechanisms.append(
            _Mechanism(
                name="Rayleigh Micro-Jet",
                d_wet_nm=max(120.0, d_wet_ray),
                gsd=1.16,
                orifice_um=orif_ray,
                tail_mult=1.08,
                strength=3.0,
            )
        )

    # Lever 3: Thermal Flash-Boiling / Supercritical Expansion
    if temp_c >= 120.0:
        superheat = max(20.0, temp_c - 100.0)
        d_wet_th = 215.0 * ((274.0 / superheat) ** 0.85)
        gsd_th = 1.96 - 0.10 * min(1.0, superheat / 274.0)
        mechanisms.append(
            _Mechanism(
                name="Supercritical Flash" if temp_c >= 350.0 else "Flash-Boiling (de Laval)",
                d_wet_nm=max(145.0, d_wet_th),
                gsd=gsd_th,
                orifice_um=180.0,
                tail_mult=4.6 if temp_c >= 350.0 else 5.2,
                strength=(superheat / 105.0) ** 1.45,
            )
        )

    # Lever 4: High Voltage (Electrospray / Taylor Cone-Jet)
    if volt_kv >= 1.5:
        d_wet_es = 225.0 * ((6.0 / volt_kv) ** 1.05) * (sig_ratio ** 0.45)
        mechanisms.append(
            _Mechanism(
                name="Electrospray (Taylor Cone)",
                d_wet_nm=max(115.0, d_wet_es),
                gsd=1.30,
                orifice_um=35.0,
                tail_mult=1.25,
                strength=(volt_kv / 3.8) ** 1.4,
            )
        )

    # Lever 5: High Relative Air Speed / Rotating Arm (Weber shear + stripping)
    if wind_v >= 40.0:
        mach = wind_v / 343.0
        rho_local = RHO_AIR_0_KG_M3 * (1.0 + 0.45 * mach * mach) * (1.0 + 0.12 * air_p)
        d_weber_nm = (12.0 * sigma / (rho_local * wind_v * wind_v)) * 1.0e9
        sheet_factor = max(0.55, 1.0 - 0.015 * min(30.0, liq_p_eff))
        d_wet_aero = max(240.0, d_weber_nm * 0.30 * sheet_factor)
        mechanisms.append(
            _Mechanism(
                name="Transonic/Supersonic Rotor" if wind_v >= 280.0 else "High-Speed Air Shear",
                d_wet_nm=d_wet_aero,
                gsd=2.12,
                orifice_um=250.0,
                tail_mult=6.2,
                strength=(wind_v / 210.0) ** 1.8,
            )
        )

    # Fallback: passive low-speed wind shear
    if not mechanisms:
        d_weber_nm = (12.0 * sigma / (RHO_AIR_0_KG_M3 * wind_v * wind_v)) * 1.0e9
        mechanisms.append(
            _Mechanism(
                name="Passive Wind Shear",
                d_wet_nm=min(200_000.0, d_weber_nm * 0.5),
                gsd=2.2,
                orifice_um=500.0,
                tail_mult=3.0,
                strength=1.0,
            )
        )

    # Combine active mechanisms with finest breakup scale weighted highest
    mechanisms.sort(key=lambda m: m.d_wet_nm)
    total_strength = sum(m.strength for m in mechanisms)

    inv_d = 0.0
    w_gsd = 0.0
    w_tail = 0.0
    w_sum = 0.0
    w_es = 0.0
    for m in mechanisms:
        w = m.strength / ((m.d_wet_nm / mechanisms[0].d_wet_nm) ** 1.35)
        inv_d += w / m.d_wet_nm
        w_gsd += w * m.gsd
        w_tail += w * m.tail_mult
        w_sum += w
        if "Electrospray" in m.name:
            w_es += w

    active_strong = sum(1 for m in mechanisms if m.strength > 0.7)
    synergy = 0.88 if active_strong >= 2 else 1.0

    d_wet_cmd = max(95.0, (w_sum / inv_d) * synergy)
    gsd = max(1.14, min(2.35, w_gsd / w_sum))
    tail_mult = max(1.02, w_tail / w_sum)
    d_dry_cmd = d_wet_cmd * DRY_TO_WET_RATIO

    if active_strong >= 2:
        top2 = sorted(mechanisms, key=lambda m: m.strength / m.d_wet_nm, reverse=True)[:2]
        dominant = f"Hybrid: {top2[0].name.split()[0]} + {top2[1].name.split()[0]}"
    else:
        dominant = mechanisms[0].name

    # Usable CCN fraction (30–1000 nm dry, discounted for >400 nm drizzle/giant-CCN penalty)
    f_30_1000 = max(
        0.0005,
        lognormal_cdf(1000.0, d_dry_cmd, gsd) - lognormal_cdf(30.0, d_dry_cmd, gsd),
    )
    f_giant = max(0.0, 1.0 - lognormal_cdf(400.0, d_dry_cmd, gsd))
    usable_ccn_frac = max(0.0005, f_30_1000 * (1.0 - 0.65 * f_giant))

    total_drops_s = TARGET_CCN_PER_SEC / usable_ccn_frac
    ln_s = math.log(gsd)
    v_single_mean = (math.pi / 6.0) * ((d_wet_cmd * 1.0e-9) ** 3) * math.exp(4.5 * ln_s * ln_s) * tail_mult
    q_water_m3_s = total_drops_s * v_single_mean
    m_dot_water = q_water_m3_s * RHO_WATER_KG_M3

    # ---- Power Breakdown [kW] ----
    # 1. Air Compression
    p_air_kw = 0.0
    if air_p > 0.4:
        glr = min(1.15, 0.35 + 0.65 * (air_p / 15.0))
        m_dot_air = m_dot_water * glr
        pr = max(1.05, air_p / 0.1013)
        gamma = 1.4
        w_spec = (gamma / (gamma - 1.0)) * 0.287 * 293.0 * ((pr ** ((gamma - 1.0) / gamma)) - 1.0)
        p_air_kw = (m_dot_air * w_spec) / 0.72
    elif is_bubble:
        q_air_sp = q_water_m3_s * 650.0
        p_air_kw = max(14.0, (q_air_sp * (air_p * 1.0e6)) / 0.65 / 1000.0)

    # 2. Seawater Pressurization
    p_liq_kw = (q_water_m3_s * (liq_p_eff * 1.0e6)) / 0.75 / 1000.0

    # Minimum feature / orifice size [um]
    if is_bubble:
        min_orifice_um = 500.0
    elif air_p <= 0.4 and temp_c < 120.0 and volt_kv < 1.5 and wind_v < 60.0 and liq_p >= 2.0:
        ray_m = next((m for m in mechanisms if m.name == "Rayleigh Micro-Jet"), None)
        min_orifice_um = ray_m.orifice_um if ray_m else 1.0
        p_liq_kw += q_water_m3_s * 12000.0  # ultrafiltration + viscous manifold overhead
    elif volt_kv >= 1.5 and air_p <= 0.4 and temp_c < 120.0:
        min_orifice_um = 35.0
    elif temp_c >= 120.0 and air_p <= 0.4:
        min_orifice_um = 180.0
    else:
        strong_orifs = [m.orifice_um for m in mechanisms if m.strength > 0.5]
        min_orifice_um = min(strong_orifs) if strong_orifs else mechanisms[0].orifice_um

    # 3. Thermal Heating (with real marine engine heat-vs-temperature availability curve)
    p_therm_kw = 0.0
    if temp_c > 22.0:
        delta_t = temp_c - 20.0
        crit_boost = 1.0 + 1.15 * ((temp_c - 280.0) / 100.0) if temp_c > 280.0 else 1.0
        p_therm_kw = (m_dot_water * CP_WATER_J_KG_K * delta_t * crit_boost) / 1000.0
    if free_waste_heat:
        p_therm_free_kw, p_therm_net_kw, engine_preheat_c, engine_heat_avail_pct = (
            compute_waste_heat_coverage(engine_type, engine_power_mw, temp_c, p_therm_kw)
        )
    else:
        p_therm_free_kw = 0.0
        p_therm_net_kw = p_therm_kw
        engine_preheat_c = 20.0
        engine_heat_avail_pct = engine_heat_availability(engine_type, temp_c)["total"] * 100.0

    # 4. High Voltage (Electrospray — seawater Taylor-cone current scales with sqrt(Q))
    p_volt_kw = 0.0
    if volt_kv >= 1.5:
        es_share = min(1.0, w_es / max(1e-9, w_sum))
        tips_needed = (total_drops_s / 1.0e9) * es_share
        flow_boost = max(1.0, math.sqrt((q_water_m3_s * 60000.0) / 0.60))
        i_per_tip = 6.5e-6 * ((volt_kv / 6.0) ** 1.3) * flow_boost
        p_volt_kw = (tips_needed * i_per_tip * (volt_kv * 1000.0)) / 0.65 / 1000.0
        p_volt_kw += 0.25 * p_volt_kw + (max(0.0, volt_kv - 8.0) * 3.0)

    # 5. Aerodynamic / Fan / Rotor Drag + Euler Turbomachinery Work
    rotor_drag_kw = 0.0
    rotor_euler_kw = 0.0
    rotor_tip_air_bar = (
        (1.0 + 0.78 * (wind_v * wind_v) / (1005.0 * 293.0)) ** 3.5
        if wind_v > 60.0
        else 1.0 + (0.5 * RHO_AIR_0_KG_M3 * wind_v * wind_v) / 1.0e5
    )
    rotor_centrif_liq_mpa = (
        0.5 * RHO_WATER_KG_M3 * wind_v * wind_v / 1.0e6
        if wind_v > 60.0
        else 0.0
    )

    if wind_v <= 15.0:
        p_aero_kw = 2.0 if is_bubble else 8.0
    elif wind_v <= 60.0:
        v_fan = wind_v - 10.0
        p_aero_kw = 8.0 + 0.002 * (v_fan ** 2.4)
    else:
        mach = wind_v / 343.0
        if mach < 0.78:
            cd = 0.018
        elif mach < 1.05:
            cd = 0.018 + 0.12 * (((mach - 0.78) / 0.27) ** 2)
        else:
            cd = 0.145
        blades = max(2, min(16, math.ceil(q_water_m3_s / 0.0005)))
        p_per_blade_kw = (0.125 * RHO_AIR_0_KG_M3 * cd * 0.05 * 1.0 * (wind_v ** 3)) / 1000.0
        rotor_drag_kw = (blades * p_per_blade_kw) / 0.85
        # Euler turbomachinery shaft work accelerating hub-fed air & water to tip speed U
        m_dot_air_rotor = min(1.5, m_dot_water * 0.6)
        rotor_euler_kw = ((m_dot_air_rotor + m_dot_water) * wind_v * wind_v) / 0.78 / 1000.0
        # Include 8 kW baseline plume-dispersal / bearing / hub-feed floor so spinning never beats still wind
        p_aero_kw = 8.0 + rotor_drag_kw + rotor_euler_kw
        # Centrifugal self-pressurization credit inside a hollow spinning arm
        if rotor_centrif_liq_mpa >= liq_p_eff:
            p_liq_kw *= 0.15

    p_total_kw = p_air_kw + p_liq_kw + p_therm_net_kw + p_volt_kw + p_aero_kw
    p_gross_kw = p_air_kw + p_liq_kw + p_therm_kw + p_volt_kw + p_aero_kw

    # ---- Engineering Constraint Axes ----
    if min_orifice_um <= 1.5:
        clog_risk = 9.4
    elif min_orifice_um <= 10.0:
        clog_risk = 7.8
    elif min_orifice_um <= 50.0:
        clog_risk = 5.6
    elif min_orifice_um <= 150.0:
        clog_risk = 3.4
    elif min_orifice_um <= 250.0:
        clog_risk = 2.2
    else:
        clog_risk = 1.4
    if temp_c > 160.0:
        clog_risk += 1.4 * ((temp_c - 160.0) / 220.0)
    if temp_c > 320.0:
        clog_risk += 1.8
    clog_risk = min(10.0, max(0.5, clog_risk))

    complexity = 1.5
    if air_p > 1.0:
        complexity += 1.8 * min(1.0, air_p / 15.0)
    if liq_p_eff > 5.0:
        complexity += 1.2 * min(1.0, liq_p_eff / 25.0)
    if temp_c > 120.0:
        complexity += 2.6 * ((temp_c - 100.0) / 280.0)
    if volt_kv >= 1.5:
        complexity += 4.5 + 1.5 * (volt_kv / 15.0)
    if wind_v > 120.0:
        complexity += 3.5 * min(1.3, (wind_v - 100.0) / 300.0)
    if min_orifice_um < 5.0:
        complexity += 3.2
    if is_bubble:
        complexity = 2.6
    complexity = min(10.0, max(1.0, complexity))

    if is_bubble:
        footprint_m2 = 95.0 * ((0.12 / max(0.03, air_p)) ** 0.4)
    elif volt_kv >= 1.5 and air_p <= 0.4 and temp_c < 120.0:
        footprint_m2 = 28.0
    elif air_p > 1.0:
        footprint_m2 = 8.0 + 4.0 * ((q_water_m3_s * 60000.0) / 20.0)
    elif wind_v > 150.0:
        footprint_m2 = 16.0 + 0.04 * (wind_v - 150.0)
    elif temp_c >= 120.0:
        footprint_m2 = 10.0 + 0.02 * p_therm_kw
    else:
        footprint_m2 = 12.0
    footprint_m2 = max(3.0, min(400.0, footprint_m2))

    usable_vol_frac = min(
        0.99,
        lognormal_cdf(200.0, d_dry_cmd * math.exp(3.0 * ln_s * ln_s), gsd) / tail_mult,
    )
    durability = max(
        1.0,
        10.0
        - 0.55 * clog_risk
        - (2.5 if temp_c > 220.0 else 0.0)
        - (2.5 if wind_v > 300.0 else 0.0)
        - (2.0 if volt_kv > 3.0 else 0.0),
    )

    return AtomizerResult(
        params=AtomizerParams(air_p, liq_p, temp_c, volt_kv, wind_v),
        free_waste_heat=free_waste_heat,
        dominant_regime=dominant,
        d_wet_cmd_nm=d_wet_cmd,
        d_dry_cmd_nm=d_dry_cmd,
        gsd=gsd,
        usable_ccn_frac=usable_ccn_frac,
        usable_vol_frac=usable_vol_frac,
        q_water_l_min=q_water_m3_s * 60000.0,
        m_dot_water_kg_s=m_dot_water,
        min_orifice_um=min_orifice_um,
        surface_tension_n_m=sigma,
        p_air_kw=p_air_kw,
        p_liq_kw=p_liq_kw,
        p_therm_kw=p_therm_kw,
        p_therm_net_kw=p_therm_net_kw,
        p_therm_free_kw=p_therm_free_kw,
        engine_preheat_c=engine_preheat_c,
        engine_heat_avail_pct=engine_heat_avail_pct,
        p_volt_kw=p_volt_kw,
        p_aero_kw=p_aero_kw,
        rotor_drag_kw=rotor_drag_kw,
        rotor_euler_kw=rotor_euler_kw,
        rotor_tip_air_bar=rotor_tip_air_bar,
        rotor_centrif_liq_mpa=rotor_centrif_liq_mpa,
        p_total_kw=p_total_kw,
        p_gross_kw=p_gross_kw,
        clog_risk=clog_risk,
        complexity=complexity,
        footprint_m2=footprint_m2,
        durability=durability,
    )


PRESETS: Dict[str, AtomizerParams] = {
    "effervescent_15mpa": AtomizerParams(15.0, 15.0, 20.0, 0.0, 12.0),
    "rayleigh_mems": AtomizerParams(0.0, 24.0, 20.0, 0.0, 12.0),
    "flash_boiling_250c": AtomizerParams(0.0, 6.0, 250.0, 0.0, 12.0),
    "supercritical_374c": AtomizerParams(0.0, 25.0, 374.0, 0.0, 12.0),
    "electrospray_6kv": AtomizerParams(0.0, 0.4, 20.0, 6.0, 12.0),
    "rotating_arm_380ms": AtomizerParams(0.0, 15.0, 20.0, 0.0, 380.0),
    "bubble_burst_wind": AtomizerParams(0.12, 0.2, 20.0, 0.0, 10.0),
    "hybrid_warm_4mpa": AtomizerParams(4.0, 4.0, 200.0, 0.0, 12.0),
}
