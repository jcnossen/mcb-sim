"""Two-stage R718 design study for the archived A2 nozzle bank.

Run from the repository root with the optional steam extra installed.
CoolProp uses SI internally. All pressures are absolute.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .physics import (
    ENGINE_PROFILES,
    compute_waste_heat_coverage,
    exhaust_booster_capacity_kw,
    saturation_pressure_mpa,
    seawater_enthalpy_kj_kg as feed_h,
)


def header_min_mpa(target_c: float) -> float:
    """Apply both flash-nozzle liquid stability constraints before line losses."""
    return max(1.15 * saturation_pressure_mpa(target_c), saturation_pressure_mpa(target_c + 8))


def steam_cycle(duty_kw: float, cond_c: float, evap_c: float = 235.0,
                eta_is: float = 0.70, eta_drive: float = 0.93, *,
                mid_mpa: float | None = None, valve_loss: float = 0) -> dict[str, float]:
    """Direct injection cycle. Optional fractional pressure losses across each valve."""
    from CoolProp.CoolProp import PropsSI

    if not (0 < eta_is <= 1 and 0 < eta_drive <= 1 and duty_kw > 0 and evap_c < cond_c
            and 0 <= valve_loss < 1):
        raise ValueError("Check compressor efficiencies, heating duty and saturation temperatures")

    def water(prop, key1, value1, key2, value2):
        return PropsSI(prop, key1, value1, key2, value2, "Water")

    def suction(p):
        return water("H", "P", p, "T", water("T", "P", p, "Q", 1) + 5.0)

    def compress(p_in, h, p_out):
        s = water("S", "P", p_in, "H", h)
        return h + (water("H", "P", p_out, "S", s) - h) / eta_is

    def temp(p, h):
        return water("T", "P", p, "H", h) - 273.15

    low = water("P", "T", evap_c + 273.15, "Q", 1)
    high = water("P", "T", cond_c + 273.15, "Q", 1)
    mid = math.sqrt(low * high) if mid_mpa is None else mid_mpa * 1e6
    if not low < mid < high:
        raise ValueError("Intermediate pressure must lie between suction and discharge")
    # Isenthalpic valves on both sides. Mixing occurs in the interstage manifold.
    factor = 1 - valve_loss
    lp_in, lp_out = low * factor, mid / factor
    hp_in, hp_out = mid * factor, high / factor
    h1 = suction(low)
    h2 = compress(lp_in, h1, lp_out)
    h3 = suction(mid)
    h4 = compress(hp_in, h3, hp_out)
    h5 = water("H", "P", high, "Q", 0)

    # Condenser liquid splits across two isenthalpic valves. The smaller
    # stream must evaporate completely before the second compressor.
    m_high = 1000 * duty_kw / (h4 - h5)
    m_low = m_high * (h3 - h5) / (h2 - h5)
    if not 0 < m_low <= m_high:
        raise ValueError("Interstage mixing is infeasible at these states")
    source = m_low * (h1 - h5) / 1000
    lp = m_low * (h2 - h1) / 1000
    hp = m_high * (h4 - h3) / 1000
    motor = (lp + hp) / eta_drive
    return {
        "low_mpa": low / 1e6, "mid_mpa": mid / 1e6, "high_mpa": high / 1e6,
        "ratio_per_stage": lp_out / lp_in, "hp_ratio": hp_out / hp_in,
        "lp_in_c": temp(lp_in, h1), "lp_out_c": temp(lp_out, h2),
        "hp_in_c": temp(hp_in, h3), "hp_out_c": temp(hp_out, h4),
        "single_stage_out_c": temp(hp_out, compress(lp_in, h1, hp_out)),
        "lp_kg_h": 3600 * m_low, "hp_kg_h": 3600 * m_high,
        "injection_kg_h": 3600 * (m_high - m_low),
        "lp_suction_m3_h": 3600 * m_low / water("D", "P", lp_in, "H", h1),
        "hp_suction_m3_h": 3600 * m_high / water("D", "P", hp_in, "H", h3),
        "lp_shaft_kw": lp, "hp_shaft_kw": hp, "motor_kw": motor,
        "source_kw": source, "condenser_kw": duty_kw,
        "cop_motor": duty_kw / motor, "cop_with_hx": duty_kw / (motor + 0.05 * source),
    }


def size_booster(bank: dict, eta_is: float = 0.70, engine_mw: float = 15.0,
                 evap_c: float = 235.0, feed_rise_k: float | None = None) -> dict:
    """Fix A2 process flow and pressure. Scale down the cycle on source shortage."""
    mass = bank["m_dot_water_kg_s"]
    nominal = bank["params"]["temp_c"]
    header = saturation_pressure_mpa(nominal) * bank["params"]["p_over_psat"]
    free, _, preheat, _, total, used = compute_waste_heat_coverage(
        "2stroke", engine_mw, nominal, mass * feed_h(nominal)
    )
    if engine_mw <= 0 or not math.isclose(free, mass * feed_h(preheat)):
        raise ValueError("The A2 economizer must reach its reported outlet at full flow")
    target = nominal if feed_rise_k is None else preheat + feed_rise_k
    if not preheat < target <= 305 or header < header_min_mpa(target):
        raise ValueError("Target outside the A2 booster or liquid-header envelope")
    duty = mass * feed_h(target) - free
    paid = duty + 0.05 * free
    cond = target + 10.0
    cycle = steam_cycle(duty, cond, evap_c, eta_is)
    limit = exhaust_booster_capacity_kw(engine_mw, total - used, evap_c)
    fraction = min(1.0, limit / cycle["source_kw"])
    source = fraction * cycle["source_kw"]
    trim = (1 - fraction) * duty
    package = fraction * cycle["motor_kw"] + 0.05 * source
    other = bank["p_total_kw"] - bank["p_thermal_paid_kw"]
    _, inlet, floor, _ = ENGINE_PROFILES["2stroke"]["streams"][0]
    gas_drop = (inlet - floor) / total
    cases = []
    for t in (nominal, 300.0, preheat + 55, 310.0):
        load = mass * feed_h(t) - free
        cases.append({
            "target_c": t, "heat_kw": load, "electric_trim_kw": max(0.0, load - fraction * duty),
            "min_header_mpa": header_min_mpa(t), "header_ok": header >= header_min_mpa(t),
        })
    return {
        "feed_kg_s": mass, "preheat_c": preheat, "target_c": target, "header_mpa": header,
        "evap_c": evap_c, "cond_c": cond, "full_duty_cycle": cycle,
        "gas_after_economizer_c": inlet - used * gas_drop,
        "gas_after_booster_c": inlet - (used + source) * gas_drop,
        "source_limit_kw": limit, "coverage": fraction, "source_kw": source,
        "exhaust_remaining_kw": total - used - source,
        "package_kw": package, "backup_kw": trim, "resistance_total_kw": other + paid,
        "booster_total_kw": other + paid - duty + package + trim,
        "fixed_flow_cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("docs/benchmark_results.json"))
    parser.add_argument("--eta-is", type=float, default=0.70)
    parser.add_argument("--engine-mw", type=float, default=15.0)
    parser.add_argument("--evap-c", type=float, default=235.0)
    parser.add_argument("--feed-rise-k", type=float, help="Override the nozzle target for thermal sizing only")
    args = parser.parse_args()
    rows = json.loads(args.benchmark.read_text(encoding="utf-8"))["scenarios"]["diesel_2stroke_waste_heat"]
    bank = next(row["best_result"] for row in rows if row["architecture"] == "flash_delaval")
    print(json.dumps(size_booster(bank, args.eta_is, args.engine_mw, args.evap_c, args.feed_rise_k), indent=2))


if __name__ == "__main__":
    main()
