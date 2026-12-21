"""Single-acting R718 compressor and shared two-stroke exhaust dispatch.

This is a steady-state screening model. One compressor and one heater per
bank. CoolProp is required only when solving a compressor point.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from .physics import ENGINE_PROFILES, compute_waste_heat_coverage, exhaust_booster_capacity_kw
from .physics import seawater_enthalpy_kj_kg as feed_h
from .steam_booster import steam_cycle

EVAP_POINTS = (220, 225, 230, 231, 232, 233, 234, 235, 236, 238, 240)


@dataclass(frozen=True)
class Machine:
    lp_mm: float = 80
    hp_mm: float = 66.3
    stroke_mm: float = 90
    clearance: float = 0.06
    expansion_n: float = 1.28
    filling: float = 0.95
    valve_loss: float = 0.015
    mechanical_eff: float = 0.95
    drive_eff: float = 0.93
    min_rpm: float = 300
    max_rpm: float = 800
    max_shaft_kw: float = 30
    max_discharge_c: float = 350
    coil_ua_kw_k: float = 5.6

    def displacement(self, bore_mm: float) -> float:
        """Swept m³ per revolution, one working end."""
        return math.pi / 4 * bore_mm**2 * self.stroke_mm * 1e-9

    def volumetric_eff(self, ratio: float) -> float:
        return self.filling * (1 - self.clearance * (ratio**(1 / self.expansion_n) - 1))


@lru_cache(maxsize=128)
def compressor_point(cond_c: float, evap_c: float, eta_is: float = 0.70,
                     machine: Machine = Machine()) -> dict:
    """Match both cylinders at the same shaft speed on a 100 kW heat basis."""
    def solve(mid=None):
        cycle = steam_cycle(100, cond_c, evap_c, eta_is,
                            machine.drive_eff * machine.mechanical_eff,
                            mid_mpa=mid, valve_loss=machine.valve_loss)
        for side, bore, ratio in (("lp", machine.lp_mm, cycle["ratio_per_stage"]),
                                  ("hp", machine.hp_mm, cycle["hp_ratio"])):
            eta = machine.volumetric_eff(ratio)
            cycle[side + "_eta_v"] = eta
            cycle[side + "_rpm"] = cycle[side + "_suction_m3_h"] / (
                60 * machine.displacement(bore) * eta
            )
        return cycle

    # As interstage pressure rises the HP suction volume falls. Solve for
    # zero difference in required rpm, including the injected liquid mass.
    initial = solve()
    low, high = initial["low_mpa"], initial["high_mpa"]
    for _ in range(32):
        mid = (low + high) / 2
        point = solve(mid)
        residual = point["lp_rpm"] - point["hp_rpm"]
        if abs(residual) < 0.0001:
            return point
        if residual > 0:
            high = mid
        else:
            low = mid
    raise ValueError("No common-speed solution for these bores and steam conditions")


def simulate(bank: dict, engine_mw: float = 15, banks: int = 1, evap_c: float = 235,
             eta_is: float = 0.70, machine: Machine = Machine()) -> dict:
    """Share an economizer and feed header. Stage identical parallel modules.

    Excess heater demand is reported separately. Off-map or below minimum
    speed means bypass, without assuming cycling or a free turndown.
    """
    if not isinstance(banks, int) or banks < 1 or not 0 < engine_mw or not 200 <= evap_c <= 240:
        raise ValueError("Specify positive engine MW, whole banks and 200–240 C evaporation")
    target = bank["params"]["temp_c"]
    mass = banks * bank["m_dot_water_kg_s"]
    demand = mass * feed_h(target)
    free, _, preheat, _, total, used = compute_waste_heat_coverage(
        "2stroke", engine_mw, target, demand
    )
    # A capacity-limited discrete exchanger point can describe only part of
    # the flow. Recover the mixed outlet temperature from its actual heat.
    def mixed_temp(heat_kw):
        lo, hi = 20.0, target
        for _ in range(40):
            mid = (lo + hi) / 2
            if mass * feed_h(mid) < heat_kw:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    if not math.isclose(free, mass * feed_h(preheat)):
        preheat = mixed_temp(free)
    duty = demand - free
    source_limit = exhaust_booster_capacity_kw(engine_mw, total - used, evap_c)
    c = compressor_point(target + 10, evap_c, eta_is, machine)
    _, inlet, floor, _ = ENGINE_PROFILES["2stroke"]["streams"][0]
    gas_capacity = total / (inlet - floor)
    gas_in = inlet - used / gas_capacity
    # Treat the entire evaporator as 5 K superheated and the hot side of
    # the condenser as saturated. Both are conservative UA screens.
    delta = target - preheat
    lmtd = delta / math.log1p(delta / 10)
    heat, active, limit = 0.0, 0, "Exhaust" if source_limit <= 0 else "Below minimum speed"
    for count in range(banks, 0, -1):
        if max(c["lp_out_c"], c["hp_out_c"]) > machine.max_discharge_c:
            limit = "Temperature trip"
            break
        ua = count * machine.coil_ua_kw_k
        coil = gas_capacity * max(0, gas_in - evap_c - 5) * (-math.expm1(-ua / gas_capacity))
        caps = {
            "Demand met": duty,
            "Exhaust": source_limit / c["source_kw"] * 100,
            "Evaporator": coil / c["source_kw"] * 100,
            "Condenser": ua * lmtd,
            "Speed": count * machine.max_rpm / c["lp_rpm"] * 100,
            "Motor": count * machine.max_shaft_kw / (c["motor_kw"] * machine.drive_eff) * 100,
        }
        candidate = min(caps, key=caps.get)
        if caps[candidate] * c["lp_rpm"] / (100 * count) >= machine.min_rpm:
            heat, active, limit = caps[candidate], count, candidate
            break
    scale = heat / 100
    rpm = scale * c["lp_rpm"] / active if active else 0
    source = scale * c["source_kw"]
    motor = scale * c["motor_kw"]
    package = motor + 0.05 * source
    trim = min(150 * banks, duty - heat)
    fixed = banks * (bank["p_total_kw"] - bank["p_thermal_paid_kw"]) + 0.05 * free
    # Gas force at peak cylinder pressure, vented distance piece, no inertia.
    def force(bore, p_mpa):
        return math.pi / 4 * bore**2 * (p_mpa / (1 - machine.valve_loss) - 0.101325) / 1000

    return {
        "banks": banks, "active": active, "engine_mw": engine_mw, "evap_c": evap_c, "limit": limit,
        "nozzles": banks * bank["n_nozzles"], "feed_kg_s": mass, "preheat_c": preheat,
        "exhaust_in_c": gas_in, "feed_out_c": mixed_temp(free + heat),
        "economizer_exhaust_kw": used, "source_limit_kw": source_limit,
        "exhaust_out_c": inlet - (used + source) / total * (inlet - floor),
        "exhaust_remaining_kw": total - used - source,
        "duty_kw": duty, "heat_kw": heat, "source_kw": source, "motor_kw": motor,
        "package_kw": package, "backup_kw": trim, "unmet_kw": duty - heat - trim,
        "spray_kw": fixed + package + trim, "resistance_required_kw": fixed + duty,
        "rpm": rpm, "piston_speed_ms": 2 * machine.stroke_mm * rpm / 60000,
        "lp_kg_h": scale * c["lp_kg_h"], "hp_kg_h": scale * c["hp_kg_h"],
        "injection_kg_h": scale * c["injection_kg_h"],
        "lp_m3_h": scale * c["lp_suction_m3_h"], "hp_m3_h": scale * c["hp_suction_m3_h"],
        "lp_force_kn": force(machine.lp_mm, c["mid_mpa"]) if heat else 0,
        "hp_force_kn": force(machine.hp_mm, c["high_mpa"]) if heat else 0,
        "candidate": {key: c[key] for key in ("low_mpa", "mid_mpa", "high_mpa", "lp_out_c",
                                               "hp_out_c", "lp_eta_v", "hp_eta_v", "cop_with_hx")},
    }


def benchmark(path: Path = Path("docs/benchmark_results.json")) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))["scenarios"]["diesel_2stroke_waste_heat"]
    return next(row["best_result"] for row in rows if row["architecture"] == "flash_delaval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-mw", type=float, default=15)
    parser.add_argument("--banks", type=int, default=1)
    parser.add_argument("--evap-c", type=float, default=235)
    parser.add_argument("--eta-is", type=float, default=0.70)
    parser.add_argument("--map", type=Path, help="Write the workbench's offline operating map")
    args = parser.parse_args()
    bank = benchmark()
    if args.map:
        data = {}
        for mw in (12, 15, 30, 45, 60, 75):
            for count in range(1, 7):
                for temp in EVAP_POINTS:
                    r = simulate(bank, mw, count, temp)
                    data[f"{mw}-{count}-{temp}"] = {k: round(v, 5) if isinstance(v, float) else v
                                                     for k, v in r.items() if k != "candidate"}
        points = {t: simulate(bank, 15, 1, t)["candidate"] for t in EVAP_POINTS}
        args.map.write_text("// Generated by mcb_sim.steam_compressor --map\nconst steamMap = " +
                            json.dumps({"cases": data, "points": points}, separators=(",", ":")) +
                            ";\n", encoding="utf-8")
    else:
        print(json.dumps(simulate(bank, args.engine_mw, args.banks, args.evap_c, args.eta_is), indent=2))


if __name__ == "__main__":
    main()
