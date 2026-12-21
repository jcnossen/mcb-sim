"""Heat-source limits and the optional two-stage R718 calculation."""
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

from mcb_sim.nozzle_sim import SHIP_SCENARIOS, evaluate_architecture
from mcb_sim.physics import exhaust_booster_capacity_kw
from mcb_sim.steam_booster import header_min_mpa, size_booster
from mcb_sim.steam_compressor import Machine, compressor_point, simulate


def benchmark():
    path = Path(__file__).resolve().parents[1] / "docs" / "benchmark_results.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["scenarios"]["diesel_2stroke_waste_heat"]
    return next(row["best_result"] for row in rows if row["architecture"] == "flash_delaval")


class TestBoosterLimits(unittest.TestCase):
    def test_hot_band_after_economizer(self):
        self.assertAlmostEqual(exhaust_booster_capacity_kw(15, 3972.61555, 235), 97.77684, places=4)
        self.assertEqual(exhaust_booster_capacity_kw(15, 3800, 235), 0)
        self.assertEqual(exhaust_booster_capacity_kw(15, 4200, 250), 0)

    def test_no_hot_exhaust_falls_back_to_resistance(self):
        ship = SHIP_SCENARIOS["cargo_2stroke_5mw"]
        params = benchmark()["params"]
        base = evaluate_architecture("flash_delaval", params, ship, skip_cloud=True)
        mvr = evaluate_architecture("flash_delaval", dict(params, use_mvr_hp=1), ship, skip_cloud=True)
        self.assertGreater(base.exhaust_heat_remaining_kw, 1000)
        self.assertAlmostEqual(mvr.p_total_kw, base.p_total_kw)
        self.assertAlmostEqual(mvr.exhaust_heat_remaining_kw, base.exhaust_heat_remaining_kw)

    def test_liquid_header(self):
        self.assertLess(header_min_mpa(300), 10.254)
        self.assertGreater(header_min_mpa(310), 10.254)


@unittest.skipUnless(find_spec("CoolProp"), "Install the steam extra for R718 state tests")
class TestSteamCycle(unittest.TestCase):
    def test_compressor_matches_both_cylinders(self):
        bank = benchmark()
        cycle = compressor_point(bank["params"]["temp_c"] + 10, 235)
        self.assertAlmostEqual(cycle["lp_rpm"], cycle["hp_rpm"], delta=0.0001)
        result = simulate(bank)
        self.assertAlmostEqual(result["rpm"], 585.28, places=2)
        self.assertAlmostEqual(result["package_kw"], 26.02, places=2)
        self.assertAlmostEqual(result["feed_out_c"], bank["params"]["temp_c"])
        self.assertAlmostEqual(result["hp_kg_h"], 239.44, places=2)

    def test_machine_limits_and_staging(self):
        bank = benchmark()
        self.assertEqual(simulate(bank, evap_c=225)["limit"], "Temperature trip")
        self.assertEqual(simulate(bank, machine=Machine(max_rpm=500))["limit"], "Speed")
        self.assertEqual(simulate(bank, machine=Machine(max_shaft_kw=15))["limit"], "Motor")
        self.assertEqual(simulate(bank, 15, 2)["active"], 0)
        partial = simulate(bank, 45, 5, 230)
        self.assertEqual(partial["active"], 3)
        self.assertGreater(partial["backup_kw"], 350)
        full = simulate(bank, 60, 5, 231)
        self.assertEqual(full["backup_kw"], 0)
        self.assertAlmostEqual(full["hp_kg_h"], 1180.7, places=1)

    def test_published_map_and_balances(self):
        bank = benchmark()
        path = Path(__file__).resolve().parents[1] / "docs" / "steam_map.js"
        data = json.loads(path.read_text(encoding="utf-8").split(" = ", 1)[1].strip().rstrip(";"))
        self.assertEqual(len(data["cases"]), 396)
        for key, row in data["cases"].items():
            with self.subTest(case=key):
                result = simulate(bank, *map(int, key.split("-")))
                for field, value in row.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(result[field], value, delta=0.000006)
                    else:
                        self.assertEqual(result[field], value)
                self.assertAlmostEqual(result["heat_kw"], result["source_kw"] +
                                       result["motor_kw"] * 0.95 * 0.93)
                self.assertAlmostEqual(result["duty_kw"], result["heat_kw"] +
                                       result["backup_kw"] + result["unmet_kw"])
                self.assertAlmostEqual(result["lp_kg_h"] + result["injection_kg_h"],
                                       result["hp_kg_h"])
                self.assertLessEqual(result["source_kw"], result["source_limit_kw"] + 1e-8)
                self.assertTrue(result["rpm"] == 0 or 300 <= result["rpm"] <= 800.0001)

    def test_design_point(self):
        result = size_booster(benchmark())
        self.assertAlmostEqual(result["preheat_c"], 245.20833, places=4)
        self.assertAlmostEqual(result["resistance_total_kw"], 164.564, places=3)
        self.assertAlmostEqual(result["booster_total_kw"], 77.86, places=2)
        self.assertEqual(result["coverage"], 1)
        cycle = result["full_duty_cycle"]
        self.assertAlmostEqual(cycle["condenser_kw"], 110.547, places=3)
        self.assertAlmostEqual(cycle["condenser_kw"],
                               cycle["source_kw"] + cycle["lp_shaft_kw"] + cycle["hp_shaft_kw"])
        self.assertAlmostEqual(cycle["lp_kg_h"] + cycle["injection_kg_h"], cycle["hp_kg_h"])
        self.assertAlmostEqual(cycle["high_mpa"], 7.6645, places=4)
        self.assertLess(cycle["hp_out_c"], cycle["single_stage_out_c"])
        self.assertAlmostEqual(result["exhaust_remaining_kw"] + result["source_kw"],
                               benchmark()["exhaust_heat_remaining_kw"])

    def test_partial_source_and_higher_target(self):
        partial = size_booster(benchmark(), engine_mw=12)
        self.assertTrue(0 < partial["coverage"] < 1)
        self.assertAlmostEqual(partial["source_kw"], partial["source_limit_kw"])
        self.assertAlmostEqual(partial["backup_kw"], 71.49, places=2)
        large = size_booster(benchmark(), evap_c=230, feed_rise_k=55)
        self.assertEqual(large["coverage"], 1)
        self.assertAlmostEqual(large["full_duty_cycle"]["condenser_kw"], 171.117, places=3)
        with self.assertRaises(ValueError):
            size_booster(benchmark(), feed_rise_k=65)
