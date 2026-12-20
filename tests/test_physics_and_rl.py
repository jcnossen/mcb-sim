"""Unit tests for the 5-factor MCB physics model, Pareto sweep, and Q-learning optimizer."""

import tempfile
import unittest
from pathlib import Path

from mcb_sim import (
    AtomizerParams,
    MCBTradeSpaceEnv,
    MarineEnvironment,
    PRESETS,
    compute_pareto_frontier,
    evaluate_design,
    export_results_csv,
    kohler_critical_dry_nm,
    run_qlearning_optimization,
    saturation_pressure_mpa,
    simulate_plume_and_cloud,
    surface_tension,
    sweep_5d,
    write_pareto_svg,
)


class TestMCBPhysics(unittest.TestCase):
    def test_surface_tension_decreases_monotonically_with_temperature(self) -> None:
        s20 = surface_tension(20.0)
        s200 = surface_tension(200.0)
        s374 = surface_tension(374.0)
        self.assertAlmostEqual(s20, 0.0728, places=4)
        self.assertGreater(s20, s200)
        self.assertGreater(s200, s374)
        self.assertLess(s374, 0.005)

    def test_saturation_pressure_increases_with_temperature(self) -> None:
        self.assertAlmostEqual(saturation_pressure_mpa(100.0), 0.1013, places=3)
        self.assertGreater(saturation_pressure_mpa(250.0), 3.0)
        self.assertGreater(saturation_pressure_mpa(374.0), 18.0)

    def test_effervescent_benchmark_matches_harrison_2025_order(self) -> None:
        res = evaluate_design(PRESETS["effervescent_15mpa"], free_waste_heat=False)
        self.assertAlmostEqual(res.d_dry_cmd_nm, 49.5, delta=3.0)
        self.assertAlmostEqual(res.gsd, 2.01, delta=0.05)
        self.assertGreater(res.p_air_kw / res.p_total_kw, 0.90)
        self.assertGreater(res.p_total_kw, 350.0)
        self.assertLess(res.p_total_kw, 650.0)
        self.assertAlmostEqual(res.min_orifice_um, 200.0, delta=1.0)

    def test_rayleigh_beats_effervescent_on_power_but_has_high_clog_risk(self) -> None:
        eff = evaluate_design(PRESETS["effervescent_15mpa"])
        ray = evaluate_design(PRESETS["rayleigh_mems"])
        self.assertLess(ray.p_total_kw, eff.p_total_kw * 0.1)
        self.assertGreater(ray.clog_risk, 8.0)
        self.assertLess(ray.min_orifice_um, 2.0)

    def test_waste_heat_credit_reduces_flash_boiling_net_power(self) -> None:
        paid = evaluate_design(PRESETS["flash_boiling_250c"], free_waste_heat=False)
        free = evaluate_design(PRESETS["flash_boiling_250c"], free_waste_heat=True)
        self.assertLess(free.p_total_kw, paid.p_total_kw * 0.15)
        self.assertAlmostEqual(free.p_gross_kw, paid.p_gross_kw, places=6)

    def test_bubble_bursting_low_power_large_footprint(self) -> None:
        bub = evaluate_design(PRESETS["bubble_burst_wind"])
        eff = evaluate_design(PRESETS["effervescent_15mpa"])
        self.assertLess(bub.p_total_kw, 40.0)
        self.assertGreater(bub.footprint_m2, eff.footprint_m2 * 4.0)
        self.assertLess(bub.clog_risk, 2.5)

    def test_engine_waste_heat_decreases_with_temperature_and_limits_supercritical(self) -> None:
        from mcb_sim import engine_heat_availability

        low_t = engine_heat_availability("2stroke", 50.0)["total"]
        mid_t = engine_heat_availability("2stroke", 180.0)["total"]
        high_t = engine_heat_availability("2stroke", 250.0)["total"]
        over_t = engine_heat_availability("2stroke", 270.0)["total"]
        self.assertGreater(low_t, mid_t)
        self.assertGreater(mid_t, high_t)
        self.assertGreater(high_t, over_t)
        self.assertEqual(over_t, 0.0)

        # On a 2-stroke cargo ship, 250C flash is mostly free while 374C supercritical must pay top-up heat
        flash_2s = evaluate_design(PRESETS["flash_boiling_250c"], free_waste_heat=True, engine_type="2stroke", engine_power_mw=15.0)
        super_2s = evaluate_design(PRESETS["supercritical_374c"], free_waste_heat=True, engine_type="2stroke", engine_power_mw=15.0)
        self.assertGreater(flash_2s.p_therm_free_kw / flash_2s.p_therm_kw, 0.95)
        self.assertLess(super_2s.p_therm_free_kw / super_2s.p_therm_kw, 0.45)
        self.assertGreater(super_2s.p_therm_net_kw, 250.0)

        # A small 1.5 MW 2-stroke boat saturates at 250C flash (must pay trim heat), unlike a 15 MW ship
        flash_small = evaluate_design(PRESETS["flash_boiling_250c"], free_waste_heat=True, engine_type="2stroke", engine_power_mw=1.5)
        self.assertGreater(flash_small.p_therm_net_kw, flash_2s.p_therm_net_kw * 2.0)


class TestTradeSpaceAndQLearning(unittest.TestCase):
    def test_sweep_and_pareto_non_dominated(self) -> None:
        results = sweep_5d(free_waste_heat=False)
        self.assertGreater(len(results), 100)
        frontier = compute_pareto_frontier(results, x_attr="clog_risk", y_attr="p_total_kw")
        self.assertGreaterEqual(len(frontier), 2)
        for i in range(1, len(frontier)):
            self.assertGreaterEqual(frontier[i].clog_risk, frontier[i - 1].clog_risk)
            self.assertLess(frontier[i].p_total_kw, frontier[i - 1].p_total_kw)

    def test_export_csv_and_svg(self) -> None:
        results = sweep_5d(free_waste_heat=True)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = export_results_csv(results[:20], Path(tmp) / "out.csv")
            svg_path = write_pareto_svg(results[:40], Path(tmp) / "pareto.svg", free_waste_heat=True)
            self.assertTrue(csv_path.exists() and csv_path.stat().st_size > 100)
            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("</svg>", svg_text)

    def test_qlearning_improves_over_effervescent_baseline(self) -> None:
        env = MCBTradeSpaceEnv(free_waste_heat=True, max_clog_risk=5.0, max_complexity=6.0, max_footprint_m2=40.0)
        start = PRESETS["effervescent_15mpa"]
        baseline = evaluate_design(start, free_waste_heat=True)
        summary = run_qlearning_optimization(env, start_params=start, episodes=300, seed=7)
        self.assertTrue(env.is_feasible(summary.best_result))
        self.assertLess(summary.best_result.p_total_kw, baseline.p_total_kw * 0.25)

    def test_qlearning_discovers_bubble_bursting_when_footprint_unconstrained(self) -> None:
        env = MCBTradeSpaceEnv(free_waste_heat=False, max_clog_risk=3.0, max_complexity=4.0, max_footprint_m2=150.0)
        summary = run_qlearning_optimization(env, start_params=PRESETS["effervescent_15mpa"], episodes=350, seed=11)
        self.assertTrue(env.is_feasible(summary.best_result))
        self.assertLess(summary.best_result.p_total_kw, 50.0)


class TestCloudAndPlume(unittest.TestCase):
    def test_kohler_critical_diameter_scales_inversely_with_supersaturation(self) -> None:
        d_low = kohler_critical_dry_nm(0.10)
        d_mid = kohler_critical_dry_nm(0.30)
        d_high = kohler_critical_dry_nm(0.60)
        self.assertGreater(d_low, d_mid)
        self.assertGreater(d_mid, d_high)
        self.assertGreater(d_mid, 25.0)
        self.assertLess(d_mid, 85.0)

    def test_stronger_updraft_increases_albedo_brightening(self) -> None:
        atom = evaluate_design(PRESETS["effervescent_15mpa"])
        weak = simulate_plume_and_cloud(atom, MarineEnvironment(updraft_ms=0.15))
        strong = simulate_plume_and_cloud(atom, MarineEnvironment(updraft_ms=0.65))
        self.assertGreater(strong.peak_supersat_pct, weak.peak_supersat_pct)
        self.assertLess(strong.d_crit_dry_nm, weak.d_crit_dry_nm)
        self.assertGreater(strong.delta_albedo, weak.delta_albedo)

    def test_bubble_bursting_has_higher_climate_leverage_than_effervescent(self) -> None:
        eff_c = simulate_plume_and_cloud(evaluate_design(PRESETS["effervescent_15mpa"]))
        bub_c = simulate_plume_and_cloud(evaluate_design(PRESETS["bubble_burst_wind"]))
        self.assertGreater(bub_c.climate_leverage_ratio, eff_c.climate_leverage_ratio * 10.0)
        self.assertGreater(eff_c.sprayers_needed, 50.0)
        self.assertLess(eff_c.sprayers_needed, 50000.0)


if __name__ == "__main__":
    unittest.main()
