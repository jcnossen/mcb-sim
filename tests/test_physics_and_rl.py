"""Unit tests for the multi-factor MCB physics model, cloud coupling, Pareto sweep, and optimizers."""

import tempfile
import unittest
from pathlib import Path

from mcb_sim import (
    AtomizerParams,
    MCBTradeSpaceEnv,
    MarineEnvironment,
    PRESETS,
    compute_pareto_frontier,
    engine_heat_availability,
    evaluate_design,
    export_results_csv,
    kohler_critical_dry_nm,
    run_projected_gradient_descent,
    run_qlearning_optimization,
    saturation_pressure_mpa,
    seawater_enthalpy_kj_kg,
    simulate_plume_and_cloud,
    surface_tension,
    sweep_tradespace,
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

    def test_saturation_pressure_and_nist_enthalpy(self) -> None:
        self.assertAlmostEqual(saturation_pressure_mpa(100.0), 0.1013, places=3)
        self.assertGreater(saturation_pressure_mpa(250.0), 3.0)
        self.assertGreater(saturation_pressure_mpa(374.0), 18.0)
        # NIST compressed water enthalpy 20 -> 374 C is ~1950 kJ/kg (not 2950!)
        h374 = seawater_enthalpy_kj_kg(374.0)
        self.assertGreater(h374, 1750.0)
        self.assertLess(h374, 2150.0)

    def test_effervescent_benchmark_matches_harrison_2025_order(self) -> None:
        res = evaluate_design(PRESETS["effervescent_15mpa"], free_waste_heat=False)
        self.assertAlmostEqual(res.d_dry_cmd_nm, 50.5, delta=4.0)
        self.assertAlmostEqual(res.gsd, 2.01, delta=0.08)
        self.assertGreater(res.p_air_kw / res.p_total_kw, 0.85)
        self.assertGreater(res.p_total_kw, 300.0)
        self.assertLess(res.p_total_kw, 550.0)
        self.assertAlmostEqual(res.min_orifice_um, 200.0, delta=1.0)

    def test_rayleigh_beats_effervescent_on_power_but_has_high_clog_risk(self) -> None:
        eff = evaluate_design(PRESETS["effervescent_15mpa"])
        ray = evaluate_design(PRESETS["rayleigh_mems"])
        self.assertLess(ray.p_total_kw, eff.p_total_kw * 0.1)
        self.assertGreater(ray.clog_risk, 8.0)
        self.assertLess(ray.min_orifice_um, 2.0)

    def test_bubble_bursting_obeys_volume_and_area_conservation(self) -> None:
        # Lhuissier & Villermaux (2012): 1e15 film drops/s requires ~1e13 bubbles/s -> MW blower & huge area
        bub = evaluate_design(PRESETS["bubble_burst_wind"])
        self.assertGreater(bub.p_total_kw, 50_000.0)
        self.assertGreater(bub.footprint_m2, 100_000.0)
        self.assertGreater(bub.m_dot_air_kg_s, 10_000.0)

    def test_shrouded_rotor_obeys_rothalpy_conservation(self) -> None:
        # Relative tip exit velocity W_exit must NEVER exceed tip speed U when expanding back to 1 atm
        for u in (180.0, 343.0, 500.0):
            r = evaluate_design(AtomizerParams(0.0, 1.0, 20.0, 0.0, u, glr=0.4), shrouded_rotor=True)
            self.assertLess(r.rotor_exit_vel_ms, u)
            self.assertLess(r.rotor_tip_air_bar, 3.0)  # <= 2.72 bar at 500 m/s

    def test_no_synergy_cliff_or_high_glr_inversion_exploit(self) -> None:
        # Adding 2.96 kV helper to 15 MPa effervescent must NOT give a 20% free power drop
        base = evaluate_design(PRESETS["effervescent_15mpa"])
        trick = evaluate_design(AtomizerParams(15.0, 15.0, 20.0, 2.96, 12.0, glr=1.0))
        self.assertGreater(trick.p_total_kw, base.p_total_kw * 0.90)

        # Slamming GLR from 1.0 to 2.0 must increase (not decrease) air power due to saturating SMD
        g1 = evaluate_design(AtomizerParams(10.0, 10.0, 20.0, 0.0, 12.0, glr=1.0))
        g2 = evaluate_design(AtomizerParams(10.0, 10.0, 20.0, 0.0, 12.0, glr=2.0))
        self.assertGreater(g2.p_air_kw, g1.p_air_kw)

    def test_raw_vs_nf_softened_seawater_scaling(self) -> None:
        p_warm = PRESETS["hybrid_warm_5mpa"]
        raw = evaluate_design(p_warm, free_waste_heat=True, softened_seawater=False)
        soft = evaluate_design(p_warm, free_waste_heat=True, softened_seawater=True)
        self.assertGreater(raw.clog_risk, 7.0)
        self.assertLess(soft.clog_risk, 4.0)
        self.assertGreater(soft.p_nf_kw, 0.0)

    def test_waste_heat_steam_and_ultrasonic_pathways(self) -> None:
        steam = evaluate_design(
            PRESETS["steam_twin_fluid"],
            free_waste_heat=True,
            engine_type="2stroke",
            engine_power_mw=15.0,
            steam_assisted=True,
        )
        self.assertEqual(steam.p_air_kw, 0.0)
        self.assertGreater(steam.p_therm_free_kw, 100.0)
        # Non-double-counted 2nd-law exhaust cascade yields ~176 kW net (still <200 kW vs 417 kW air)
        self.assertLess(steam.p_total_kw, 200.0)

        # 90 MHz ultrasonic reaches ~200 nm wet via Lang's equation, but hits MW viscous heating wall
        ultra = evaluate_design(PRESETS["ultrasonic_90mhz"])
        self.assertLess(ultra.d_wet_cmd_nm, 350.0)
        self.assertGreater(ultra.p_ultra_kw, 1000.0)

    def test_no_rayleigh_orifice_cliff_or_steam_exhaust_double_count(self) -> None:
        # At air_p=0.94 MPa, liq_p=50 MPa, Rayleigh contributes significantly to inv_d -> must pay smooth orifice clog
        blend = evaluate_design(AtomizerParams(0.94, 50.0, 20.0, 0.0, 12.0, glr=0.70))
        self.assertLess(blend.min_orifice_um, 120.0)
        self.assertGreater(blend.clog_risk, 3.0)

        # Combined steam + 240 C flash on a small 2 MW 2-stroke must respect 2nd-law high-T exhaust limit
        small_steam = evaluate_design(
            AtomizerParams(1.2, 4.0, 240.0, 0.0, 12.0, glr=0.45),
            free_waste_heat=True,
            engine_type="2stroke",
            engine_power_mw=2.0,
            steam_assisted=True,
        )
        self.assertLessEqual(small_steam.exhaust_heat_used_kw, small_steam.exhaust_heat_total_kw + 1e-6)
        self.assertGreater(small_steam.p_therm_net_kw, 100.0)

    def test_engine_waste_heat_decreases_with_temperature_and_limits_supercritical(self) -> None:
        low_t = engine_heat_availability("2stroke", 50.0)["total"]
        mid_t = engine_heat_availability("2stroke", 180.0)["total"]
        high_t = engine_heat_availability("2stroke", 250.0)["total"]
        over_t = engine_heat_availability("2stroke", 270.0)["total"]
        self.assertGreater(low_t, mid_t)
        self.assertGreater(mid_t, high_t)
        self.assertGreater(high_t, over_t)
        self.assertEqual(over_t, 0.0)

        flash_2s = evaluate_design(PRESETS["flash_boiling_250c"], free_waste_heat=True, engine_type="2stroke", engine_power_mw=15.0)
        super_2s = evaluate_design(PRESETS["supercritical_374c"], free_waste_heat=True, engine_type="2stroke", engine_power_mw=15.0)
        self.assertGreater(flash_2s.p_therm_free_kw / flash_2s.p_therm_kw, 0.90)
        self.assertLess(super_2s.p_therm_free_kw / super_2s.p_therm_kw, 0.55)
        self.assertGreater(super_2s.clog_risk, 6.0)  # NaCl precipitation near supercritical!


class TestTradeSpaceAndOptimizers(unittest.TestCase):
    def test_sweep_and_pareto_non_dominated(self) -> None:
        results = sweep_tradespace(free_waste_heat=False)
        self.assertGreater(len(results), 100)
        frontier = compute_pareto_frontier(results, x_attr="clog_risk", y_attr="p_total_kw")
        self.assertGreaterEqual(len(frontier), 2)
        for i in range(1, len(frontier)):
            self.assertGreaterEqual(frontier[i].clog_risk, frontier[i - 1].clog_risk)
            self.assertLess(frontier[i].p_total_kw, frontier[i - 1].p_total_kw)

    def test_export_csv_and_svg(self) -> None:
        results = sweep_tradespace(free_waste_heat=True)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = export_results_csv(results[:20], Path(tmp) / "out.csv")
            svg_path = write_pareto_svg(results[:40], Path(tmp) / "pareto.svg", free_waste_heat=True)
            self.assertTrue(csv_path.exists() and csv_path.stat().st_size > 100)
            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertIn("</svg>", svg_text)

    def test_qlearning_and_gradient_descent_find_feasible_low_power_optima(self) -> None:
        env = MCBTradeSpaceEnv(
            free_waste_heat=True,
            engine_type="2stroke",
            engine_power_mw=15.0,
            softened_seawater=True,
            max_clog_risk=5.0,
            max_complexity=6.0,
            max_footprint_m2=50.0,
        )
        start = PRESETS["effervescent_15mpa"]
        baseline = evaluate_design(start, free_waste_heat=True)
        ql = run_qlearning_optimization(env, start_params=start, episodes=400, seed=7)
        self.assertTrue(env.is_feasible(ql.best_result))
        self.assertLess(ql.best_result.p_total_kw, baseline.p_total_kw * 0.35)

        gd = run_projected_gradient_descent(
            free_waste_heat=True,
            engine_type="2stroke",
            engine_power_mw=15.0,
            softened_seawater=True,
            max_clog_risk=5.0,
            max_complexity=6.0,
            max_footprint_m2=50.0,
        )
        self.assertLessEqual(gd.best_result.clog_risk, 5.1)
        self.assertLess(gd.best_result.p_total_kw, baseline.p_total_kw * 0.35)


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

    def test_exhaust_lofting_respects_first_law_remaining_heat(self) -> None:
        flash = evaluate_design(PRESETS["flash_boiling_250c"], free_waste_heat=True, engine_type="2stroke", engine_power_mw=5.0)
        no_loft = simulate_plume_and_cloud(flash, MarineEnvironment(exhaust_lofting=False))
        with_loft = simulate_plume_and_cloud(flash, MarineEnvironment(exhaust_lofting=True))
        self.assertGreaterEqual(with_loft.buoyancy_loft_frac, no_loft.buoyancy_loft_frac)
        self.assertLessEqual(with_loft.exhaust_buoyancy_credit_kw, flash.exhaust_heat_remaining_kw * 0.55 + 1e-6)


if __name__ == "__main__":
    unittest.main()
