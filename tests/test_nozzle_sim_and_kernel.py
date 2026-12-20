"""Comprehensive unit tests for the Iteration 3 MCB simulator, 40-bin CUDA/C++ kernel, and Monte Carlo suite.

Covers:
1. IAPWS-95 Wagner saturation vapor pressure vs. NIST (<0.5% error at 100, 200, 250, 300, 345 C).
2. 2nd-law non-double-counted `compute_waste_heat_coverage` (steam + cascaded water heating <160 C).
3. 40-bin Smoluchowski coagulation ODE exact dry-salt volume conservation & CPU vs. CUDA GPU batch parity.
4. Near-field Ricou-Spalding coagulation response to `n_nozzles` and `exit_velocity_ms`.
5. Harrison et al. (2025) `warm_effervescent` anchor & high-P low-GLR bubbly-collapse penalty.
6. Steam condensation collapse & unsoftened scaling enforcement (`preheated_flow_blurring` & `steam_ejector_flash`).
7. Exact 1st-law steam plume enthalpy (no fake 2400 kJ/kg condensation heat).
8. Tightened 1-stage vs. 2-stage NF anhydrite scaling ceiling on `flash_delaval`.
9. Hard manufacturability tier separation (`cnc_dmls_cots`, `exotic_membrane_micro`, `cleanroom_mems`).
10. Reversed smoothstep regression tests on `cots_membrane_rayleigh` and `crossflow_rayleigh`.
11. Cyclone sump water-drainage conservation (`m_dot_plume_kg_s < 0.5 * m_dot_water_kg_s`).
12. Joint epistemic + weather `run_monte_carlo_sensitivity` quantile ordering and feasibility bounds.
"""

from __future__ import annotations

import math
import unittest

from mcb_sim.cloud import MarineEnvironment
from mcb_sim.global_opt import run_monte_carlo_sensitivity
from mcb_sim.nozzle_sim import SHIP_SCENARIOS, evaluate_architecture
from mcb_sim.parcel_cloud import (
    evaluate_mc_batch_native,
    has_native_kernel,
    make_conserving_bins,
    native_backend,
    simulate_sectional_plume_and_cloud,
    verify_coagulation_volume_conservation,
)
from mcb_sim.physics import (
    compute_waste_heat_coverage,
    saturation_pressure_mpa,
    seawater_enthalpy_kj_kg,
)


class TestThermodynamicsAndWasteHeat(unittest.TestCase):
    def test_iapws95_saturation_pressure_matches_nist(self) -> None:
        """IAPWS-95 Wagner saturation pressure must match NIST WebBook to <0.5% at 100-345 C."""
        nist_mpa = {
            100.0: 0.10142,
            200.0: 1.5549,
            250.0: 3.9762,
            300.0: 8.5879,
            345.0: 15.541,
        }
        prev = 0.0
        for temp_c, ref_mpa in nist_mpa.items():
            with self.subTest(temp_c=temp_c):
                p_calc = saturation_pressure_mpa(temp_c)
                rel_err = abs(p_calc - ref_mpa) / ref_mpa
                self.assertLess(
                    rel_err,
                    0.005,
                    f"At {temp_c} C: got {p_calc:.6f} MPa vs NIST {ref_mpa:.6f} MPa (rel_err={rel_err:.4%})",
                )
                self.assertGreater(p_calc, prev)
                prev = p_calc

    def test_waste_heat_coverage_non_double_counted_second_law(self) -> None:
        """Steam exhaust consumption must strictly reduce cascaded water heating <160 C and respect exhaust cap."""
        for engine_type, eng_mw, water_dem_kw, steam_dem_kw in (
            ("2stroke", 5.0, 3500.0, 900.0),
            ("4stroke", 5.0, 4500.0, 1200.0),
        ):
            with self.subTest(engine_type=engine_type):
                free_water_only, _, _, _, exh_tot_0, exh_used_0 = compute_waste_heat_coverage(
                    engine_type=engine_type,
                    engine_power_mw=eng_mw,
                    temp_c=150.0,
                    demand_kw=water_dem_kw,
                    steam_demand_kw=0.0,
                    steam_temp_c=185.0,
                )
                free_steam_only, _, _, _, exh_tot_s, exh_used_s = compute_waste_heat_coverage(
                    engine_type=engine_type,
                    engine_power_mw=eng_mw,
                    temp_c=150.0,
                    demand_kw=0.0,
                    steam_demand_kw=steam_dem_kw,
                    steam_temp_c=185.0,
                )
                free_combined, _, _, _, exh_tot_c, exh_used_c = compute_waste_heat_coverage(
                    engine_type=engine_type,
                    engine_power_mw=eng_mw,
                    temp_c=150.0,
                    demand_kw=water_dem_kw,
                    steam_demand_kw=steam_dem_kw,
                    steam_temp_c=185.0,
                )

                self.assertGreater(free_steam_only, 0.0)
                free_water_with_steam = free_combined - free_steam_only
                self.assertLess(
                    free_water_with_steam,
                    free_water_only,
                    "Cascaded water heating below 160 C was not reduced when steam consumed exhaust heat",
                )
                self.assertLessEqual(exh_used_0, exh_tot_0 + 1e-9)
                self.assertLessEqual(exh_used_s, exh_tot_s + 1e-9)
                self.assertLessEqual(exh_used_c, exh_tot_c + 1e-9)


class TestSectionalKernelAndCoagulation(unittest.TestCase):
    def test_coagulation_ode_exact_dry_salt_volume_conservation(self) -> None:
        """40-bin Smoluchowski coagulation ODE must conserve dry-salt volume to rel_err < 1e-9."""
        cases = [
            # (d_dry_cmd_nm, gsd, coarse_tail_vol_ratio, n_nozzles, jet_diam_m, exit_vel_ms, span_m2)
            (50.0, 2.0, 8.0, 100, 0.0012, 200.0, 16.0),
            (35.0, 1.35, 0.25, 10, 0.0005, 50.0, 8.0),
            (65.0, 1.90, 4.5, 400, 0.0015, 280.0, 24.0),
        ]
        for d_cmd, gsd, tail, n_noz, jet_d, vel, span in cases:
            with self.subTest(d_cmd=d_cmd, n_noz=n_noz, vel=vel):
                bins, _ = make_conserving_bins(1.0e15, d_cmd, gsd, tail, 600.0, 0.25)
                v_in, v_out, rel_err = verify_coagulation_volume_conservation(
                    bins,
                    n_nozzles=n_noz,
                    jet_diam_m=jet_d,
                    exit_velocity_ms=vel,
                    plume_span_m2=span,
                )
                self.assertGreater(v_in, 0.0)
                self.assertGreater(v_out, 0.0)
                self.assertLess(rel_err, 1.0e-9, f"Volume conservation error {rel_err:.3e} >= 1e-9")

    def test_cpu_single_eval_vs_cuda_gpu_batch_eval_parity(self) -> None:
        """CPU single-eval (`mcb_eval_sectional`) and GPU/native batch-eval (`mcb_eval_mc_batch`) must match < 1e-9."""
        self.assertTrue(has_native_kernel(), "Expected compiled native kernel to be loaded")
        self.assertIn(native_backend(), ("cuda", "cpp_openmp"))

        configs = [
            (50.0, 2.00, 8.0, 0.55, 0.0, 420.0, 18.0, 210.0, 0.0, 800, 0.0004, 0.35, 0.80, 80.0, 0.45, 500.0, 8.0, 0.75, 0, 1.0),
            (45.0, 1.85, 4.5, 0.35, 920.0, 48.0, 14.0, 260.0, 2400.0, 120, 0.0012, 0.22, 0.74, 110.0, 0.42, 460.0, 6.5, 0.65, 1, 0.4),
            (60.0, 1.75, 3.0, 0.25, 650.0, 95.0, 22.0, 140.0, 1200.0, 35, 0.0018, 0.52, 0.88, 55.0, 0.50, 580.0, 11.0, 0.85, 1, 2.8),
            (38.0, 1.25, 0.1, 0.08, 120.0, 32.0, 10.0, 65.0, 0.0, 50000, 0.0004, 0.30, 0.78, 95.0, 0.44, 520.0, 9.0, 0.70, 0, 1.7),
            (55.0, 1.95, 6.2, 0.60, 450.0, 180.0, 12.0, 180.0, 900.0, 15, 0.0025, 0.42, 0.72, 65.0, 0.39, 440.0, 7.5, 0.60, 1, 3.5),
            (48.0, 1.65, 2.0, 0.18, 1050.0, 75.0, 28.0, 310.0, 3100.0, 250, 0.0009, 0.19, 0.85, 120.0, 0.51, 610.0, 5.5, 0.88, 1, 0.3),
        ]

        bins_l, mdot_l, hin_l, pnet_l, span_l, vel_l, exh_l, nnoz_l, jetd_l = [], [], [], [], [], [], [], [], []
        up_l, rh_l, bg_l, alb_l, cb_l, wnd_l, cf_l, loft_l, eps_l = [], [], [], [], [], [], [], [], []
        cpu_results = []

        for cfg in configs:
            (
                d_cmd, gsd, tail, mdot, hin, pnet, span, vel, exh, nnoz, jetd,
                up, rh, bg, alb, cb, wnd, cf, loft, eps,
            ) = cfg
            bins, _ = make_conserving_bins(1.0e15, d_cmd, gsd, tail, 650.0, 0.25)
            env = MarineEnvironment(
                updraft_ms=up,
                relative_humidity=rh,
                bg_nd_cm3=bg,
                base_albedo=alb,
                cloud_base_m=cb,
                mbl_wind_ms=wnd,
                exhaust_lofting=bool(loft),
            )
            cpu_res = simulate_sectional_plume_and_cloud(
                bin_rates_s=bins,
                m_dot_water_kg_s=mdot,
                net_power_kw=pnet,
                plume_span_m2=span,
                exit_velocity_ms=vel,
                exhaust_heat_remaining_kw=exh,
                env=env,
                spray_enthalpy_kj_kg=hin,
                n_nozzles=nnoz,
                jet_diam_m=jetd,
                cloud_fraction=cf,
                coag_eps_mult=eps,
            )
            cpu_results.append(cpu_res)

            bins_l.append(bins)
            mdot_l.append(mdot)
            hin_l.append(hin)
            pnet_l.append(pnet)
            span_l.append(span)
            vel_l.append(vel)
            exh_l.append(exh)
            nnoz_l.append(nnoz)
            jetd_l.append(jetd)
            up_l.append(up)
            rh_l.append(rh)
            bg_l.append(bg)
            alb_l.append(alb)
            cb_l.append(cb)
            wnd_l.append(wnd)
            cf_l.append(cf)
            loft_l.append(loft)
            eps_l.append(eps)

        batch_kw, batch_cop, batch_act = evaluate_mc_batch_native(
            bins_l, mdot_l, hin_l, pnet_l, span_l, vel_l, exh_l, nnoz_l, jetd_l,
            up_l, rh_l, bg_l, alb_l, cb_l, wnd_l, cf_l, loft_l, eps_l,
        )

        for idx, cpu_res in enumerate(cpu_results):
            with self.subTest(sample=idx):
                for name, cpu_val, gpu_val in (
                    ("kw_per_gw_cooling", cpu_res.kw_per_gw_cooling, batch_kw[idx]),
                    ("climate_leverage_cop", cpu_res.climate_leverage_cop, batch_cop[idx]),
                    ("kw_per_1e15_activated", cpu_res.kw_per_1e15_activated, batch_act[idx]),
                ):
                    rel_diff = abs(gpu_val - cpu_val) / max(1e-30, abs(cpu_val))
                    self.assertLess(
                        rel_diff,
                        1.0e-9,
                        f"{name} mismatch at idx={idx}: cpu={cpu_val:.12g}, batch={gpu_val:.12g}, rel_diff={rel_diff:.3e}",
                    )

    def test_ricou_spalding_coagulation_responds_to_n_nozzles_and_exit_velocity(self) -> None:
        """Fewer nozzles or slower exit velocity must yield strictly lower near-field `coag_survival_frac`."""
        bins, _ = make_conserving_bins(1.0e15, 50.0, 2.0, 8.0, 500.0, 0.25)

        res_few = simulate_sectional_plume_and_cloud(
            bins, 0.5, 100.0, 16.0, 200.0, 0.0, n_nozzles=10, jet_diam_m=0.0010
        )
        res_mid = simulate_sectional_plume_and_cloud(
            bins, 0.5, 100.0, 16.0, 200.0, 0.0, n_nozzles=100, jet_diam_m=0.0010
        )
        res_many = simulate_sectional_plume_and_cloud(
            bins, 0.5, 100.0, 16.0, 200.0, 0.0, n_nozzles=500, jet_diam_m=0.0010
        )
        self.assertLess(res_few.coag_survival_frac, res_mid.coag_survival_frac)
        self.assertLess(res_mid.coag_survival_frac, res_many.coag_survival_frac)

        res_slow = simulate_sectional_plume_and_cloud(
            bins, 0.5, 100.0, 16.0, 40.0, 0.0, n_nozzles=100, jet_diam_m=0.0010
        )
        res_med_v = simulate_sectional_plume_and_cloud(
            bins, 0.5, 100.0, 16.0, 150.0, 0.0, n_nozzles=100, jet_diam_m=0.0010
        )
        res_fast = simulate_sectional_plume_and_cloud(
            bins, 0.5, 100.0, 16.0, 350.0, 0.0, n_nozzles=100, jet_diam_m=0.0010
        )
        self.assertLess(res_slow.coag_survival_frac, res_med_v.coag_survival_frac)
        self.assertLess(res_med_v.coag_survival_frac, res_fast.coag_survival_frac)


class TestNozzleArchitecturesPhysics(unittest.TestCase):
    def test_harrison_2025_anchor_and_high_p_low_glr_bubbly_collapse(self) -> None:
        """Verify Harrison (2025) warm_effervescent anchor AND high-P low-GLR bubbly collapse exploit block."""
        ship = SHIP_SCENARIOS["electric_zero_heat"]
        anchor = evaluate_architecture(
            "warm_effervescent",
            {
                "air_p_mpa": 15.0,
                "glr": 1.0,
                "temp_c": 20.0,
                "orifice_um": 200.0,
                "l_over_d": 1.5,
                "softened": 0.0,
                "use_cyclone_cut": 0.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        self.assertGreaterEqual(anchor.p_total_kw, 380.0)
        self.assertLessEqual(anchor.p_total_kw, 460.0)
        self.assertAlmostEqual(anchor.d_dry_cmd_nm, 50.0, delta=4.0)
        self.assertAlmostEqual(anchor.gsd, 2.0, delta=0.08)

        bubbly_exploit = evaluate_architecture(
            "warm_effervescent",
            {
                "air_p_mpa": 20.7,
                "glr": 0.15,
                "temp_c": 20.0,
                "orifice_um": 200.0,
                "l_over_d": 1.5,
                "softened": 0.0,
                "use_cyclone_cut": 0.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        self.assertGreater(bubbly_exploit.p_total_kw, 1500.0)

    def test_steam_condensation_collapse_and_scaling_enforcement(self) -> None:
        """1.8 MPa steam at GLR=0.25 into 21 C unsoftened seawater must trigger collapse & scaling penalties."""
        ship = SHIP_SCENARIOS["container_2stroke_15mw"]
        fb = evaluate_architecture(
            "preheated_flow_blurring",
            {
                "d_orifice_um": 300.0,
                "dp_gas_mpa": 1.8,
                "glr": 0.25,
                "temp_c": 21.0,
                "use_steam": 1.0,
                "softened": 0.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        self.assertGreater(fb.stability_penalty, 2.0)
        self.assertGreater(fb.clog_risk, 4.5)

        ej = evaluate_architecture(
            "steam_ejector_flash",
            {
                "p_steam_mpa": 1.8,
                "glr_steam": 0.25,
                "water_temp_c": 21.0,
                "throat_um": 300.0,
                "softened": 0.0,
            },
            ship,
        )
        self.assertGreater(ej.stability_penalty, 2.0)
        self.assertGreater(ej.clog_risk, 4.5)

    def test_exact_first_law_steam_plume_enthalpy(self) -> None:
        """Steam at GLR=0.5, water 150 C must keep `spray_enthalpy_kj_kg < h_w + 0.5 * 500`."""
        ship = SHIP_SCENARIOS["container_2stroke_15mw"]
        h_w = seawater_enthalpy_kj_kg(150.0)
        upper_bound = h_w + 0.5 * 500.0

        fb = evaluate_architecture(
            "preheated_flow_blurring",
            {
                "d_orifice_um": 300.0,
                "dp_gas_mpa": 1.2,
                "glr": 0.5,
                "temp_c": 150.0,
                "use_steam": 1.0,
                "softened": 1.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        ej = evaluate_architecture(
            "steam_ejector_flash",
            {
                "p_steam_mpa": 1.2,
                "glr_steam": 0.5,
                "water_temp_c": 150.0,
                "throat_um": 300.0,
                "softened": 1.0,
            },
            ship,
        )
        for name, res in (("preheated_flow_blurring", fb), ("steam_ejector_flash", ej)):
            with self.subTest(arch=name):
                self.assertGreater(res.spray_enthalpy_kj_kg, h_w)
                self.assertLess(
                    res.spray_enthalpy_kj_kg,
                    upper_bound,
                    f"{name} spray_enthalpy_kj_kg={res.spray_enthalpy_kj_kg:.1f} >= {upper_bound:.1f}",
                )

    def test_tightened_one_stage_nf_anhydrite_scaling_ceiling(self) -> None:
        """`flash_delaval` with 1-stage NF at 190 C must exceed clog_risk 4.5, while 2-stage NF at 230 C stays <= 4.5."""
        ship = SHIP_SCENARIOS["container_2stroke_15mw"]
        nf1 = evaluate_architecture(
            "flash_delaval",
            {
                "temp_c": 190.0,
                "throat_um": 250.0,
                "area_ratio": 8.0,
                "div_half_angle_deg": 10.0,
                "p_over_psat": 1.2,
                "us_j_per_l": 0.0,
                "nf_stages": 1.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        nf2 = evaluate_architecture(
            "flash_delaval",
            {
                "temp_c": 230.0,
                "throat_um": 250.0,
                "area_ratio": 10.0,
                "div_half_angle_deg": 10.0,
                "p_over_psat": 1.2,
                "us_j_per_l": 0.0,
                "nf_stages": 2.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        self.assertGreater(nf1.clog_risk, 4.5)
        self.assertLessEqual(nf2.clog_risk, 4.5)

    def test_hard_manufacturability_tier_separation(self) -> None:
        """Verify strict Tier 1 (`cnc_dmls_cots`) vs Tier 2 (`exotic_membrane_micro`, `cleanroom_mems`) separation."""
        ship = SHIP_SCENARIOS["container_2stroke_15mw"]

        mem = evaluate_architecture(
            "cots_membrane_rayleigh",
            {
                "liq_p_mpa": 4.0,
                "pore_um": 0.9,
                "blend_ratio": 4.0,
                "crossflow_vel_ms": 0.8,
                "recovery_frac": 0.5,
                "temp_c": 35.0,
            },
            ship,
        )
        self.assertEqual(mem.mfg_tier, "exotic_membrane_micro")
        self.assertNotEqual(mem.mfg_tier, "cnc_dmls_cots")

        mems = evaluate_architecture(
            "crossflow_rayleigh",
            {
                "liq_p_mpa": 18.0,
                "pore_um": 0.9,
                "blend_ratio": 4.0,
                "crossflow_vel_ms": 0.8,
                "recovery_frac": 0.5,
                "temp_c": 35.0,
                "piezo_lock": 0.5,
            },
            ship,
        )
        self.assertEqual(mems.mfg_tier, "cleanroom_mems")

        rugged_cases = [
            (
                "flash_delaval",
                {
                    "temp_c": 230.0,
                    "throat_um": 260.0,
                    "area_ratio": 10.0,
                    "div_half_angle_deg": 10.0,
                    "p_over_psat": 1.2,
                    "us_j_per_l": 0.0,
                    "nf_stages": 2.0,
                },
            ),
            (
                "hot_ro_flash",
                {
                    "ro_temp_c": 250.0,
                    "blend_ratio": 4.0,
                    "throat_um": 260.0,
                    "area_ratio": 10.0,
                    "mix_l_over_d": 6.0,
                    "us_j_per_l": 0.0,
                },
            ),
            (
                "steam_ejector_flash",
                {
                    "p_steam_mpa": 1.8,
                    "glr_steam": 0.90,
                    "water_temp_c": 190.0,
                    "throat_um": 900.0,
                    "softened": 1.0,
                },
            ),
            (
                "hybrid_flash_effervescent",
                {
                    "temp_c": 240.0,
                    "air_p_mpa": 3.5,
                    "glr": 0.10,
                    "throat_um": 400.0,
                    "area_ratio": 10.0,
                    "nf_stages": 2.0,
                },
            ),
            (
                "preheated_flow_blurring",
                {
                    "d_orifice_um": 900.0,  # H = 0.25*D = 225 um >= 150 um rugged CNC/DMLS!
                    "dp_gas_mpa": 4.2,
                    "glr": 0.90,
                    "temp_c": 165.0,
                    "use_steam": 0.0,
                    "softened": 1.0,
                },
            ),
            (
                "warm_effervescent",
                {
                    "air_p_mpa": 12.0,
                    "glr": 0.85,
                    "temp_c": 140.0,
                    "orifice_um": 240.0,
                    "l_over_d": 1.5,
                    "softened": 1.0,
                },
            ),
        ]
        for arch, params in rugged_cases:
            with self.subTest(arch=arch):
                res = evaluate_architecture(arch, params, ship)
                min_req = 150.0 if arch == "preheated_flow_blurring" else 220.0
                self.assertGreaterEqual(res.min_orifice_um, min_req)
                self.assertEqual(res.mfg_tier, "cnc_dmls_cots")

        # Sub-150 um Flow-Blurring coaxial gap (D=300 um -> H=75 um) must NOT pass as Tier 1 CNC/DMLS
        fb_tiny_gap = evaluate_architecture(
            "preheated_flow_blurring",
            {"d_orifice_um": 300.0, "dp_gas_mpa": 1.5, "glr": 0.85, "temp_c": 100.0, "use_steam": 0.0, "softened": 1.0},
            ship,
        )
        self.assertAlmostEqual(fb_tiny_gap.min_orifice_um, 75.0, places=3)
        self.assertNotEqual(fb_tiny_gap.mfg_tier, "cnc_dmls_cots")

    def test_round3_critic_physics_regressions(self) -> None:
        """Verify Round 3 Critic fixes: mass-ratio GLR energy, air-seeded bell velocity, and CaCO3 68-95 C."""
        s2 = SHIP_SCENARIOS["diesel_2stroke_waste_heat"]
        sel = SHIP_SCENARIOS["electric_zero_heat"]

        # 1. Low-GLR pneumatic free-lunch killed: GLR=0.34 at 12.6 MPa, 85 C cannot drop below 240 kW
        low_glr = evaluate_architecture(
            "warm_effervescent",
            {"air_p_mpa": 12.6, "glr": 0.34, "temp_c": 85.0, "orifice_um": 150.0, "l_over_d": 1.5, "softened": 1.0, "use_heat_pump": 1.0},
            sel,
        )
        self.assertGreater(low_glr.p_total_kw, 240.0)

        # 2. Air-seeded flash diverging-bell velocity must accelerate (>150 m/s, not collapse to 39 m/s!)
        hyb = evaluate_architecture(
            "hybrid_flash_effervescent",
            {"temp_c": 252.0, "air_p_mpa": 4.3, "glr": 0.19, "throat_um": 300.0, "area_ratio": 12.0, "nf_stages": 2.0},
            s2,
        )
        self.assertGreater(hyb.exit_velocity_ms, 150.0)

        # 3. Raw unsoftened seawater at 90 C must incur CaCO3 alkaline scaling (scaling_risk > 1.5)
        raw90 = evaluate_architecture(
            "warm_effervescent",
            {"air_p_mpa": 10.0, "glr": 0.80, "temp_c": 90.0, "orifice_um": 200.0, "l_over_d": 1.5, "softened": 0.0},
            s2,
        )
        self.assertGreater(raw90.scaling_risk, 1.5)

    def test_round4_critic_physics_and_optimizer_regressions(self) -> None:
        """Verify all 5 Round 4 Critic regression checks."""
        from mcb_sim.nozzle_sim import _solve_1d_dem_flash_nozzle
        from mcb_sim.global_opt import _eval_weather_robust

        s2 = SHIP_SCENARIOS["diesel_2stroke_waste_heat"]
        s4 = SHIP_SCENARIOS["diesel_4stroke_waste_heat"]
        sel = SHIP_SCENARIOS["electric_zero_heat"]

        # 1. DEM exit velocity strictly obeys 2nd-law isentropic ceiling across 150-345 C & GLR 0-0.40
        for tc in (150.0, 220.0, 258.0, 320.0):
            for glr in (0.0, 0.12, 0.35):
                p_in = max(2.0, saturation_pressure_mpa(tc) * 1.20)
                dem = _solve_1d_dem_flash_nozzle(tc, p_in, 240.0, 12.0, 10.0, 0.0, glr)
                self.assertLessEqual(dem["u_exit_ms"], dem["u_isen_max_ms"] + 1e-6)
                if tc == 150.0 and glr == 0.0:
                    self.assertLess(dem["u_exit_ms"], 180.0)

        # 2. hybrid_flash_effervescent has NO air_p_mpa ghost complexity bypass & incurs hot-O2 penalty
        h_lo = evaluate_architecture(
            "hybrid_flash_effervescent",
            {"temp_c": 240.0, "air_p_mpa": 0.5, "p_over_psat": 1.15, "glr": 0.10, "throat_um": 240.0, "area_ratio": 11.0, "nf_stages": 2.0},
            s2,
        )
        h_hi = evaluate_architecture(
            "hybrid_flash_effervescent",
            {"temp_c": 240.0, "air_p_mpa": 3.0, "p_over_psat": 1.15, "glr": 0.10, "throat_um": 240.0, "area_ratio": 11.0, "nf_stages": 2.0},
            s2,
        )
        self.assertAlmostEqual(h_lo.complexity, h_hi.complexity, places=6)
        f_ref = evaluate_architecture(
            "flash_delaval",
            {"temp_c": 240.0, "throat_um": 240.0, "area_ratio": 11.0, "div_half_angle_deg": 10.0, "p_over_psat": 1.15, "us_j_per_l": 0.0, "nf_stages": 2.0},
            s2,
        )
        self.assertGreater(h_lo.complexity, f_ref.complexity + 0.7)

        # 3. warm_effervescent is C0-continuous across 102.0 C and complexity strictly increases 15 -> 22 MPa
        w_below = evaluate_architecture(
            "warm_effervescent",
            {"air_p_mpa": 15.0, "glr": 0.85, "temp_c": 101.9, "orifice_um": 180.0, "l_over_d": 1.5, "softened": 1.0},
            sel,
        )
        w_above = evaluate_architecture(
            "warm_effervescent",
            {"air_p_mpa": 15.0, "glr": 0.85, "temp_c": 102.1, "orifice_um": 180.0, "l_over_d": 1.5, "softened": 1.0},
            sel,
        )
        self.assertLess(abs(w_above.salinity_pct - w_below.salinity_pct), 0.05)
        w_22 = evaluate_architecture(
            "warm_effervescent",
            {"air_p_mpa": 22.0, "glr": 0.85, "temp_c": 102.0, "orifice_um": 180.0, "l_over_d": 1.5, "softened": 1.0},
            sel,
        )
        self.assertGreater(w_22.complexity, w_below.complexity + 0.4)

        # 4. _eval_weather_robust computes true 5-point weather mean/worst even if adverse corner fails
        hot_ro_edge = {
            "ro_temp_c": 320.0, "blend_ratio": 6.5, "throat_um": 230.0,
            "area_ratio": 15.0, "mix_l_over_d": 7.0, "us_j_per_l": 0.0,
        }
        _, feas, _adv_feas, res0, mean_v, worst_v = _eval_weather_robust("hot_ro_flash", hot_ro_edge, s4)
        if feas:
            self.assertGreater(worst_v, res0.cloud.kw_per_gw_cooling)
            self.assertNotAlmostEqual(mean_v, res0.cloud.kw_per_gw_cooling, places=2)

        # 5. flash_delaval enforces subcooling safety margin (<1.15 -> stability_penalty > 0) & US baseline power
        f_lowsub = evaluate_architecture(
            "flash_delaval",
            {"temp_c": 280.0, "throat_um": 220.0, "area_ratio": 14.0, "div_half_angle_deg": 8.0, "p_over_psat": 1.08, "us_j_per_l": 0.0, "nf_stages": 2.0},
            s4,
        )
        self.assertGreater(f_lowsub.stability_penalty, 1.0)
        f_us = evaluate_architecture(
            "flash_delaval",
            {"temp_c": 280.0, "throat_um": 220.0, "area_ratio": 14.0, "div_half_angle_deg": 8.0, "p_over_psat": 1.18, "us_j_per_l": 100.0, "nf_stages": 2.0},
            s4,
        )
        f_nous = evaluate_architecture(
            "flash_delaval",
            {"temp_c": 280.0, "throat_um": 220.0, "area_ratio": 14.0, "div_half_angle_deg": 8.0, "p_over_psat": 1.18, "us_j_per_l": 0.0, "nf_stages": 2.0},
            s4,
        )
        self.assertGreater(f_us.p_aux_kw - f_nous.p_aux_kw, 3.0)

    def test_reversed_smoothstep_regression_smaller_pores_harder(self) -> None:
        """Smaller pores (0.5 um vs 1.2 um) must strictly increase clog_risk & complexity on membrane & MEMS."""
        ship = SHIP_SCENARIOS["electric_zero_heat"]

        base_mem = {
            "liq_p_mpa": 5.5,
            "blend_ratio": 3.0,
            "crossflow_vel_ms": 0.6,
            "recovery_frac": 0.5,
            "temp_c": 30.0,
        }
        mem_small = evaluate_architecture("cots_membrane_rayleigh", {**base_mem, "pore_um": 0.5}, ship)
        mem_large = evaluate_architecture("cots_membrane_rayleigh", {**base_mem, "pore_um": 1.2}, ship)
        self.assertGreater(mem_small.clog_risk, mem_large.clog_risk)
        self.assertGreater(mem_small.complexity, mem_large.complexity)

        base_mems = {
            "liq_p_mpa": 24.0,
            "blend_ratio": 3.0,
            "crossflow_vel_ms": 0.6,
            "recovery_frac": 0.5,
            "temp_c": 30.0,
            "piezo_lock": 0.5,
        }
        mems_small = evaluate_architecture("crossflow_rayleigh", {**base_mems, "pore_um": 0.5}, ship)
        mems_large = evaluate_architecture("crossflow_rayleigh", {**base_mems, "pore_um": 1.2}, ship)
        self.assertGreater(mems_small.clog_risk, mems_large.clog_risk)
        self.assertGreater(mems_small.complexity, mems_large.complexity)
        self.assertGreater(mems_small.p_aux_kw, mems_large.p_aux_kw)

    def test_cyclone_water_drainage_conservation(self) -> None:
        """Cyclone sump drainage on `warm_effervescent` must keep plume water mass < 0.5 * feed water mass."""
        ship = SHIP_SCENARIOS["container_2stroke_15mw"]
        base_params = {
            "air_p_mpa": 10.0,
            "glr": 0.8,
            "temp_c": 120.0,
            "orifice_um": 200.0,
            "l_over_d": 1.5,
            "softened": 1.0,
            "use_heat_pump": 0.0,
        }
        no_cyc = evaluate_architecture("warm_effervescent", {**base_params, "use_cyclone_cut": 0.0}, ship)
        with_cyc = evaluate_architecture("warm_effervescent", {**base_params, "use_cyclone_cut": 1.0}, ship)

        self.assertAlmostEqual(no_cyc.m_dot_plume_kg_s, no_cyc.m_dot_water_kg_s, places=9)
        self.assertGreater(with_cyc.m_dot_plume_kg_s, 0.0)
        self.assertLess(with_cyc.m_dot_plume_kg_s, with_cyc.m_dot_water_kg_s * 0.5)


class TestMonteCarloSensitivity(unittest.TestCase):
    def test_monte_carlo_quantiles_and_feasibility_bounds(self) -> None:
        """`run_monte_carlo_sensitivity` (n_samples=64) must return ordered quantiles and valid feasibility %."""
        ship = SHIP_SCENARIOS["container_2stroke_15mw"]
        design = evaluate_architecture(
            "flash_delaval",
            {
                "temp_c": 230.0,
                "throat_um": 260.0,
                "area_ratio": 10.0,
                "div_half_angle_deg": 10.0,
                "p_over_psat": 1.2,
                "us_j_per_l": 0.0,
                "nf_stages": 2.0,
                "use_heat_pump": 0.0,
            },
            ship,
        )
        p10, p50, p90, p95, act50, mc_feas_pct = run_monte_carlo_sensitivity(
            design, ship, n_samples=64, seed=2026
        )
        for val in (p10, p50, p90, p95, act50, mc_feas_pct):
            self.assertTrue(math.isfinite(val))
        self.assertGreater(p10, 0.0)
        self.assertLessEqual(p10, p50)
        self.assertLessEqual(p50, p90)
        self.assertLessEqual(p90, p95)
        self.assertGreater(act50, 0.0)
        self.assertGreaterEqual(mc_feas_pct, 0.0)
        self.assertLessEqual(mc_feas_pct, 100.0)

        # Verify deterministic reproducibility with the same seed
        res2 = run_monte_carlo_sensitivity(design, ship, n_samples=64, seed=2026)
        self.assertEqual((p10, p50, p90, p95, act50, mc_feas_pct), res2)

    def test_steam_mvr_topping_heat_pump_first_and_second_law(self) -> None:
        """2-stroke Steam-MVR topping heat pump must cut electric trim, draw extra exhaust, and add complexity."""
        ship = SHIP_SCENARIOS["diesel_2stroke_waste_heat"]
        base_p = {
            "temp_c": 282.0, "throat_um": 220.0, "area_ratio": 14.4,
            "div_half_angle_deg": 6.0, "p_over_psat": 1.45, "us_j_per_l": 0.0,
            "nf_stages": 2.0, "use_heat_pump": 0.0, "use_mvr_hp": 0.0,
        }
        mvr_p = dict(base_p, use_mvr_hp=1.0)
        r_res = evaluate_architecture("flash_delaval", base_p, ship)
        r_mvr = evaluate_architecture("flash_delaval", mvr_p, ship)
        self.assertLess(r_mvr.p_total_kw, r_res.p_total_kw * 0.65)
        self.assertGreater(r_mvr.p_thermal_free_kw, r_res.p_thermal_free_kw + 50.0)
        self.assertLess(r_mvr.exhaust_heat_remaining_kw, r_res.exhaust_heat_remaining_kw - 50.0)
        self.assertGreater(r_mvr.complexity, r_res.complexity + 0.70)


if __name__ == "__main__":
    unittest.main()
