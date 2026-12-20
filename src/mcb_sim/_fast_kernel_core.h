// Single-source 40-bin sectional aerosol coagulation, Stokes fallout, 1st-law buoyancy,
// and iterative Abdul-Razzak & Ghan Köhler activation kernel.
// Included by both CPU C++17 OpenMP (_fast_kernel.cpp) and NVRTC CUDA GPU (_fast_kernel_cuda.cpp).

#ifndef MCB_FAST_KERNEL_CORE_H
#define MCB_FAST_KERNEL_CORE_H

#ifdef __CUDACC_RTC__
#define HD __device__
typedef long long mcb_int64;
#else
#include <math.h>
#include <stdint.h>
#define HD
typedef int64_t mcb_int64;
#endif

static constexpr int NB = 40;
static constexpr double D_MIN_NM = 10.0;
static constexpr double D_MAX_NM = 20000.0;
static constexpr double PI_VAL = 3.14159265358979323846;
static constexpr double K_BOLTZ = 1.380649e-23;
static constexpr double T_MBL_K = 293.15;
static constexpr double MU_AIR = 1.81e-5;
static constexpr double LAMBDA_AIR = 6.6e-8;
static constexpr double RHO_W = 1000.0;
static constexpr double G_ACC = 9.81;
static constexpr double KAPPA_NACL = 1.28;
static constexpr double SOLAR_TOA = 340.0;
static constexpr double ATM_TRANS = 0.70;
static constexpr double EARTH_AREA = 5.10e14;
static constexpr double IMO_FORCING = 0.139;

struct KernelTables {
    double d_center_nm[NB];
    double v_center_nm3[NB];
    int merge_lo[NB][NB];
    double merge_f_lo[NB][NB];
    int usable[NB];
    int initialized;
};

HD static inline double dmax(double a, double b) { return (a > b) ? a : b; }
HD static inline double dmin(double a, double b) { return (a < b) ? a : b; }

HD static inline double cunningham(double d_m) {
    double kn = 2.0 * LAMBDA_AIR / dmax(1e-10, d_m);
    return 1.0 + kn * (1.257 + 0.40 * exp(-1.10 / dmax(1e-6, kn)));
}

HD static inline double kohler_dcrit_nm(double s_pct) {
    double s = dmax(1e-4, s_pct / 100.0);
    const double a = 2.1e-9;
    double d_m = cbrt((4.0 * a * a * a) / (27.0 * KAPPA_NACL * s * s));
    return dmax(12.0, dmin(500.0, d_m * 1e9));
}

HD static void eval_single_sectional(
    const KernelTables& tbl,
    const double* bin_rates_in,
    double m_dot_water_kg_s,
    double spray_enthalpy_kj_kg,
    double net_power_kw,
    double plume_span_m2,
    double exit_vel_ms,
    double exhaust_rem_kw,
    mcb_int64 n_nozzles,
    double jet_diam_m,
    double updraft_ms,
    double rh,
    double bg_nd_cm3,
    double base_albedo,
    double cloud_base_m,
    double mbl_wind_ms,
    double cloud_fraction,
    int exhaust_lofting,
    double coag_eps_mult,
    int enable_fallout,
    double* out
) {
    double rates[NB];
    double emitted_total = 0.0;
    double emitted_usable = 0.0;
    for (int i = 0; i < NB; ++i) {
        rates[i] = dmax(0.0, bin_rates_in[i]);
        emitted_total += rates[i];
        if (tbl.usable[i]) emitted_usable += rates[i];
    }

    const double rh_c = dmax(0.50, dmin(0.985, rh));
    const double gf = cbrt(1.0 + KAPPA_NACL * rh_c / (1.0 - rh_c));
    double dw[NB], diff[NB], c_bar[NB], g_fuchs[NB], v_settle[NB];
    for (int i = 0; i < NB; ++i) {
        dw[i] = (tbl.d_center_nm[i] * 1e-9) * gf;
        double cc = cunningham(dw[i]);
        diff[i] = (K_BOLTZ * T_MBL_K * cc) / (3.0 * PI_VAL * MU_AIR * dw[i]);
        double mass_p = (PI_VAL / 6.0) * dw[i] * dw[i] * dw[i] * RHO_W;
        c_bar[i] = sqrt((8.0 * K_BOLTZ * T_MBL_K) / (PI_VAL * dmax(1e-26, mass_p)));
        double l_i = (8.0 * diff[i]) / (PI_VAL * dmax(1e-6, c_bar[i]));
        double dl = dw[i] + l_i;
        g_fuchs[i] = (dl * dl * dl - pow(dw[i] * dw[i] + l_i * l_i, 1.5)) / (3.0 * dw[i] * l_i) - dw[i];
        v_settle[i] = (RHO_W * G_ACC * dw[i] * dw[i] * cc) / (18.0 * MU_AIR);
    }

    // Two-stage plume dispersion (Ricou-Spalding N-jet near-field -> manifold MBL plume)
    const double a_span = dmax(4.0, plume_span_m2);
    const double n_noz_eff = dmax(1.0, static_cast<double>(n_nozzles));
    const double n_jets_indep = (n_noz_eff > 4000.0) ? (4000.0 + sqrt(n_noz_eff - 4000.0)) : n_noz_eff;
    const double d_jet = dmax(1.5e-4, dmin(8.0e-3, jet_diam_m));
    const double u_e = dmax(15.0, dmin(450.0, exit_vel_ms));
    const double v_plume0 = dmax(5.0, dmin(40.0, dmax(mbl_wind_ms, u_e * 0.18)));
    const double q_air_span = a_span * v_plume0;
    const double tau_dil = dmax(0.8, sqrt(a_span) / dmax(1.0, mbl_wind_ms * 0.35));

    const double s_pitch = sqrt(a_span / n_jets_indep);
    const double t_merge = dmax(0.015, dmin(0.80, s_pitch / (0.22 * u_e)));
    const double nu_air = MU_AIR / 1.225;

    static constexpr int N_STEPS = 17;
    const double t_grid[N_STEPS + 1] = {
        0.0005, 0.0015, 0.004, 0.010, 0.025, 0.060, 0.15, 0.35, 0.80, 1.8, 4.0, 10.0, 22.0, 45.0, 80.0, 115.0, 148.0, 180.0
    };
    double fallout_usable = 0.0;

    // Precompute Fuchs-corrected Brownian & Saffman-Turner geometric kernels ONCE per call
    // (10x faster on CPU L1 cache and avoids 200k redundant sqrt/div ops per GPU thread!)
    double k_brown[NB][NB];
    double k_turb_g[NB][NB];
    for (int i = 0; i < NB; ++i) {
        for (int j = i; j < NB; ++j) {
            double dij = dw[i] + dw[j];
            double Dij = diff[i] + diff[j];
            double gij = sqrt(g_fuchs[i] * g_fuchs[i] + g_fuchs[j] * g_fuchs[j]);
            double cij = sqrt(c_bar[i] * c_bar[i] + c_bar[j] * c_bar[j]);
            double beta = 1.0 / (dij / (dij + 2.0 * gij) + (8.0 * Dij) / dmax(1e-9, cij * dij));
            double kb = 2.0 * PI_VAL * dij * Dij * beta;
            double r_sum = 0.5 * dij;
            double kt = 1.3 * r_sum * r_sum * r_sum;
            k_brown[i][j] = k_brown[j][i] = kb;
            k_turb_g[i][j] = k_turb_g[j][i] = kt;
        }
    }

    for (int st = 0; st < N_STEPS; ++st) {
        double t0 = t_grid[st], t1 = t_grid[st + 1];
        double tm = 0.5 * (t0 + t1);
        double dt = t1 - t0;

        // Ricou-Spalding cumulative entrained air across N independent jets (NO premature ambient leak!):
        // Q_jets(t) grows smoothly until jets fill the manifold span Q_air_span, then MBL dilution takes over.
        double q_jets = n_jets_indep * (0.25 * PI_VAL * d_jet * d_jet * u_e + 0.32 * d_jet * u_e * u_e * tm);
        double q_near = dmax(0.05, q_jets);
        double merge_f = q_near / (q_near + q_air_span);
        double dil_far = pow(1.0 + tm / tau_dil, 1.45);
        // Smooth harmonic join (min-like) into span flow, then MBL far-field expansion
        double q_air = (q_near / (1.0 + q_near / q_air_span)) * dil_far;
        double inv_q = 1.0 / q_air;
        double h_plume = dmax(2.0, sqrt(a_span) * sqrt(dil_far));

        // Real turbulent jet-core dissipation eps ~ 0.04 * u_e^3 / x(t) decaying as jets merge into MBL
        double x_jet = dmax(d_jet * 2.0, 0.35 * u_e * tm);
        double eps_core = dmin(2.0e5, (0.04 * u_e * u_e * u_e) / x_jet) * coag_eps_mult;
        double eps_turb = eps_core * (1.0 - merge_f) * (1.0 - merge_f) + (0.08 * coag_eps_mult) / (1.0 + tm / 6.0);
        double shear_pref = sqrt(dmax(0.0, eps_turb) / nu_air);

        double max_loss_rate = 0.0;
        for (int i = 0; i < NB; ++i) {
            if (rates[i] * inv_q < 1e3) continue;
            double loss_i = 0.0;
            for (int j = 0; j < NB; ++j) {
                double cj = rates[j] * inv_q;
                if (cj < 1e3) continue;
                loss_i += (k_brown[i][j] + shear_pref * k_turb_g[i][j]) * cj;
            }
            if (loss_i > max_loss_rate) max_loss_rate = loss_i;
        }
        int n_sub = static_cast<int>(ceil(max_loss_rate * dt / 0.20));
        if (n_sub < 1) n_sub = 1;
        if (n_sub > 16) n_sub = 16;
        double dt_sub = dt / n_sub;

        for (int sub = 0; sub < n_sub; ++sub) {
            double total_out[NB];
            for (int i = 0; i < NB; ++i) total_out[i] = 0.0;

            for (int i = 0; i < NB; ++i) {
                double ci = rates[i] * inv_q;
                if (ci < 1e3) continue;
                for (int j = i; j < NB; ++j) {
                    double cj = rates[j] * inv_q;
                    if (cj < 1e3) continue;
                    double kij = k_brown[i][j] + shear_pref * k_turb_g[i][j];
                    double col_s = ((i == j) ? (0.5 * kij * ci * cj) : (kij * ci * cj)) * q_air * dt_sub;
                    if (col_s <= 0.0) continue;
                    if (i == j) {
                        total_out[i] += 2.0 * col_s;
                    } else {
                        total_out[i] += col_s;
                        total_out[j] += col_s;
                    }
                }
            }

            double scale_bin[NB];
            for (int i = 0; i < NB; ++i) {
                double cap = 0.45 * rates[i];
                scale_bin[i] = (total_out[i] > cap && total_out[i] > 0.0) ? (cap / total_out[i]) : 1.0;
            }

            double delta[NB];
            for (int i = 0; i < NB; ++i) delta[i] = 0.0;

            for (int i = 0; i < NB; ++i) {
                double ci = rates[i] * inv_q;
                if (ci < 1e3) continue;
                for (int j = i; j < NB; ++j) {
                    double cj = rates[j] * inv_q;
                    if (cj < 1e3) continue;
                    double kij = k_brown[i][j] + shear_pref * k_turb_g[i][j];
                    double col_s = ((i == j) ? (0.5 * kij * ci * cj) : (kij * ci * cj)) * q_air * dt_sub;
                    if (col_s <= 0.0) continue;
                    col_s *= dmin(scale_bin[i], scale_bin[j]);
                    if (i == j) {
                        delta[i] -= 2.0 * col_s;
                    } else {
                        delta[i] -= col_s;
                        delta[j] -= col_s;
                    }
                    int k_lo = tbl.merge_lo[i][j];
                    double f_lo = tbl.merge_f_lo[i][j];
                    if (k_lo >= NB - 1) {
                        double v_ratio = (tbl.v_center_nm3[i] + tbl.v_center_nm3[j]) / tbl.v_center_nm3[NB - 1];
                        delta[NB - 1] += col_s * v_ratio;
                    } else {
                        delta[k_lo] += col_s * f_lo;
                        delta[k_lo + 1] += col_s * (1.0 - f_lo);
                    }
                }
            }
            for (int i = 0; i < NB; ++i) {
                rates[i] = dmax(0.0, rates[i] + delta[i]);
            }
        }

        if (enable_fallout) {
            for (int i = 0; i < NB; ++i) {
                if (rates[i] <= 0.0) continue;
                double f_fall = 1.0 - exp(-(v_settle[i] * dt) / h_plume);
                double lost = rates[i] * f_fall;
                if (tbl.usable[i]) fallout_usable += lost;
                rates[i] -= lost;
            }
        }
    }

    double post_coag_usable = 0.0;
    double post_coag_vol_nm3 = 0.0;
    for (int i = 0; i < NB; ++i) {
        if (tbl.usable[i]) post_coag_usable += rates[i];
        post_coag_vol_nm3 += rates[i] * tbl.v_center_nm3[i];
    }
    double coag_survival = dmax(0.03, dmin(1.0, (post_coag_usable + fallout_usable) / dmax(1.0, emitted_usable)));
    double fallout_frac = dmax(0.0, dmin(0.95, fallout_usable / dmax(1.0, emitted_usable)));

    // 1st-Law Evaporative Cooling
    double net_latent_kj_kg = dmax(0.0, 2454.0 - dmax(0.0, spray_enthalpy_kj_kg));
    double evap_cooling_kw = m_dot_water_kg_s * net_latent_kj_kg;
    double exhaust_credit_kw = exhaust_lofting ? dmin(evap_cooling_kw * 0.85, dmax(0.0, exhaust_rem_kw) * 0.55) : 0.0;
    double net_cooling_kw = dmax(0.0, evap_cooling_kw - exhaust_credit_kw);

    double rh_factor = pow(dmax(0.25, (1.0 - rh) / 0.20), 0.25);
    double buoy_ratio = (net_cooling_kw * rh_factor) /
        (4500.0 * dmax(0.3, updraft_ms / 0.35) * sqrt(dmin(200.0, dmax(6.0, a_span)) / 12.0));
    double buoyancy_loft = dmax(0.18, dmin(0.97, 1.0 / (1.0 + 0.35 * pow(buoy_ratio, 1.3))));

    double cb_rates[NB];
    for (int i = 0; i < NB; ++i) cb_rates[i] = rates[i] * buoyancy_loft;

    // 12 h plume track diluted across full MBL inversion depth (cloud_base_m + 350 m ~ 850 m)
    const double res_s = 12.0 * 3600.0;
    const double plume_area = 1.8e9;
    const double mbl_depth_m = cloud_base_m + 350.0;
    const double plume_vol_cm3 = plume_area * mbl_depth_m * 1e6;
    double added_cm3[NB];
    for (int i = 0; i < NB; ++i) added_cm3[i] = (cb_rates[i] * res_s) / plume_vol_cm3;

    // 8-iteration fixed-point Abdul-Razzak & Ghan S_max solver
    const double bg_sink = bg_nd_cm3 * 80.0;
    double s_max = 0.25;
    double d_crit = kohler_dcrit_nm(s_max);
    for (int it = 0; it < 8; ++it) {
        double seeded_sink = 0.0;
        for (int i = 0; i < NB; ++i) {
            double d = tbl.d_center_nm[i];
            if (d >= d_crit) {
                seeded_sink += added_cm3[i] * d * (d > 300.0 ? 1.85 : 1.0);
            } else if (d > 200.0) {
                seeded_sink += 0.35 * added_cm3[i] * d;
            }
        }
        double sink_ratio = (bg_sink + seeded_sink) / dmax(1000.0, 80.0 * 80.0);
        double s_next = dmax(0.04, dmin(0.85, 0.30 * pow(updraft_ms / 0.35, 0.72) / pow(sink_ratio, 0.38)));
        s_max = 0.5 * s_max + 0.5 * s_next;
        d_crit = kohler_dcrit_nm(s_max);
    }

    double activated_rate = 0.0;
    double surviving_total = 0.0;
    double n_gccn_cm3 = 0.0;
    for (int i = 0; i < NB; ++i) {
        double d = tbl.d_center_nm[i];
        surviving_total += cb_rates[i];
        if (d >= d_crit && d <= 600.0) activated_rate += cb_rates[i];
        if (d > 600.0) n_gccn_cm3 += added_cm3[i];
    }
    double giant_frac = (surviving_total > 0.0) ? dmin(1.0, (n_gccn_cm3 * plume_vol_cm3 / res_s) / surviving_total) : 0.0;

    double delta_nd = (activated_rate * res_s) / plume_vol_cm3;
    double nd_pert = bg_nd_cm3 + delta_nd / (1.0 + 0.0022 * delta_nd);

    double delta_albedo = (base_albedo * (1.0 - base_albedo) / 3.0) * log(dmax(1.0, nd_pert / dmax(10.0, bg_nd_cm3)));
    double drizzle_factor = 1.0 - 0.42 * (n_gccn_cm3 / (n_gccn_cm3 + 0.35));
    delta_albedo = dmax(0.0, delta_albedo * drizzle_factor);

    double local_forcing = SOLAR_TOA * ATM_TRANS * cloud_fraction * delta_albedo;
    double cooling_mw = (local_forcing * plume_area) / 1e6;
    double cooling_gw = dmax(1e-6, cooling_mw / 1000.0);

    double kw_per_gw = net_power_kw / cooling_gw;
    double kw_per_1e15_act = net_power_kw * (1e15 / dmax(1e9, activated_rate));
    double cop = (cooling_mw * 1000.0) / dmax(0.5, net_power_kw);
    double target_cool_mw = (IMO_FORCING * EARTH_AREA) / 1e6;
    double fleet_mw = (target_cool_mw / dmax(1e-3, cooling_mw)) * net_power_kw / 1000.0;

    out[0] = emitted_total;
    out[1] = emitted_usable;
    out[2] = post_coag_usable;
    out[3] = coag_survival;
    out[4] = fallout_frac;
    out[5] = buoyancy_loft;
    out[6] = evap_cooling_kw;
    out[7] = exhaust_credit_kw;
    out[8] = s_max;
    out[9] = d_crit;
    out[10] = activated_rate;
    out[11] = activated_rate / dmax(1.0, emitted_usable);
    out[12] = giant_frac;
    out[13] = nd_pert;
    out[14] = delta_albedo;
    out[15] = cooling_mw;
    out[16] = kw_per_gw;
    out[17] = kw_per_1e15_act;
    out[18] = cop;
    out[19] = fleet_mw;
    out[20] = post_coag_vol_nm3;
}

#endif // MCB_FAST_KERNEL_CORE_H
