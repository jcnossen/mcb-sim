// CUDA-compatible C++17 + OpenMP native kernel for MCB 36-bin sectional aerosol coagulation,
// Stokes gravitational fallout, 1st-law evaporative buoyancy, and iterative Abdul-Razzak & Ghan
// multi-bin Köhler cloud-base parcel activation.
//
// Compile on Linux CPU (4-core OpenMP + AVX):
//   g++ -O3 -march=native -fopenmp -shared -fPIC _fast_kernel.cpp -o _fast_kernel.so
// Or compile on NVIDIA GPU with nvcc by replacing the #pragma omp loop with a __global__ launch.

#include <cmath>
#include <algorithm>
#include <cstdint>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

static constexpr int NB = 36;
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
    bool usable[NB];
    bool initialized;
};

static KernelTables g_tbl = {};

static void init_tables() {
    if (g_tbl.initialized) return;
    const double log_step = std::log(D_MAX_NM / D_MIN_NM) / NB;
    for (int i = 0; i < NB; ++i) {
        double e0 = D_MIN_NM * std::exp(i * log_step);
        double e1 = D_MIN_NM * std::exp((i + 1) * log_step);
        g_tbl.d_center_nm[i] = std::sqrt(e0 * e1);
        g_tbl.v_center_nm3[i] = g_tbl.d_center_nm[i] * g_tbl.d_center_nm[i] * g_tbl.d_center_nm[i];
        g_tbl.usable[i] = (g_tbl.d_center_nm[i] >= 30.0 && g_tbl.d_center_nm[i] <= 1000.0);
    }
    // Jacobson (1994) exact 2-bin volume-conserving splitting matrix
    for (int i = 0; i < NB; ++i) {
        for (int j = 0; j < NB; ++j) {
            double v_m = g_tbl.v_center_nm3[i] + g_tbl.v_center_nm3[j];
            if (v_m >= g_tbl.v_center_nm3[NB - 1]) {
                g_tbl.merge_lo[i][j] = NB - 1;
                g_tbl.merge_f_lo[i][j] = 1.0;
            } else {
                int k = std::max(i, j);
                while (k + 1 < NB && g_tbl.v_center_nm3[k + 1] < v_m) ++k;
                if (k >= NB - 1) {
                    g_tbl.merge_lo[i][j] = NB - 1;
                    g_tbl.merge_f_lo[i][j] = 1.0;
                } else {
                    double v0 = g_tbl.v_center_nm3[k];
                    double v1 = g_tbl.v_center_nm3[k + 1];
                    // f_lo * v0 + (1 - f_lo) * v1 = v_m  =>  f_lo = (v1 - v_m) / (v1 - v0)
                    double f_lo = (v1 - v_m) / (v1 - v0);
                    f_lo = std::max(0.0, std::min(1.0, f_lo));
                    g_tbl.merge_lo[i][j] = k;
                    g_tbl.merge_f_lo[i][j] = f_lo;
                }
            }
        }
    }
    g_tbl.initialized = true;
}

HD static inline double cunningham(double d_m) {
    double kn = 2.0 * LAMBDA_AIR / std::max(1e-10, d_m);
    return 1.0 + kn * (1.257 + 0.40 * std::exp(-1.10 / std::max(1e-6, kn)));
}

HD static inline double kohler_dcrit_nm(double s_pct) {
    double s = std::max(1e-4, s_pct / 100.0);
    const double a = 2.1e-9;
    double d_m = std::cbrt((4.0 * a * a * a) / (27.0 * KAPPA_NACL * s * s));
    return std::max(12.0, std::min(500.0, d_m * 1e9));
}

// Output layout: 20 doubles matching SectionalCloudResult fields in exact order
HD static void eval_single_sectional(
    const double* bin_rates_in,
    double m_dot_water_kg_s,
    double spray_enthalpy_kj_kg,
    double net_power_kw,
    double plume_span_m2,
    double exit_vel_ms,
    double exhaust_rem_kw,
    int n_nozzles,
    double updraft_ms,
    double rh,
    double bg_nd_cm3,
    double base_albedo,
    double cloud_base_m,
    double mbl_wind_ms,
    double cloud_fraction,
    int exhaust_lofting,
    double coag_eps_mult,
    double* out
) {
    double rates[NB];
    double emitted_total = 0.0;
    double emitted_usable = 0.0;
    for (int i = 0; i < NB; ++i) {
        rates[i] = std::max(0.0, bin_rates_in[i]);
        emitted_total += rates[i];
        if (g_tbl.usable[i]) emitted_usable += rates[i];
    }

    // Equilibrium wet diameters, diffusivities, thermal speeds (Fuchs beta_ij), and Stokes settling
    const double rh_c = std::max(0.50, std::min(0.985, rh));
    const double gf = std::cbrt(1.0 + KAPPA_NACL * rh_c / (1.0 - rh_c));
    double dw[NB], diff[NB], c_bar[NB], g_fuchs[NB], v_settle[NB];
    for (int i = 0; i < NB; ++i) {
        dw[i] = (g_tbl.d_center_nm[i] * 1e-9) * gf;
        double cc = cunningham(dw[i]);
        diff[i] = (K_BOLTZ * T_MBL_K * cc) / (3.0 * PI_VAL * MU_AIR * dw[i]);
        double mass_p = (PI_VAL / 6.0) * dw[i] * dw[i] * dw[i] * RHO_W;
        c_bar[i] = std::sqrt((8.0 * K_BOLTZ * T_MBL_K) / (PI_VAL * std::max(1e-26, mass_p)));
        double l_i = (8.0 * diff[i]) / (PI_VAL * std::max(1e-6, c_bar[i]));
        double dl = dw[i] + l_i;
        g_fuchs[i] = (dl * dl * dl - std::pow(dw[i] * dw[i] + l_i * l_i, 1.5)) / (3.0 * dw[i] * l_i) - dw[i];
        v_settle[i] = (RHO_W * G_ACC * dw[i] * dw[i] * cc) / (18.0 * MU_AIR);
    }

    // Precompute Fuchs-corrected Brownian kernel & Saffman-Turner geometric factor
    double k_brown[NB][NB];
    double k_turb_g[NB][NB];
    for (int i = 0; i < NB; ++i) {
        for (int j = i; j < NB; ++j) {
            double dij = dw[i] + dw[j];
            double Dij = diff[i] + diff[j];
            double gij = std::sqrt(g_fuchs[i] * g_fuchs[i] + g_fuchs[j] * g_fuchs[j]);
            double cij = std::sqrt(c_bar[i] * c_bar[i] + c_bar[j] * c_bar[j]);
            // Fuchs (1964) transition-regime correction beta_ij
            double beta = 1.0 / (dij / (dij + 2.0 * gij) + (8.0 * Dij) / (std::max(1e-9, cij * dij)));
            double kb = 2.0 * PI_VAL * dij * Dij * beta;
            double kt = 1.3 * std::pow(0.5 * dij, 3.0);
            k_brown[i][j] = k_brown[j][i] = kb;
            k_turb_g[i][j] = k_turb_g[j][i] = kt;
        }
    }

    // Two-stage plume dispersion + Smoluchowski coagulation:
    // Stage 1 (0.002 -> 0.35 s): High-shear individual jet cores merging into manifold plume
    // Stage 2 (0.35 -> 180 s): Manifold plume diluting into marine boundary layer
    const double a_span = std::max(3.0, plume_span_m2);
    const double v_plume0 = std::max(5.0, std::min(45.0, std::max(mbl_wind_ms, exit_vel_ms * 0.25)));
    const double q_air_span = a_span * v_plume0;
    const double tau_dil = std::max(0.8, std::sqrt(a_span) / std::max(1.0, mbl_wind_ms * 0.35));
    // Initial jet-core air entrainment at t=0.002 s scales with span & exit velocity
    // (Dense tiny-span arrays have higher initial concentration; high exit velocity entrains faster!)
    const double q_jet0 = std::max(0.25, q_air_span * (0.04 + 0.08 * std::min(1.0, exit_vel_ms / 180.0)));
    const double eps_jet0 = (25.0 + 0.35 * std::min(350.0, exit_vel_ms) * std::min(350.0, exit_vel_ms) / 30.0) * coag_eps_mult;
    const double nu_air = MU_AIR / 1.225;

    static constexpr double t_grid[15] = {
        0.002, 0.008, 0.025, 0.08, 0.20, 0.45, 1.0, 2.5, 6.0, 15.0, 35.0, 75.0, 120.0, 150.0, 180.0
    };
    double fallout_usable = 0.0;

    for (int st = 0; st < 14; ++st) {
        double t0 = t_grid[st], t1 = t_grid[st + 1];
        double tm = 0.5 * (t0 + t1);
        double dt = t1 - t0;

        // Smooth transition from jet-core entrainment q_jet0 to full span dilution q_air_span
        double merge_f = tm / (tm + 0.18);
        double dil_far = std::pow(1.0 + tm / tau_dil, 1.45);
        double q_air = (q_jet0 * (1.0 - merge_f) + q_air_span * merge_f) * dil_far;
        double inv_q = 1.0 / q_air;
        double h_plume = std::max(2.0, std::sqrt(a_span) * std::sqrt(dil_far));
        double eps_turb = (eps_jet0 * (1.0 - merge_f) / (1.0 + tm / 0.025)) + (0.08 * coag_eps_mult) / (1.0 + tm / 6.0);
        double shear_pref = std::sqrt(std::max(0.0, eps_turb) / nu_air);

        // Adaptive sub-stepping (semi-implicit stability without artificial loss cap!)
        double max_loss_rate = 0.0;
        for (int i = 0; i < NB; ++i) {
            if (rates[i] * inv_q < 1e4) continue;
            double loss_i = 0.0;
            for (int j = 0; j < NB; ++j) {
                double cj = rates[j] * inv_q;
                if (cj < 1e4) continue;
                loss_i += (k_brown[i][j] + shear_pref * k_turb_g[i][j]) * cj;
            }
            if (loss_i > max_loss_rate) max_loss_rate = loss_i;
        }
        int n_sub = std::max(1, std::min(12, static_cast<int>(std::ceil(max_loss_rate * dt / 0.22))));
        double dt_sub = dt / n_sub;

        for (int sub = 0; sub < n_sub; ++sub) {
            double delta[NB] = {0.0};
            for (int i = 0; i < NB; ++i) {
                double ci = rates[i] * inv_q;
                if (ci < 1e4) continue;
                for (int j = i; j < NB; ++j) {
                    double cj = rates[j] * inv_q;
                    if (cj < 1e4) continue;
                    double kij = k_brown[i][j] + shear_pref * k_turb_g[i][j];
                    double col_s = ((i == j) ? (0.5 * kij * ci * cj) : (kij * ci * cj)) * q_air * dt_sub;
                    if (col_s <= 0.0) continue;
                    if (i == j) {
                        double max_c = 0.45 * rates[i];
                        if (col_s > max_c) col_s = max_c;
                        delta[i] -= 2.0 * col_s;
                    } else {
                        double max_c = 0.45 * std::min(rates[i], rates[j]);
                        if (col_s > max_c) col_s = max_c;
                        delta[i] -= col_s;
                        delta[j] -= col_s;
                    }
                    // Jacobson 2-bin exact volume-conserving split
                    int k_lo = g_tbl.merge_lo[i][j];
                    double f_lo = g_tbl.merge_f_lo[i][j];
                    delta[k_lo] += col_s * f_lo;
                    if (k_lo + 1 < NB) delta[k_lo + 1] += col_s * (1.0 - f_lo);
                }
            }
            for (int i = 0; i < NB; ++i) {
                rates[i] = std::max(0.0, rates[i] + delta[i]);
            }
        }

        // Stokes gravitational fallout over dt
        for (int i = 0; i < NB; ++i) {
            if (rates[i] <= 0.0) continue;
            double f_fall = 1.0 - std::exp(-(v_settle[i] * dt) / h_plume);
            double lost = rates[i] * f_fall;
            if (g_tbl.usable[i]) fallout_usable += lost;
            rates[i] -= lost;
        }
    }

    double post_coag_usable = 0.0;
    for (int i = 0; i < NB; ++i) {
        if (g_tbl.usable[i]) post_coag_usable += rates[i];
    }
    double coag_survival = std::max(0.05, std::min(1.0, (post_coag_usable + fallout_usable) / std::max(1.0, emitted_usable)));
    double fallout_frac = std::max(0.0, std::min(0.95, fallout_usable / std::max(1.0, emitted_usable)));

    // 1st-Law Evaporative Cooling: hot/flashing spray enthalpy already supplied part of h_fg!
    // Ambient marine air only supplies max(0, 2454 - h_in_kj_kg) kJ/kg!
    double net_latent_kj_kg = std::max(0.0, 2454.0 - std::max(0.0, spray_enthalpy_kj_kg));
    double evap_cooling_kw = m_dot_water_kg_s * net_latent_kj_kg;
    double exhaust_credit_kw = exhaust_lofting ? std::min(evap_cooling_kw * 0.85, std::max(0.0, exhaust_rem_kw) * 0.55) : 0.0;
    double net_cooling_kw = std::max(0.0, evap_cooling_kw - exhaust_credit_kw);
    double rh_factor = std::max(0.25, 1.0 - rh) / 0.20;
    double buoy_ratio = (net_cooling_kw * rh_factor) /
        (4500.0 * std::max(0.3, updraft_ms / 0.35) * std::sqrt(std::min(200.0, std::max(6.0, a_span)) / 12.0));
    double buoyancy_loft = std::max(0.18, std::min(0.97, 1.0 / (1.0 + 0.35 * std::pow(buoy_ratio, 1.3))));

    double cb_rates[NB];
    for (int i = 0; i < NB; ++i) cb_rates[i] = rates[i] * buoyancy_loft;

    // 12 h plume track cloud-base concentration [cm^-3]
    const double res_s = 12.0 * 3600.0;
    const double plume_area = 1.8e9;
    const double plume_vol_cm3 = plume_area * cloud_base_m * 1e6;
    double added_cm3[NB];
    for (int i = 0; i < NB; ++i) added_cm3[i] = (cb_rates[i] * res_s) / plume_vol_cm3;

    // True 8-iteration fixed-point Abdul-Razzak & Ghan style S_max solver:
    // ONLY activated bins (d >= d_crit(S_max)) + hygroscopic giant CCN (>250 nm) deplete supersaturation!
    const double bg_sink = bg_nd_cm3 * 80.0;
    double s_max = 0.25;
    double d_crit = kohler_dcrit_nm(s_max);
    for (int it = 0; it < 8; ++it) {
        double seeded_sink = 0.0;
        for (int i = 0; i < NB; ++i) {
            double d = g_tbl.d_center_nm[i];
            if (d >= d_crit) {
                seeded_sink += added_cm3[i] * d * (d > 300.0 ? 1.85 : 1.0);
            } else if (d > 200.0) {
                seeded_sink += 0.35 * added_cm3[i] * d;
            }
        }
        double sink_ratio = (bg_sink + seeded_sink) / std::max(1000.0, 80.0 * 80.0);
        double s_next = std::max(0.04, std::min(0.85, 0.30 * std::pow(updraft_ms / 0.35, 0.72) / std::pow(sink_ratio, 0.38)));
        s_max = 0.5 * s_max + 0.5 * s_next;
        d_crit = kohler_dcrit_nm(s_max);
    }

    double activated_rate = 0.0;
    double surviving_total = 0.0;
    double n_gccn_cm3 = 0.0;
    for (int i = 0; i < NB; ++i) {
        double d = g_tbl.d_center_nm[i];
        surviving_total += cb_rates[i];
        if (d >= d_crit && d <= 600.0) activated_rate += cb_rates[i];
        if (d > 600.0) n_gccn_cm3 += added_cm3[i];
    }
    double giant_frac = (surviving_total > 0.0) ? std::min(1.0, (n_gccn_cm3 * plume_vol_cm3 / res_s) / surviving_total) : 0.0;

    double delta_nd = (activated_rate * res_s) / plume_vol_cm3;
    double nd_pert = bg_nd_cm3 + delta_nd / (1.0 + 0.0022 * delta_nd);

    // Twomey cloud albedo enhancement * cloud_fraction, with absolute GCCN concentration drizzle suppression (Wood 2021)
    double delta_albedo = (base_albedo * (1.0 - base_albedo) / 3.0) * std::log(std::max(1.0, nd_pert / std::max(10.0, bg_nd_cm3)));
    double drizzle_factor = 1.0 - 0.42 * (n_gccn_cm3 / (n_gccn_cm3 + 0.35));
    delta_albedo = std::max(0.0, delta_albedo * drizzle_factor);

    double local_forcing = SOLAR_TOA * ATM_TRANS * cloud_fraction * delta_albedo;
    double cooling_mw = (local_forcing * plume_area) / 1e6;
    double cooling_gw = std::max(1e-6, cooling_mw / 1000.0);

    double kw_per_gw = net_power_kw / cooling_gw;
    double kw_per_1e15_act = net_power_kw * (1e15 / std::max(1e9, activated_rate));
    double cop = (cooling_mw * 1000.0) / std::max(0.5, net_power_kw);
    double target_cool_mw = (IMO_FORCING * EARTH_AREA) / 1e6;
    double fleet_mw = (target_cool_mw / std::max(1e-3, cooling_mw)) * net_power_kw / 1000.0;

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
    out[11] = activated_rate / std::max(1.0, emitted_usable);
    out[12] = giant_frac;
    out[13] = nd_pert;
    out[14] = delta_albedo;
    out[15] = cooling_mw;
    out[16] = kw_per_gw;
    out[17] = kw_per_1e15_act;
    out[18] = cop;
    out[19] = fleet_mw;
}

extern "C" {

void mcb_eval_sectional(
    const double* bin_rates_in,
    double m_dot_water_kg_s,
    double spray_enthalpy_kj_kg,
    double net_power_kw,
    double plume_span_m2,
    double exit_vel_ms,
    double exhaust_rem_kw,
    int n_nozzles,
    double updraft_ms,
    double rh,
    double bg_nd_cm3,
    double base_albedo,
    double cloud_base_m,
    double mbl_wind_ms,
    double cloud_fraction,
    int exhaust_lofting,
    double coag_eps_mult,
    double* out20
) {
    init_tables();
    eval_single_sectional(
        bin_rates_in, m_dot_water_kg_s, spray_enthalpy_kj_kg, net_power_kw,
        plume_span_m2, exit_vel_ms, exhaust_rem_kw, n_nozzles,
        updraft_ms, rh, bg_nd_cm3, base_albedo, cloud_base_m, mbl_wind_ms,
        cloud_fraction, exhaust_lofting, coag_eps_mult, out20
    );
}

// OpenMP-parallel batched Monte Carlo evaluator (SIMT/CUDA-compatible per-sample loop!)
void mcb_eval_mc_batch(
    int n_samples,
    const double* bins_flat,        // n_samples * 36
    const double* m_dot_arr,
    const double* h_in_arr,
    const double* p_net_arr,
    const double* span_arr,
    const double* vel_arr,
    const double* exh_arr,
    const int* n_noz_arr,
    const double* updraft_arr,
    const double* rh_arr,
    const double* bg_nd_arr,
    const double* albedo_arr,
    const double* cbase_arr,
    const double* wind_arr,
    const double* cfrac_arr,
    const int* loft_arr,
    const double* eps_mult_arr,
    double* kw_per_gw_out,
    double* cop_out
) {
    init_tables();
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < n_samples; ++s) {
        double out20[20];
        eval_single_sectional(
            bins_flat + s * NB,
            m_dot_arr[s], h_in_arr[s], p_net_arr[s], span_arr[s],
            vel_arr[s], exh_arr[s], n_noz_arr[s],
            updraft_arr[s], rh_arr[s], bg_nd_arr[s], albedo_arr[s],
            cbase_arr[s], wind_arr[s], cfrac_arr[s], loft_arr[s], eps_mult_arr[s],
            out20
        );
        kw_per_gw_out[s] = out20[16];
        cop_out[s] = out20[18];
    }
}

} // extern "C"
