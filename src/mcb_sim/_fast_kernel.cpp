// Portable C++17 + OpenMP 40-bin native kernel (CPU) + optional NVRTC CUDA GPU dispatcher.
//
// Build CPU-only (Linux/macOS):
//   g++ -O3 -march=native -fopenmp -shared -fPIC src/mcb_sim/_fast_kernel.cpp -o src/mcb_sim/_fast_kernel.so
//
// Build CUDA GPU + CPU hybrid (Windows MSVC + CUDA Toolkit NVRTC, zero nvcc/cudafe++ dependency!):
//   cl /O2 /openmp /std:c++17 /DMCB_USE_NVRTC /I"%CUDA_PATH%\include" /LD src\mcb_sim\_fast_kernel.cpp \
//      /Fe:src\mcb_sim\_fast_kernel_cuda.dll /link /LIBPATH:"%CUDA_PATH%\lib\x64" nvrtc.lib cuda.lib

#include "_fast_kernel_core.h"

#ifdef _WIN32
#define MCB_EXPORT __declspec(dllexport)
#else
#define MCB_EXPORT __attribute__((visibility("default")))
#endif

static KernelTables g_host_tbl = {};

static void init_tables() {
    if (g_host_tbl.initialized) return;
    const double log_step = log(D_MAX_NM / D_MIN_NM) / NB;
    for (int i = 0; i < NB; ++i) {
        double e0 = D_MIN_NM * exp(i * log_step);
        double e1 = D_MIN_NM * exp((i + 1) * log_step);
        g_host_tbl.d_center_nm[i] = sqrt(e0 * e1);
        g_host_tbl.v_center_nm3[i] = g_host_tbl.d_center_nm[i] * g_host_tbl.d_center_nm[i] * g_host_tbl.d_center_nm[i];
        g_host_tbl.usable[i] = (g_host_tbl.d_center_nm[i] >= 30.0 && g_host_tbl.d_center_nm[i] <= 1000.0) ? 1 : 0;
    }
    for (int i = 0; i < NB; ++i) {
        for (int j = 0; j < NB; ++j) {
            double v_m = g_host_tbl.v_center_nm3[i] + g_host_tbl.v_center_nm3[j];
            if (v_m >= g_host_tbl.v_center_nm3[NB - 1]) {
                g_host_tbl.merge_lo[i][j] = NB - 1;
                g_host_tbl.merge_f_lo[i][j] = 1.0;
            } else {
                int k = (i > j) ? i : j;
                while (k + 1 < NB && g_host_tbl.v_center_nm3[k + 1] < v_m) ++k;
                if (k >= NB - 1) {
                    g_host_tbl.merge_lo[i][j] = NB - 1;
                    g_host_tbl.merge_f_lo[i][j] = 1.0;
                } else {
                    double v0 = g_host_tbl.v_center_nm3[k];
                    double v1 = g_host_tbl.v_center_nm3[k + 1];
                    double f_lo = (v1 - v_m) / (v1 - v0);
                    if (f_lo < 0.0) f_lo = 0.0;
                    if (f_lo > 1.0) f_lo = 1.0;
                    g_host_tbl.merge_lo[i][j] = k;
                    g_host_tbl.merge_f_lo[i][j] = f_lo;
                }
            }
        }
    }
    g_host_tbl.initialized = 1;
}

#ifdef MCB_USE_NVRTC
#include <cuda.h>
#include <nvrtc.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>

struct NvrtcState {
    bool tried = false;
    bool ready = false;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    CUdeviceptr d_tbl = 0;
    int cap = 0;
    CUdeviceptr d_bins = 0, d_mdot = 0, d_hin = 0, d_pnet = 0, d_span = 0;
    CUdeviceptr d_vel = 0, d_exh = 0, d_nnoz = 0, d_jetd = 0;
    CUdeviceptr d_up = 0, d_rh = 0, d_bg = 0, d_alb = 0, d_cb = 0;
    CUdeviceptr d_wnd = 0, d_cf = 0, d_loft = 0, d_eps = 0;
    CUdeviceptr d_kw = 0, d_cop = 0, d_kwact = 0;
};

static NvrtcState g_gpu;

static bool init_nvrtc_gpu(const char* core_header_path) {
    if (g_gpu.tried) return g_gpu.ready;
    g_gpu.tried = true;
    init_tables();

    if (cuInit(0) != CUDA_SUCCESS) return false;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count <= 0) return false;
    if (cuDeviceGet(&g_gpu.dev, 0) != CUDA_SUCCESS) return false;
    if (cuDevicePrimaryCtxRetain(&g_gpu.ctx, g_gpu.dev) != CUDA_SUCCESS) return false;
    if (cuCtxSetCurrent(g_gpu.ctx) != CUDA_SUCCESS) return false;

    int major = 7, minor = 5;
    cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_gpu.dev);
    cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_gpu.dev);

    std::ifstream ifs(core_header_path);
    if (!ifs.is_open()) return false;
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string src = ss.str();
    src += R"CUDA(
extern "C" __global__ void cuda_mc_batch_kernel(
    const KernelTables* __restrict__ tbl_ptr,
    int n_samples,
    const double* __restrict__ bins_flat,
    const double* __restrict__ m_dot_arr,
    const double* __restrict__ h_in_arr,
    const double* __restrict__ p_net_arr,
    const double* __restrict__ span_arr,
    const double* __restrict__ vel_arr,
    const double* __restrict__ exh_arr,
    const mcb_int64* __restrict__ n_noz_arr,
    const double* __restrict__ jet_d_arr,
    const double* __restrict__ updraft_arr,
    const double* __restrict__ rh_arr,
    const double* __restrict__ bg_nd_arr,
    const double* __restrict__ albedo_arr,
    const double* __restrict__ cbase_arr,
    const double* __restrict__ wind_arr,
    const double* __restrict__ cfrac_arr,
    const int* __restrict__ loft_arr,
    const double* __restrict__ eps_mult_arr,
    double* __restrict__ kw_per_gw_out,
    double* __restrict__ cop_out,
    double* __restrict__ kw_act_out
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_samples) return;
    double out21[21];
    eval_single_sectional(
        *tbl_ptr,
        bins_flat + static_cast<size_t>(s) * NB,
        m_dot_arr[s], h_in_arr[s], p_net_arr[s], span_arr[s],
        vel_arr[s], exh_arr[s], n_noz_arr[s], jet_d_arr[s],
        updraft_arr[s], rh_arr[s], bg_nd_arr[s], albedo_arr[s],
        cbase_arr[s], wind_arr[s], cfrac_arr[s], loft_arr[s], eps_mult_arr[s],
        1, out21
    );
    kw_per_gw_out[s] = out21[16];
    cop_out[s] = out21[18];
    kw_act_out[s] = out21[17];
}
)CUDA";

    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, src.c_str(), "mcb_kernel.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) {
        return false;
    }
    char arch_opt[48];
    std::snprintf(arch_opt, sizeof(arch_opt), "--gpu-architecture=compute_%d%d", major, minor);
    const char* opts[] = { arch_opt, "--std=c++17", "--use_fast_math" };
    nvrtcResult cres = nvrtcCompileProgram(prog, 2, opts); // exact IEEE-754 double precision (omit --use_fast_math)
    if (cres != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::string log(log_sz, '\0');
        nvrtcGetProgramLog(prog, &log[0]);
        std::fprintf(stderr, "[mcb_cuda] NVRTC compile error:\n%s\n", log.c_str());
        nvrtcDestroyProgram(&prog);
        return false;
    }
    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);

    if (cuModuleLoadData(&g_gpu.mod, ptx.c_str()) != CUDA_SUCCESS) return false;
    if (cuModuleGetFunction(&g_gpu.fn, g_gpu.mod, "cuda_mc_batch_kernel") != CUDA_SUCCESS) return false;
    if (cuMemAlloc(&g_gpu.d_tbl, sizeof(KernelTables)) != CUDA_SUCCESS) return false;
    if (cuMemcpyHtoD(g_gpu.d_tbl, &g_host_tbl, sizeof(KernelTables)) != CUDA_SUCCESS) return false;

    g_gpu.ready = true;
    return true;
}

static bool ensure_gpu_bufs(int n) {
    if (n <= g_gpu.cap) return true;
    auto free_p = [](CUdeviceptr& p) { if (p) { cuMemFree(p); p = 0; } };
    free_p(g_gpu.d_bins); free_p(g_gpu.d_mdot); free_p(g_gpu.d_hin); free_p(g_gpu.d_pnet);
    free_p(g_gpu.d_span); free_p(g_gpu.d_vel); free_p(g_gpu.d_exh); free_p(g_gpu.d_nnoz);
    free_p(g_gpu.d_jetd); free_p(g_gpu.d_up); free_p(g_gpu.d_rh); free_p(g_gpu.d_bg);
    free_p(g_gpu.d_alb); free_p(g_gpu.d_cb); free_p(g_gpu.d_wnd); free_p(g_gpu.d_cf);
    free_p(g_gpu.d_loft); free_p(g_gpu.d_eps); free_p(g_gpu.d_kw); free_p(g_gpu.d_cop);
    free_p(g_gpu.d_kwact);
    g_gpu.cap = 0;

    size_t sd = static_cast<size_t>(n) * sizeof(double);
    size_t si = static_cast<size_t>(n) * sizeof(int);
    size_t s64 = static_cast<size_t>(n) * sizeof(mcb_int64);
    CUresult r = CUDA_SUCCESS;
    #define A(p, b) if (r == CUDA_SUCCESS) r = cuMemAlloc(&(p), (b))
    A(g_gpu.d_bins, sd * NB); A(g_gpu.d_mdot, sd); A(g_gpu.d_hin, sd); A(g_gpu.d_pnet, sd);
    A(g_gpu.d_span, sd); A(g_gpu.d_vel, sd); A(g_gpu.d_exh, sd); A(g_gpu.d_nnoz, s64);
    A(g_gpu.d_jetd, sd); A(g_gpu.d_up, sd); A(g_gpu.d_rh, sd); A(g_gpu.d_bg, sd);
    A(g_gpu.d_alb, sd); A(g_gpu.d_cb, sd); A(g_gpu.d_wnd, sd); A(g_gpu.d_cf, sd);
    A(g_gpu.d_loft, si); A(g_gpu.d_eps, sd); A(g_gpu.d_kw, sd); A(g_gpu.d_cop, sd);
    A(g_gpu.d_kwact, sd);
    #undef A
    if (r != CUDA_SUCCESS) return false;
    g_gpu.cap = n;
    return true;
}
#endif

extern "C" {

MCB_EXPORT int mcb_init_gpu(const char* core_header_path) {
#ifdef MCB_USE_NVRTC
    return init_nvrtc_gpu(core_header_path) ? 1 : 0;
#else
    (void)core_header_path;
    return 0;
#endif
}

MCB_EXPORT int mcb_has_cuda() {
#ifdef MCB_USE_NVRTC
    return g_gpu.ready ? 1 : 0;
#else
    return 0;
#endif
}

MCB_EXPORT void mcb_eval_sectional(
    const double* bin_rates_in,
    double m_dot_water_kg_s,
    double spray_enthalpy_kj_kg,
    double net_power_kw,
    double plume_span_m2,
    double exit_vel_ms,
    double exhaust_rem_kw,
    int64_t n_nozzles,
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
    double* out21
) {
    init_tables();
    eval_single_sectional(
        g_host_tbl, bin_rates_in, m_dot_water_kg_s, spray_enthalpy_kj_kg, net_power_kw,
        plume_span_m2, exit_vel_ms, exhaust_rem_kw, n_nozzles, jet_diam_m,
        updraft_ms, rh, bg_nd_cm3, base_albedo, cloud_base_m, mbl_wind_ms,
        cloud_fraction, exhaust_lofting, coag_eps_mult, enable_fallout, out21
    );
}

MCB_EXPORT void mcb_eval_mc_batch(
    int n_samples,
    const double* bins_flat,
    const double* m_dot_arr,
    const double* h_in_arr,
    const double* p_net_arr,
    const double* span_arr,
    const double* vel_arr,
    const double* exh_arr,
    const int64_t* n_noz_arr,
    const double* jet_d_arr,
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
    double* cop_out,
    double* kw_act_out
) {
    init_tables();
#ifdef MCB_USE_NVRTC
    if (g_gpu.ready && n_samples >= 128) {
        cuCtxSetCurrent(g_gpu.ctx);
        if (ensure_gpu_bufs(n_samples)) {
            size_t sd = static_cast<size_t>(n_samples) * sizeof(double);
            size_t si = static_cast<size_t>(n_samples) * sizeof(int);
            size_t s64 = static_cast<size_t>(n_samples) * sizeof(mcb_int64);
            cuMemcpyHtoD(g_gpu.d_bins, bins_flat, sd * NB);
            cuMemcpyHtoD(g_gpu.d_mdot, m_dot_arr, sd);
            cuMemcpyHtoD(g_gpu.d_hin, h_in_arr, sd);
            cuMemcpyHtoD(g_gpu.d_pnet, p_net_arr, sd);
            cuMemcpyHtoD(g_gpu.d_span, span_arr, sd);
            cuMemcpyHtoD(g_gpu.d_vel, vel_arr, sd);
            cuMemcpyHtoD(g_gpu.d_exh, exh_arr, sd);
            cuMemcpyHtoD(g_gpu.d_nnoz, n_noz_arr, s64);
            cuMemcpyHtoD(g_gpu.d_jetd, jet_d_arr, sd);
            cuMemcpyHtoD(g_gpu.d_up, updraft_arr, sd);
            cuMemcpyHtoD(g_gpu.d_rh, rh_arr, sd);
            cuMemcpyHtoD(g_gpu.d_bg, bg_nd_arr, sd);
            cuMemcpyHtoD(g_gpu.d_alb, albedo_arr, sd);
            cuMemcpyHtoD(g_gpu.d_cb, cbase_arr, sd);
            cuMemcpyHtoD(g_gpu.d_wnd, wind_arr, sd);
            cuMemcpyHtoD(g_gpu.d_cf, cfrac_arr, sd);
            cuMemcpyHtoD(g_gpu.d_loft, loft_arr, si);
            cuMemcpyHtoD(g_gpu.d_eps, eps_mult_arr, sd);

            void* args[] = {
                &g_gpu.d_tbl, &n_samples, &g_gpu.d_bins, &g_gpu.d_mdot, &g_gpu.d_hin,
                &g_gpu.d_pnet, &g_gpu.d_span, &g_gpu.d_vel, &g_gpu.d_exh, &g_gpu.d_nnoz,
                &g_gpu.d_jetd, &g_gpu.d_up, &g_gpu.d_rh, &g_gpu.d_bg, &g_gpu.d_alb,
                &g_gpu.d_cb, &g_gpu.d_wnd, &g_gpu.d_cf, &g_gpu.d_loft, &g_gpu.d_eps,
                &g_gpu.d_kw, &g_gpu.d_cop, &g_gpu.d_kwact
            };
            unsigned int threads = 128;
            unsigned int blocks = (static_cast<unsigned int>(n_samples) + threads - 1) / threads;
            if (cuLaunchKernel(g_gpu.fn, blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr) == CUDA_SUCCESS &&
                cuCtxSynchronize() == CUDA_SUCCESS) {
                cuMemcpyDtoH(kw_per_gw_out, g_gpu.d_kw, sd);
                cuMemcpyDtoH(cop_out, g_gpu.d_cop, sd);
                cuMemcpyDtoH(kw_act_out, g_gpu.d_kwact, sd);
                return;
            }
        }
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < n_samples; ++s) {
        double out21[21];
        eval_single_sectional(
            g_host_tbl,
            bins_flat + static_cast<size_t>(s) * NB,
            m_dot_arr[s], h_in_arr[s], p_net_arr[s], span_arr[s],
            vel_arr[s], exh_arr[s], n_noz_arr[s], jet_d_arr[s],
            updraft_arr[s], rh_arr[s], bg_nd_arr[s], albedo_arr[s],
            cbase_arr[s], wind_arr[s], cfrac_arr[s], loft_arr[s], eps_mult_arr[s],
            1, out21
        );
        kw_per_gw_out[s] = out21[16];
        cop_out[s] = out21[18];
        kw_act_out[s] = out21[17];
    }
}

} // extern "C"
