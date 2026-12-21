# mcb-sim

**Critic-Verified Global Optimization & Engineering Blueprint for Marine Cloud Brightening (MCB) Shipboard Seawater Sprayers.**

Couples a **1D Delayed Equilibrium Model (DEM) flashing de Laval solver**, **full shipboard Balance-of-Plant** (UF, 1/2-stage NF, SWRO w/ PX energy recovery, HCl/CO₂ degassing, multi-stage compressors, pinch-point marine diesel waste-heat cascades, Lorenz gliding-temperature marine heat pumps), and a **40-bin NVIDIA CUDA GPU / C++17 OpenMP Smoluchowski coagulation + Köhler cloud activation kernel** across **9 nozzle architectures** and **10,000-sample independent joint epistemic + weather Monte Carlo sweeps**.

> **Status:** 5-iteration multidisciplinary Critic audit complete (**`VERDICT: SIMULATION_OPTIMUM_REACHED`**) — all 1D/0D physics, thermodynamics, conservation, scaling, and optimizer loopholes are closed; physical bench testing is the next step.

---

## Final Critic-Verified Winners (`10¹⁵ usable CCN/s`, `deck ≤ 50 m²`, `clog ≤ 4.5`, `comp ≤ 6.0`)

| Thermodynamic Regime | #1 Tier 1 Shop-Buildable Winner (`cnc_dmls_cots`) | Total Power | kW / 10¹⁵ Activated | Nom / Robust kW/GW | 10k GPU MC P50 `[P10–P90]` | MC Feas | Key Hardware Spec | Clean-Room MEMS Gap (`crossflow_rayleigh`) |
|---|---|---:|---:|---:|---:|---:|---|---|
| **4-Stroke Waste Heat** ($T_{\text{exh}} \le 365\ ^\circ\text{C}$) | **2-Stage NF Flash de Laval** `[ROBUST]` | **57.8 kW** | **84.2** | **12.5 / 17.8** | **13.7** `[7.4–24.4]` | **79.6%** | 286.6 °C, 8.14 MPa, 220 µm throat, AR 14.9, $N=364$, **0 kW comp / 0 W US** | Only **1.44×** kW/GW (`56.3 kW`, `9.5 kW/GW`, 85.4M pores, 0% feas) |
| **2-Stroke Waste Heat** ($T_{\text{exh}} \le 255\ ^\circ\text{C}$) | **2-Stage NF Flash de Laval + Elec. Trim** `[ROBUST]` | **164.6 kW** | **242.7** | **36.1 / 51.2** | **39.2** `[20.7–71.5]` | **87.2%** | 282.0 °C (581 kW WH + 140 kW trim), 10.2 MPa, 220 µm, $N=259$ *(R&D upside: Air-Seeded Flash 122.8 kW, 40.5% feas)* | **4.17×** kW/GW (`56.3 kW`, `9.4 kW/GW`, 0% feas) |
| **Electric / Wind** (Zero Waste Heat) | **Lorenz-HP Warm Effervescent** `[ROBUST]` | **265.3 kW** | **550.1** | **76.5 / 127.9** | **80.0** `[40.3–150.9]` | **89.4%** | 98.8 °C transcritical CO₂ HP + acid/degas (no NF), 22 MPa air, GLR 0.84, 150 µm, $N=956$ (**1.57×** better than Harrison 2025) | **6.78×** kW/GW (`61.0 kW`, `11.8 kW/GW`, 0% feas) |

**Key Engineering Takeaway:** On 4-stroke marine diesel ships, **364 rugged CNC / 3D-printed metal Flash de Laval nozzles** capture **~70% of the theoretical clean-room silicon MEMS ceiling** with zero air compressors, zero ultrasonics, and zero sub-micron pores. Clean-room MEMS only unlocks a transformative (~6.8×) advantage on zero-waste-heat electric/wind vessels.

---

## Deliverables & Live Interactive Pages

- [R718 compressor simulation and SolidCraft CAD](docs/steam_compressor.html) — inputs and outputs, 396 operating points and downloadable [skid](docs/cad/Booster.sc) and [compressor](docs/cad/R718.sc) models. Valve losses and mechanical efficiency bring the modeled one-bank package to 26.0 kW. The layouts are conceptual.
- [Two-stroke steam heat pump design](docs/steam_booster.html) — a two-stage R718 loop for the 259-nozzle A2 bank, plus an alternative for a full 55 K water rise. The compressor is a custom equipment proposal. Supplier validation is pending.
- **Build-Ready Engineering Blueprint & Bench-Test Protocol:** [`docs/BENCH_BLUEPRINT.md`](docs/BENCH_BLUEPRINT.md) — CAD-ready nozzle dimensions, alloys, full shipboard BoP P&IDs, COTS BOM, FMEA scaling/corrosion matrix, and step-by-step single-nozzle bench validation protocol.
- **Live GitHub Pages Workbench:** https://jcnossen.github.io/mcb-sim/ (`docs/index.html`) — Critic-verified winner dashboard + live 7-lever interactive plume, Köhler activation, Pareto trade-off map, and in-browser 6D optimizers.
- **Interactive 3D Cutaway Nozzle Gallery:** https://jcnossen.github.io/mcb-sim/nozzles.html (`docs/nozzles.html`) — Animated 3D cross-sections of all Tier 1 shop-buildable winners and Tier 2 benchmarks.
- **Full 10,000-Sample GPU Benchmark JSON:** [`docs/benchmark_results.json`](docs/benchmark_results.json).

---

## Quickstart & Native CUDA / C++17 Kernel

Requires Python 3.10+ (zero mandatory third-party Python dependencies; optional C++17 OpenMP + NVIDIA CUDA NVRTC acceleration).

```bash
# Run the unit test suite (steam state tests require the optional extra below)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Optional steam sizing study, from the repository root
python3 -m pip install -e ".[steam]"
python3 -m mcb_sim.steam_booster
python3 -m mcb_sim.steam_booster --feed-rise-k 55 --evap-c 230
python3 -m mcb_sim.steam_compressor --engine-mw 60 --banks 5 --evap-c 231
python3 -m mcb_sim.steam_compressor --map docs/steam_map.js

# Run full global mixed-integer DE optimization + 10,000-sample GPU Monte Carlo
PYTHONPATH=src python3 -m mcb_sim.global_opt --mc-samples 10000 --save-json docs/benchmark_results.json

# Legacy 7-lever non-CAD CLI benchmarks & Pareto sweep
PYTHONPATH=src python3 -m mcb_sim benchmarks --waste-heat
PYTHONPATH=src python3 -m mcb_sim sweep --waste-heat --x-axis clog_risk --out outputs
```

## Repository Layout

```text
mcb-sim/
├── src/mcb_sim/
│   ├── physics.py           # 7-lever non-CAD physics, IAPWS-95 Wagner p_sat, 2nd-law waste-heat cascade
│   ├── cloud.py             # MarineEnvironment, 1st-law buoyancy lofting, Twomey albedo
│   ├── parcel_cloud.py      # 40-bin Smoluchowski coagulation + Köhler cloud activation + native bridge
│   ├── _fast_kernel_core.h  # Single-source FP64 40-bin CUDA GPU + C++17 OpenMP coagulation/cloud kernel
│   ├── _fast_kernel.cpp     # NVRTC CUDA JIT + OpenMP shared-library wrapper
│   ├── nozzle_sim.py        # 1D DEM de Laval flashing solver + full shipboard BoP across 9 architectures
│   ├── global_opt.py        # Mixed-integer weather-robust DE optimizer + 10k-sample GPU Monte Carlo
│   ├── tradespace.py        # 6D trade-space sweep & SVG Pareto export
│   └── qlearning.py         # Constrained 6D Q-learning & Projected Gradient Descent
├── docs/
│   ├── BENCH_BLUEPRINT.md   # Build-ready CAD/metallurgy specs, P&IDs, COTS BOM & bench test protocol
│   ├── benchmark_results.json # Full Critic-verified 10k-sample CUDA GPU benchmark JSON
│   ├── index.html           # Live MCB-Sim Workbench (GitHub Pages)
│   └── nozzles.html         # Interactive 3D Cutaway Nozzle Gallery (GitHub Pages)
└── tests/
    ├── test_nozzle_sim_and_kernel.py # 15 nozzle, BoP, coagulation conservation & GPU parity tests
    └── test_physics_and_rl.py        # 17 core 7-lever physics, thermodynamics & RL tests
```

## Literature Calibration Anchors

- **Harrison et al. (2025)** — *Effervescent nozzle design to enable outdoor marine cloud brightening experimentation*, *Environ. Sci.: Atmos.* 5, 1071.
- **Medcraft et al. (2025)** — *Flash atomisation of saltwater through convergent-divergent nozzles: implications for marine cloud brightening*, *J. Aerosol Sci.* 191, 106677.
- **Lhuissier & Villermaux (2012)** — *Bursting bubble aerosols*, *J. Fluid Mech.* 696, 5–44.
- **Wood (2021)** — *Assessing the potential efficacy of marine cloud brightening for cooling Earth using a simple heuristic model*, *Atmos. Chem. Phys.* 21, 14507–14533.
- **Connolly et al. (2014)** — *Factors determining the most efficient spray distribution for marine cloud brightening*, *Phil. Trans. R. Soc. A* 372, 20140056.
