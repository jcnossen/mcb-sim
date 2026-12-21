# Marine Cloud Brightening (MCB) Nozzle Engineering Blueprint & Bench-Test Validation Protocol

> **Document Status:** Build-Ready Engineering Reference & Bench Validation Plan  
> **Optimization Basis:** 5-Iteration Critic-Verified 40-Bin Sectional Cloud & Coupled Balance-of-Plant (BoP) CUDA GPU Suite (`VERDICT: SIMULATION_OPTIMUM_REACHED`)  
> **Grounding Dataset:** [`benchmark_results.json`](benchmark_results.json) | Physics Source: [`nozzle_sim.py`](../src/mcb_sim/nozzle_sim.py)

---

## 1. Executive Summary & Critic Verification Status

### 1.1 Verification Status & Scale-Invariant Framing

This blueprint specifies the mechanical hardware, metallurgy, shipboard Balance-of-Plant (BoP), commercial Bill of Materials (BOM), failure-mode controls, and single-nozzle physical bench-test campaign for the highest-performing **Tier 1 shop-buildable** Marine Cloud Brightening (MCB) seawater atomization systems identified by our 5-iteration, Critic-audited global optimization framework (`VERDICT: SIMULATION_OPTIMUM_REACHED`).

All nine candidate atomization architectures were evaluated on a strictly mass-, volume-, number-, and 1st/2nd-law energy-conserving 40-bin sectional aerosol and marine stratocumulus parcel-cloud simulator coupled to a 10,000-sample independent joint NVIDIA CUDA GPU Monte Carlo uncertainty engine. To ensure apples-to-apples comparisons across vessel classes and avoid scale artifacts, every system is normalized to identical scale-invariant reference targets and hard shipboard engineering constraints:

| Normalization / Constraint Parameter | Engineering Specification |
| :--- | :--- |
| **Reference Aerosol Output** | $1.0 \times 10^{15}$ usable dry sea-salt Cloud Condensation Nuclei per second (30–1,000 nm dry diameter window) |
| **Maximum Total Deck Footprint** | $\le 50.0\text{ m}^2$ (machinery skid + heat exchangers + plume emitter array span) |
| **Maximum Clogging & Scaling Risk Index** | $\le 4.5$ (10-point empirical scale combining minimum orifice passage and chemical precipitation risk) |
| **Maximum System Complexity Index** | $\le 6.0$ (10-point scale covering pressure vessels, compressors, pretreatment stages, and metallurgy) |
| **Tier 1 Shop-Buildable Hardware Gate (`cnc_dmls_cots`)** | Minimum non-profiled orifice $\ge 150\text{ µm}$; minimum profiled de Laval throat $\ge 220\text{ µm}$; nozzle count $N \le 3{,}000$; 100% off-the-shelf (COTS) BoP |
| **Weather-Robust Objective** | $J_{\text{robust}} = 0.75 \cdot \overline{(\text{kW/GW})} + 0.25 \cdot \max(\text{kW/GW})$ across 5 marine stratocumulus regimes (updraft $0.18\text{--}0.55\text{ m/s}$, RH $72\text{--}86\%$, background $N_d\ 55\text{--}110\text{ cm}^{-3}$, wind $6\text{--}11\text{ m/s}$, cloud fraction $0.60\text{--}0.85$) |
| **Uncertainty Stress Test (10k GPU MC)** | Joint perturbations of wet count-median diameter ($\pm 15\%$ literature-anchored; $\pm 22\text{--}25\%$ unvalidated hybrids), coarse-tail volume ($\pm 25\%$), geometric standard deviation ($\pm 0.10$), pump/compressor efficiency ($\pm 6\%$), heat-exchanger pinch ($\pm 8\text{ K}$), coagulation turbulence ($0.25\times\text{--}4\times$), and full marine boundary-layer weather |

Three distinct shipboard thermodynamic regimes govern hardware selection:

1. **4-Stroke High-Temperature Waste Heat (`diesel_4stroke_waste_heat`):** 10 MW medium-speed marine diesel (e.g., Wärtsilä 4-stroke auxiliary/research/ferry plant) providing recoverable exhaust waste heat up to $365\text{ °C}$ (after a $15\text{ K}$ heat-exchanger approach pinch below the $380\text{ °C}$ exhaust gas temperature) plus charge-air, jacket-water, and lube-oil cascades.
2. **2-Stroke Moderate-Temperature Waste Heat (`diesel_2stroke_waste_heat`):** 15 MW slow-speed container/cargo marine diesel (e.g., MAN B&W / WinGD) whose high thermal efficiency caps recoverable exhaust waste heat at $255\text{ °C}$ ($270\text{ °C}$ exhaust minus $15\text{ K}$ pinch).
3. **Electric / Wind Zero Waste Heat (`electric_zero_heat`):** Zero-emission battery/wind/ammonia-fuel-cell vessel with $0\text{ kW}$ recoverable thermal waste heat and no funnel exhaust buoyancy lofting.

### 1.2 Headline Findings

* **4-Stroke Marine Diesel Ships (`diesel_4stroke_waste_heat`) — Tier 1 `ROBUST` Winner: 2-Stage NF Flash de Laval (`flash_delaval`):** Operating at $286.6\text{ °C}$ and $8.14\text{ MPa}$ across $N = 364$ rugged $220\text{ µm}$-throat 3D-printed/micro-EDM metal de Laval nozzles, this compressor-free, ultrasonic-free system requires only **$57.77\text{ kW}$** total electrical power ($84.2\text{ kW}$ per $10^{15}$ activated CCN/s; **$12.53\text{ kW/GW}$** nominal cooling; **$13.68\text{ kW/GW}$** Monte Carlo P50; Climate COP **$79{,}783$**; $79.57\%$ MC feasible). Crucially, rugged shop-buildable metal Flash de Laval already captures **69.4% (MC P50) / 68.3% (nominal)**—roughly **70%**—of the theoretical clean-room silicon MEMS Rayleigh capillary-jet ceiling (`crossflow_rayleigh`, $9.49\text{ kW/GW}$ MC P50).
* **2-Stroke Slow-Speed Marine Diesel Ships (`diesel_2stroke_waste_heat`) — Tier 1 `ROBUST` Winner: 2-Stage NF Flash de Laval (`flash_delaval`):** Because the $255\text{ °C}$ exhaust ceiling requires $139.60\text{ kW}$ of paid electric trim/HX parasitic power to reach $282.0\text{ °C}$ ($10.25\text{ MPa}$, $N = 259$), total electrical power rises to **$164.56\text{ kW}$** (**$36.12\text{ kW/GW}$** nominal; **$39.17\text{ kW/GW}$** MC P50; **$87.20\%$** MC feasible; Climate COP **$27{,}683$**). It remains the clear `ROBUST` deployable winner. A high-upside R&D variant, **Air-Seeded Flash de Laval** (`hybrid_flash_effervescent`, $240.3\text{ °C}$, $3.87\text{ MPa}$, GLR $0.191$, $472\text{ µm}$ throat, $N = 451$), drops total power to **$122.79\text{ kW}$** (**$23.71\text{ kW/GW}$** nominal; **$25.99\text{ kW/GW}$** MC P50), staying strictly below the $255\text{ °C}$ exhaust ceiling, but is currently graded `[MARG]` ($40.52\%$ MC feasible) pending bench validation of its $\pm 22\%$ droplet-size uncertainty and $5.97/6.00$ complexity margin.
* **Electric / Wind Zero-Waste-Heat Ships (`electric_zero_heat`) — Tier 1 `ROBUST` Winner: Lorenz-HP Warm Effervescent (`warm_effervescent`):** Pairing a $22.0\text{ MPa}$ 4-stage intercooled marine air compressor (GLR $0.844$, $150\text{ µm}$ orifice, $L/D = 1.50$, $N = 956$) with an industrial transcritical $\text{CO}_2$ gliding-temperature Lorenz heat pump ($\text{COP} = 3.14$, heating $19.32\text{ L/min}$ of acid-degassed seawater to $98.8\text{ °C}$ for $33.11\text{ kW}_e$ with **zero nanofiltration membranes**) achieves **$265.28\text{ kW}$** total electrical power (**$76.52\text{ kW/GW}$** nominal; **$79.95\text{ kW/GW}$** MC P50; **$89.43\%$** MC feasible; Climate COP **$13{,}069$**). This outperforms the published Harrison et al. (2025) $417\text{ kW}$ ambient effervescent anchor by **$1.57\times$** in electrical power ($1.60\times$ vs. our identically configured $424.0\text{ kW}$ ambient simulator baseline and $1.51\times$ in $\text{kW/GW}$ cooling) and beats electrically heated Flash de Laval by **$2.05\times$** at MC P50 ($79.95$ vs. $164.08\text{ kW/GW}$).

### 1.3 Why the Winners Beat the Top Alternatives

* **Why 2-Stage NF Flash de Laval beats Hot-RO Blend Flash (`hot_ro_flash`) on marine diesels:** Hot-RO Flash avoids NF membranes by heating reverse-osmosis (RO) permeate to $315\text{--}323\text{ °C}$ and blending it $4.6\text{--}6.9:1$ with cold raw seawater milliseconds before the throat. However, diluting salinity down to $0.64\text{--}0.88\%$ shrinks dry CCN diameter to $41.9\text{--}46.2\text{ nm}$ (below the $52\text{--}54\text{ nm}$ critical activation diameter in weak updrafts), dropping activated CCN yield to $47\text{--}51\%$ vs. $68\text{--}69\%$ for NF Flash. That requires $1.48\times$ more water ($53.96$ vs. $36.43\text{ L/min}$ on 4-stroke), higher pumping and heating loads ($83.79\text{ kW}$ on 4-stroke; $371.56\text{ kW}$ on 2-stroke), and leaves Hot-RO `[MARG]` ($59.9\text{--}69.5\%$ MC feasible) due to unvalidated millisecond micromixing kinetics.
* **Why 2-Stage NF Flash & Lorenz-HP Warm Effervescent beat Steam Ejector (`steam_ejector_flash`) and Preheated Flow-Blurring (`preheated_flow_blurring`):** Under strict 1st/2nd-law accounting and Harrison-anchored two-phase choked sonic flow, Exhaust Gas Economizer (EGE) steam ejectors ($1.8\text{ MPa}$, GLR $0.83$) require $1.61\text{ kg/s}$ of boiler steam ($>3.3\text{ MW}_{\text{th}}$), exhausting ship heat capacity and blowing past the $50\text{ m}^2$ deck limit ($130.1\text{ m}^2$, `INFEAS`). Rugged CNC Flow-Blurring requires a coaxial gap $H = 0.25 D \ge 150\text{ µm}$ ($D \ge 600\text{ µm}$); at high pressure ($4.8\text{ MPa}$, GLR $1.45$) its low-pressure backflow advantage vanishes into standard pneumatic breakup, demanding $>1{,}005\text{ kW}$ of air compression and $66.2\text{ m}^2$ of deck space (`INFEAS`).
* **Why Lorenz-HP Warm Effervescent beats Flash de Laval on Electric/Wind ships:** Without free engine exhaust heat, boiling $34.6\text{ L/min}$ of seawater to $286.6\text{ °C}$ electrically consumes $661.1\text{ kW}$ of direct thermal power ($685.5\text{ kW}$ total, $150.9\text{ kW/GW}$). By contrast, raising $19.3\text{ L/min}$ only to $98.8\text{ °C}$ via a $\text{COP}=3.14$ heat pump cuts liquid surface tension by $19\%$ (from $72.8$ to $59.1\text{ mN/m}$) for just $33.1\text{ kW}_e$, shrinking effervescent droplet size and coarse-tail mass without crossing the $105\text{ °C}$ $\text{CaSO}_4$ anhydrite scaling threshold—slashing total power to $265.3\text{ kW}$.
* **Why Tier 1 Metal Winners beat Tier 2 Clean-Room MEMS (`crossflow_rayleigh`) & Track-Etched Membranes (`cots_membrane_rayleigh`) for Near-Term Sea Deployment:** While $0.87\text{ µm}$ silicon MEMS jets achieve the lowest theoretical power ($56.3\text{--}61.0\text{ kW}$, $8.5\text{--}10.6\text{ kW/GW}$), they require **$83\text{--}85\text{ million}$ sub-micron pores** ($163\text{ million}$ for track-etched sheets), $101\text{--}142\text{ L/min}$ of $7\text{--}10:1$ RO-diluted seawater, fail both clogging ($\ge 4.88 > 4.5$) and complexity/deck constraints (`0.00%` MC feasible), and demand semiconductor clean-room wafer fabrication vulnerable to marine biofouling.

---

## 2. Master Ranked Comparison Table (Tier 1 Shop-Buildable Winners vs. Tier 2 Benchmarks)

Every value below is taken verbatim from the 40-bin CUDA GPU optimization dataset ([`benchmark_results.json`](benchmark_results.json)). Status codes:
* **`ROBUST`:** Satisfies all Tier 1 shop-buildable and shipboard constraints at both nominal and chance-constrained adverse epistemic corners ($\approx 80\text{--}89\%$ 10k-sample MC feasibility).
* **`MARG` (Marginal):** Nominally feasible within Tier 1 limits, but fails the adverse epistemic corner ($40\text{--}71\%$ MC feasibility); requires targeted bench R&D to narrow uncertainty before shipboard deployment.
* **`INFEAS` (Infeasible / Tier 2 Benchmark):** Violates Tier 1 manufacturing limits (`cleanroom_mems` / `exotic_membrane_micro`) or hard shipboard constraints (`clog > 4.5`, `complexity > 6.0`, or `deck > 50.0 m²`).

### 2.1 Complete 3-Regime Master Ranking (All 9 Architectures × 3 Thermodynamic Regimes)

| Regime | Status | Architecture | Mfg Tier | Total Power (kW) | kW / $10^{15}$ Act. CCN/s | Nom. kW/GW | Robust kW/GW | Climate COP | 10k GPU MC P10 / P50 / P90 / P95 (kW/GW) | MC Feas % | Water Flow (L/min) | Min Orifice / Throat (µm) | Nozzle Count $N$ | Clog / Comp / Deck ($\text{m}^2$) |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **4-Stroke Diesel** ($T \le 365\text{ °C}$) | **`ROBUST`** | **2-Stage NF Flash de Laval** (`flash_delaval`) | `cnc_dmls_cots` | **57.77** | **84.2** | **12.53** | **17.84** | **79,783** | **7.43 / 13.68 / 24.40 / 28.34** | **79.57%** | 36.43 | 220.0 | 364 | 4.25 / 5.43 / 36.04 |
| 4-Stroke Diesel | `ROBUST` | Warm Effervescent (`warm_effervescent`) | `cnc_dmls_cots` | 230.15 | 453.9 | 64.28 | 104.06 | 15,557 | 34.28 / 67.68 / 126.93 / 151.45 | 88.15% | 24.56 | 150.0 | 1,028 | 2.82 / 5.77 / 38.43 |
| 4-Stroke Diesel | `MARG` | Air-Seeded Flash (`hybrid_flash_effervescent`) | `cnc_dmls_cots` | 123.79 | 160.4 | 23.85 | 32.78 | 41,920 | 13.09 / 26.17 / 50.57 / 59.55 | 39.55% | 42.18 | 518.6 | 368 | 1.90 / 6.00 / 38.14 |
| 4-Stroke Diesel | `MARG` | Hot-RO Blend Flash (`hot_ro_flash`) | `cnc_dmls_cots` | 83.79 | 177.5 | 22.73 | 39.10 | 43,985 | 11.76 / 23.66 / 45.00 / 54.01 | 69.48% | 53.96 | 256.6 | 250 | 4.05 / 4.59 / 43.20 |
| 4-Stroke Diesel | `INFEAS` | Clean-Room MEMS (`crossflow_rayleigh`) | `cleanroom_mems` | 56.26 | 67.0 | 8.56 | 8.56* | 116,796 | 5.57 / 9.49 / 15.97 / 18.17 | 0.00% | 100.82 | 0.87 | 85,430,533 | 4.88 / 6.13 / 50.00 |
| 4-Stroke Diesel | `INFEAS` | Track-Etched Sheet (`cots_membrane_rayleigh`) | `exotic_membrane_micro` | 95.56 | 119.6 | 15.23 | 15.23* | 65,646 | — (not MC-swept) | 0.00% | 142.05 | 0.82 | 162,615,477 | 4.93 / 5.31 / 67.76 |
| 4-Stroke Diesel | `INFEAS` | Electro-Flow-Focusing (`flow_focusing`) | `cleanroom_mems` | 308.65 | 376.6 | 47.93 | 47.93* | 20,866 | — (not MC-swept) | 0.00% | 0.79 | 55.0 | 2,902,230 | 4.01 / 10.00 / 15.92 |
| 4-Stroke Diesel | `INFEAS` | Preheated Flow-Blurring (`preheated_flow_blurring`) | `cnc_dmls_cots` | 1,060.52 | 1,528.3 | 259.77 | 259.77* | 3,850 | — (not MC-swept) | 0.00% | 76.44 | 198.6 | 896 | 2.48 / 4.50 / 66.18 |
| 4-Stroke Diesel | `INFEAS` | EGE Steam Ejector (`steam_ejector_flash`) | `cnc_dmls_cots` | 2,523.94 | 3,203.4 | 535.33 | 535.33* | 1,868 | — (not MC-swept) | 0.00% | 113.66 | 766.3 | 3,000 | 1.39 / 5.95 / 130.11 |
| **2-Stroke Diesel** ($T \le 255\text{ °C}$) | **`ROBUST`** | **2-Stage NF Flash de Laval** (`flash_delaval`) | `cnc_dmls_cots` | **164.56** | **242.7** | **36.12** | **51.24** | **27,683** | **20.72 / 39.17 / 71.48 / 83.67** | **87.20%** | 36.98 | 220.0 | 259 | 3.92 / 5.44 / 38.36 |
| 2-Stroke Diesel | `ROBUST` | Warm Effervescent (`warm_effervescent`) | `cnc_dmls_cots` | 230.15 | 453.9 | 64.28 | 104.05 | 15,557 | 34.29 / 67.66 / 127.03 / 151.45 | 88.14% | 24.57 | 150.0 | 1,028 | 2.82 / 5.77 / 38.43 |
| 2-Stroke Diesel | `MARG` | **Air-Seeded Flash** (`hybrid_flash_effervescent`) | `cnc_dmls_cots` | **122.79** | **159.6** | **23.71** | **32.66** | **42,172** | **13.00 / 25.99 / 50.22 / 59.26** | **40.52%** | 41.39 | 472.0 | 451 | 2.00 / 5.97 / 42.48 |
| 2-Stroke Diesel | `MARG` | Hot-RO Blend Flash (`hot_ro_flash`) | `cnc_dmls_cots` | 371.56 | 731.4 | 96.08 | 157.34 | 10,408 | 49.60 / 100.67 / 194.09 / 235.47 | 59.87% | 49.07 | 224.8 | 262 | 4.25 / 4.70 / 43.60 |
| 2-Stroke Diesel | `INFEAS` | Clean-Room MEMS (`crossflow_rayleigh`) | `cleanroom_mems` | 56.26 | 66.6 | 8.51 | 8.51* | 117,480 | 5.55 / 9.44 / 15.87 / 18.04 | 0.00% | 100.82 | 0.87 | 85,430,533 | 4.88 / 6.13 / 50.00 |
| 2-Stroke Diesel | `INFEAS` | Track-Etched Sheet (`cots_membrane_rayleigh`) | `exotic_membrane_micro` | 95.56 | 118.9 | 15.15 | 15.15* | 65,987 | — (not MC-swept) | 0.00% | 142.05 | 0.82 | 162,615,477 | 4.93 / 5.31 / 67.76 |
| 2-Stroke Diesel | `INFEAS` | Electro-Flow-Focusing (`flow_focusing`) | `cleanroom_mems` | 308.65 | 376.6 | 47.93 | 47.93* | 20,866 | — (not MC-swept) | 0.00% | 0.79 | 55.0 | 2,902,230 | 4.01 / 10.00 / 15.92 |
| 2-Stroke Diesel | `INFEAS` | Preheated Flow-Blurring (`preheated_flow_blurring`) | `cnc_dmls_cots` | 1,060.52 | 1,528.3 | 259.77 | 259.77* | 3,850 | — (not MC-swept) | 0.00% | 76.44 | 198.6 | 896 | 2.48 / 4.50 / 66.18 |
| 2-Stroke Diesel | `INFEAS` | EGE Steam Ejector (`steam_ejector_flash`) | `cnc_dmls_cots` | 3,408.15 | 4,236.8 | 712.25 | 712.25* | 1,404 | — (not MC-swept) | 0.00% | 113.65 | 766.3 | 3,000 | 1.39 / 5.95 / 130.11 |
| **Electric / Wind** (Zero Heat) | **`ROBUST`** | **Lorenz-HP Warm Effervescent** (`warm_effervescent`) | `cnc_dmls_cots` | **265.28** | **550.1** | **76.52** | **127.88** | **13,069** | **40.31 / 79.95 / 150.86 / 181.08** | **89.43%** | 19.32 | 150.0 | 956 | 2.82 / 5.56 / 39.31 |
| Electric / Wind | `ROBUST` | 2-Stage NF Flash de Laval (`flash_delaval`) | `cnc_dmls_cots` | 685.54 | 1,024.3 | 150.91 | 221.03 | 6,627 | 85.87 / 164.08 / 303.45 / 358.84 | 84.43% | 34.63 | 220.0 | 236 | 4.25 / 5.49 / 32.54 |
| Electric / Wind | `MARG` | Air-Seeded Flash (`hybrid_flash_effervescent`) | `cnc_dmls_cots` | 771.76 | 1,013.0 | 150.16 | 213.16 | 6,660 | 79.28 / 164.32 / 328.17 / 391.97 | 39.79% | 42.47 | 530.9 | 357 | 1.87 / 6.00 / 37.95 |
| Electric / Wind | `MARG` | Hot-RO Blend Flash + US (`hot_ro_flash`) | `cnc_dmls_cots` | 992.77 | 2,014.8 | 262.18 | 452.91 | 3,814 | 133.23 / 275.08 / 539.97 / 656.70 | 70.58% | 49.59 | 241.0 | 236 | 4.25 / 5.47 / 39.15 |
| Electric / Wind | `INFEAS` | Clean-Room MEMS (`crossflow_rayleigh`) | `cleanroom_mems` | 61.02 | 85.2 | 10.63 | 10.63* | 94,046 | 6.79 / 11.77 / 20.19 / 22.91 | 0.00% | 100.87 | 0.87 | 83,079,605 | 4.88 / 6.13 / 50.00 |
| Electric / Wind | `INFEAS` | Electro-Flow-Focusing (`flow_focusing`) | `cleanroom_mems` | 310.39 | 376.1 | 47.91 | 47.91* | 20,872 | — (not MC-swept) | 0.00% | 0.80 | 55.0 | 2,919,184 | 4.01 / 10.00 / 15.94 |
| Electric / Wind | `INFEAS` | Track-Etched Sheet (`cots_membrane_rayleigh`) | `exotic_membrane_micro` | 630.42 | 895.2 | 111.87 | 111.87* | 8,939 | — (not MC-swept) | 0.00% | 142.05 | 0.82 | 162,614,424 | 4.93 / 5.31 / 67.79 |
| Electric / Wind | `INFEAS` | Preheated Flow-Blurring (`preheated_flow_blurring`) | `cnc_dmls_cots` | 1,575.14 | 2,415.9 | 403.91 | 403.91* | 2,476 | — (not MC-swept) | 0.00% | 76.42 | 198.5 | 897 | 2.48 / 4.49 / 66.18 |
| Electric / Wind | `INFEAS` | EGE Steam Ejector (`steam_ejector_flash`) | `cnc_dmls_cots` | 5,633.75 | 7,416.9 | 1,226.51 | 1,226.51* | 815 | — (not MC-swept) | 0.00% | 113.38 | 766.5 | 3,000 | 1.39 / 5.95 / 130.11 |

*\*For `INFEAS` architectures, the optimizer returns nominal single-point `kW/GW` rather than a 5-point weather-robust average because hard Tier 1/shipboard constraints are already violated; `crossflow_rayleigh` was additionally evaluated through the full 10,000-sample GPU Monte Carlo suite as the thermodynamic ceiling benchmark.*

### 2.2 Quantified Headroom: Tier 1 Shop-Buildable Winners vs. Tier 2 Clean-Room Silicon MEMS (`crossflow_rayleigh`)

| Thermodynamic Regime | Tier 1 `ROBUST` Winner | Tier 1 MC P50 (Nom.) kW/GW | Tier 2 MEMS MC P50 (Nom.) kW/GW | Extra Gain Unlocked by MEMS (MC P50 / Nom.) | Share of MEMS Ceiling Captured by Tier 1 Metal | Strategic Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **4-Stroke Diesel Waste Heat** | 2-Stage NF Flash de Laval | 13.68 (12.53) | 9.49 (8.56) | **1.44×** (1.46×) | **69.4%** (68.3%) | **Build metal Flash now.** Clean-room MEMS adds only ~1.44× gain at vastly higher clogging risk and wafer-fab cost. |
| **2-Stroke Diesel Waste Heat** | 2-Stage NF Flash de Laval | 39.17 (36.12) | 9.44 (8.51) | **4.15×** (4.24×) | **24.1%** (23.6%) | **Deploy Flash now; validate Air-Seeded Flash** (which narrows the MEMS gap to 2.75× at 25.99 kW/GW P50). |
| **Electric / Wind Zero Heat** | Lorenz-HP Warm Effervescent | 79.95 (76.52) | 11.77 (10.63) | **6.80×** (7.20×) | **14.7%** (13.9%) | **Deploy Lorenz-HP Effervescent now** (1.57× vs. Harrison 2025); long-term R&D for zero-heat vessels has the highest payoff from anti-fouling micro-jet arrays. |

---

## 3. CAD-Ready Nozzle Specifications & Metallurgy

All three Tier 1 designs are directly manufacturable with standard 5-axis CNC turning/milling, Direct Metal Laser Sintering (DMLS), precision micro-EDM (Electrical Discharge Machining), and abrasive flow machining (AFM) without silicon clean-room facilities.

### 3.1 Design A (Primary Marine Diesel Winner): 2-Stage NF Flash de Laval Nozzle (`flash_delaval`)

Optimized for both 4-stroke ($286.6\text{ °C}$) and 2-stroke ($282.0\text{ °C}$) marine diesel waste-heat ships, Design A accelerates pressurized, subcooled, 2-stage nanofiltration-softened seawater through a choked micro-throat into a conical supersonic two-phase diverging bell where explosive homogeneous/heterogeneous boiling shatters the brine into sub-micron CCN with **zero air compressors and zero ultrasonics**.

```text
          Rounded Entry (R >= 330 um)      Throat Dt = 220 um
          30-45 deg Convergent             Land Lt = 110-220 um      Diverging Bell (half-angle = 6.0 deg)
   =======\                               |====|                     /====================================
           \______________________________|    |____________________/
   Inlet ->   Subcooled 2-Stage NF Brine   ->  Choked Flash Start ->  Supersonic Two-Phase Expansion  ->  Exit
   286.6 C,   8.14 MPa (4-stroke)              (x = 0 -> 0.311)       L_div = 2.99 mm, De = 848.6 um      248.5 m/s
   282.0 C,  10.25 MPa (2-stroke)              (x = 0 -> 0.299)       L_div = 2.94 mm, De = 835.5 um      260.2 m/s
           /------------------------------|    |--------------------\
   =======/                               |====|                     \====================================
```

| Specification Parameter | 4-Stroke Ship Variant (`diesel_4stroke`) | 2-Stroke Ship Variant (`diesel_2stroke`) | Manufacturing / Control Tolerance |
| :--- | :---: | :---: | :--- |
| **Inlet Brine Temperature ($T_{\text{in}}$)** | $286.59\text{ °C}$ | $282.03\text{ °C}$ | $\pm 1.5\text{ °C}$ (PID electric trim loop) |
| **Saturation Pressure ($P_{\text{sat}}(T_{\text{in}})$)** | $7.079\text{ MPa}$ | $6.615\text{ MPa}$ | IAPWS-95 curve |
| **Inlet Header Pressure ($P_{\text{in}}$)** | $8.141\text{ MPa}$ ($P_{\text{in}}/P_{\text{sat}} = 1.15$) | $10.254\text{ MPa}$ ($P_{\text{in}}/P_{\text{sat}} = 1.55$) | $\pm 0.15\text{ MPa}$; hard low-trip at $1.12\,P_{\text{sat}}$ |
| **Upstream Subcooling Margin ($\Delta T_{\text{sub}}$)** | $9.64\text{ K}$ ($T_{\text{sat}} = 296.23\text{ °C}$) | $30.82\text{ K}$ ($T_{\text{sat}} = 312.85\text{ °C}$) | Mandatory $\Delta T_{\text{sub}} \ge 8.0\text{ K}$ |
| **Throat Diameter ($D_t$)** | $220.04\text{ µm}$ (spec: $220\text{ µm}$) | $220.00\text{ µm}$ (spec: $220\text{ µm}$) | $\pm 5\text{ µm}$ (micro-EDM / wire ream) |
| **Exit-to-Throat Area Ratio ($AR = (D_e/D_t)^2$)** | $14.873$ | $14.424$ | $\pm 0.5$ |
| **Bell Exit Diameter ($D_e = D_t\sqrt{AR}$)** | $848.6\text{ µm}$ | $835.5\text{ µm}$ | $\pm 10\text{ µm}$ |
| **Divergence Half-Angle ($\theta_{\text{div}}$)** | $6.00^\circ$ ($5.999^\circ$) | $5.98^\circ$ ($5.983^\circ$) | $\pm 0.5^\circ$ (prevents boundary-layer separation) |
| **Diverging Bell Length ($L_{\text{div}} = \frac{D_e - D_t}{2\tan\theta_{\text{div}}}$)** | $2.991\text{ mm}$ ($\approx 3.0\text{ mm}$) | $2.936\text{ mm}$ ($\approx 2.94\text{ mm}$) | $\pm 0.05\text{ mm}$ |
| **Inlet Convergence Geometry** | $30\text{--}45^\circ$ cone, fillet $R/D_t \ge 1.5$ ($R \ge 330\text{ µm}$) | Same | Suppresses vena-contracta cavitation |
| **Parallel Throat Land ($L_t$)** | $110\text{--}220\text{ µm}$ ($0.5\text{--}1.0\,D_t$) | Same | Ensures reproducible choking plane |
| **Internal Surface Roughness ($R_a$)** | $\le 0.8\text{ µm}$ (throat & bell) | $\le 0.8\text{ µm}$ | DMLS blank $\to$ micro-EDM/CNC $\to$ AFM polish |
| **Active Nozzle Count ($N$)** | $364$ nozzles | $259$ nozzles | Modular 48-nozzle cassette bars (8 bars / 6 bars) |
| **Liquid Flow Rate per Nozzle** | $100.09\text{ mL/min}$ ($1.710\text{ g/s}$) | $142.77\text{ mL/min}$ ($2.439\text{ g/s}$) | Total: $36.43\text{ L/min}$ / $36.98\text{ L/min}$ |
| **Exit Vapor Quality ($x_{\text{exit}}$) / Velocity** | $0.311$ / $248.5\text{ m/s}$ | $0.299$ / $260.2\text{ m/s}$ | Inlet $S=2.65\%$, exit droplet $S=3.78\text{--}3.84\%$ |
| **Predicted Droplet Spectrum** | $d_{\text{wet}} = 279.6\text{ nm}$, $d_{\text{dry}} = 73.5\text{ nm}$, $\text{GSD} = 1.899$ | $d_{\text{wet}} = 281.6\text{ nm}$, $d_{\text{dry}} = 73.7\text{ nm}$, $\text{GSD} = 1.900$ | $68.6\%$ / $67.8\%$ activated CCN yield |

* **Metallurgy Specification:** **Inconel 625 (UNS N06625)** or **Ti-6Al-4V Grade 5** (upgrade to **Ti-Grade 7, Pd-stabilized**, if dissolved $O_2$ excursions above $50\text{ ppb}$ are expected). Because the upstream vacuum membrane contactor degasses dissolved $O_2$ to $<20\text{ ppb}$ alongside $\text{CO}_2$, Inconel 625 and Ti-Gr5/Gr7 exhibit near-zero pitting and chloride stress-corrosion cracking (SCC) rates in $286\text{ °C}$ $2.65\%$ NaCl brine.
* **Manifold Modularity & Guard Filtration:** Group nozzles into **swappable 48-nozzle linear cassette bars** (pitch $40\text{--}50\text{ mm}$ between nozzles to curb near-field jet coagulation): $8 \times 48 = 384$ ports for 4-stroke ($364$ active + $20$ valved spares) and $6 \times 48 = 288$ ports for 2-stroke ($259$ active + $29$ spares). Each cassette bar incorporates an individual high-pressure isolation ball valve, a quick-disconnect Grayloc/Swagelok cone-and-thread fitting, and an inline **$50\text{ µm}$ absolute sintered 316L/Inconel 625 last-chance guard filter** ($<23\%$ of throat diameter, preventing any debris from reaching the $220\text{ µm}$ throat).

---

### 3.2 Design B (2-Stroke High-Upside R&D Option): Air-Seeded Flash de Laval (`hybrid_flash_effervescent`)

Designed specifically to sit **below the $255\text{ °C}$ 2-stroke exhaust ceiling**, Design B injects a small micro-bubble air stream (GLR $= 0.191$) upstream of a much wider $472\text{ µm}$ de Laval throat, cutting clogging risk in half ($2.00$ vs. $3.92$), trimming total power to $122.79\text{ kW}$, and lifting activated CCN yield to $76.9\%$.

| Specification Parameter | 2-Stroke R&D Specification (`diesel_2stroke`) | Engineering / Tolerance Notes |
| :--- | :---: | :--- |
| **Brine Temperature / Header Pressure** | $240.25\text{ °C}$ / $3.866\text{ MPa}$ ($P_{\text{sat}} = 3.362\text{ MPa}$, $P_{\text{in}}/P_{\text{sat}} = 1.15$) | $\Delta T_{\text{sub}} = 8.09\text{ K}$ ($T_{\text{sat}} = 248.34\text{ °C}$) |
| **Air Injection Pressure & Check Valve** | $4.116\text{ MPa}$ compressor discharge ($\Delta P_{\text{cv}} = 0.25\text{ MPa}$) | Mandatory positive check-valve $\Delta P$ prevents hot brine backflow |
| **Gas-to-Liquid Mass Ratio (GLR)** | $0.1906\text{ kg}_{\text{air}}/\text{kg}_{\text{brine}}$ | $0.1347\text{ kg/s}$ total air ($0.299\text{ g/s}$ per nozzle) |
| **Throat / Exit Diameter ($D_t$ / $D_e$)** | $D_t = 472.0\text{ µm}$ / $D_e = 1{,}539.5\text{ µm}$ ($AR = 10.637$) | $\pm 8\text{ µm}$ throat (rugged CNC/EDM) |
| **Diverging Bell Geometry** | $\theta_{\text{div}} = 10.0^\circ$, $L_{\text{div}} = 3.027\text{ mm}$ | $R_a \le 0.8\text{ µm}$ |
| **Coaxial Air-Sparging Sleeve** | Porous sintered **Ti-Gr7 or Hastelloy C-276**, $5\text{--}10\text{ µm}$ pore rating | $8\text{--}12\text{ mm}$ sleeve length, $2.5\text{ mm}$ ID upstream of convergence |
| **Nozzle Count ($N$) & Flow Rates** | $N = 451$ nozzles; $41.39\text{ L/min}$ total ($91.77\text{ mL/min}$, $1.568\text{ g/s}$ per nozzle) | $10 \times 48$-nozzle modular cassettes ($480$ ports) |
| **Exit State & Aerosol Output** | $x_{\text{exit}} = 0.249$, $v_{\text{exit}} = 296.4\text{ m/s}$; $d_{\text{wet}} = 337.3\text{ nm}$, $d_{\text{dry}} = 86.2\text{ nm}$, $\text{GSD} = 1.831$ | $5{,}178.3\text{ MW}$ cooling ($23.71\text{ kW/GW}$ nom., $25.99\text{ kW/GW}$ P50) |

* **Mandatory Metallurgy Specification:** **Titanium Grade 7 (Ti-0.15Pd)** or **Hastelloy C-276 (UNS N10276)** is strictly mandatory for the mixing chamber, porous sparger, throat, and downstream manifold. Injecting $4.1\text{ MPa}$ compressed air introduces high partial-pressure dissolved oxygen into $240\text{ °C}$ hot chloride brine; standard 316L, Super Duplex, and unalloyed Grade 2/Grade 5 titanium face rapid crevice corrosion and chloride SCC under oxygenated hot-brine conditions.
* **Why Currently Graded `[MARG]` ($40.52\%$ MC Feasible):** In the 10,000-sample CUDA Monte Carlo sweep, Design B sits directly against the complexity ceiling (`5.97 / 6.00`) due to combining 2-stage NF, a $4.1\text{ MPa}$ air compressor, and hot-$\text{O}_2$ metallurgy, while carrying an unvalidated $\pm 22\%$ epistemic droplet-size uncertainty. When adverse perturbations increase droplet size, nozzle count and deck/complexity constraints trip. **Bench-test Phase 2** specifically targets cutting $d_{\text{wet}}$ uncertainty below $\pm 15\%$ (well under the $\pm 22\%$ R&D threshold) and verifying simplified manifold packaging to unlock promotion to `ROBUST`.

---

### 3.3 Design C (Zero-Waste-Heat Electric/Wind Winner): Lorenz-HP Warm Effervescent Nozzle (`warm_effervescent`)

Designed for zero-emission electric or wind-assisted vessels with zero engine waste heat, Design C replaces ambient $20\text{ °C}$ effervescent atomization (Harrison et al. 2025) with acid-degassed seawater pre-warmed to $98.8\text{ °C}$ by a gliding-temperature transcritical $\text{CO}_2$ heat pump ($\text{COP} = 3.14$), cutting surface tension by $19\%$ without needing nanofiltration membranes.

```text
          22.0 MPa Intercooled Air (GLR = 0.844)
                         |
                         v  [200 um wall / 5-20 um pore Sintered Aerator Sleeve]
   ===================[:::::]===================
   98.8 C, 22.0 MPa   |:::::|   Annular-Mist    \   Orifice D = 150 um
   Acid-Degassed SW ->|     |-> Mixing Chamber   ===|   L/D = 1.50 (L = 225 um) -> 355.6 m/s Spray
   (No NF Required!)  |:::::|   ID 3-4 mm, L=20mm/
   ===================[:::::]===================
```

| Specification Parameter | Electric / Wind Specification (`electric_zero_heat`) | Engineering / Tolerance Notes |
| :--- | :---: | :--- |
| **Inlet Seawater Temperature ($T_{\text{in}}$)** | $98.76\text{ °C}$ ($P_{\text{sat}} = 0.101\text{ MPa}$) | Safely below $105\text{ °C}$ $\text{CaSO}_4$ anhydrite threshold — **no NF needed** |
| **Air & Liquid Header Pressure ($P_{\text{air}}$)** | $22.00\text{ MPa}$ (4-stage intercooled marine compressor) | $\Delta T_{\text{sub}} = 275.0\text{ K}$ (zero upstream boiling risk) |
| **Gas-to-Liquid Mass Ratio (GLR)** | $0.8439\text{ kg}_{\text{air}}/\text{kg}_{\text{water}}$ | $0.2785\text{ kg/s}$ total air ($0.291\text{ g/s}$ per nozzle) |
| **Exit Orifice Diameter ($D_o$) & Land ($L/D$)** | $D_o = 150.0\text{ µm}$, $L/D = 1.500$ ($L = 225.0\text{ µm}$) | $\pm 3\text{ µm}$ orifice; $45^\circ$ rounded entry; $R_a \le 0.4\text{ µm}$ |
| **Internal Aeration Chamber** | $3.0\text{--}4.0\text{ mm}$ ID $\times\ 18\text{--}25\text{ mm}$ length | Coaxial $200\text{ µm}$-wall sintered 316L/Ti mixing sleeve ($5\text{--}20\text{ µm}$ pores) |
| **Nozzle Count ($N$) & Flow Rates** | $N = 956$ nozzles; $19.32\text{ L/min}$ total ($20.20\text{ mL/min}$, $0.345\text{ g/s}$ per nozzle) | $20 \times 48$-nozzle cassettes ($960$ ports) with $35\text{ µm}$ guard filters |
| **Exit State & Aerosol Output** | $x_{\text{exit}} = 0.000$, $v_{\text{exit}} = 355.6\text{ m/s}$; $d_{\text{wet}} = 165.0\text{ nm}$, $d_{\text{dry}} = 42.0\text{ nm}$, $\text{GSD} = 1.981$ | $3{,}466.9\text{ MW}$ cooling ($76.52\text{ kW/GW}$ nom., $79.95\text{ kW/GW}$ P50) |
| **Thermal Supply** | Transcritical $\text{CO}_2$ Lorenz Heat Pump ($103.95\text{ kW}_{\text{th}}$ for $33.11\text{ kW}_e$, $\text{COP} = 3.14$) | $20\text{ °C}$ ocean heat source $\to 98.8\text{ °C}$ sink |

* **Metallurgy Specification:** **Duplex 2205 (UNS S32205)** or **Super Duplex 2507 (UNS S32750)** for the $22\text{ MPa}$ pump wet-end, heat-pump gas cooler, and distribution manifolds; **Ti-6Al-4V** nozzle bodies with press-fit **sapphire or cobalt-free tungsten-carbide (WC-Ni)** $150\text{ µm}$ orifice inserts to withstand continuous $355.6\text{ m/s}$ two-phase seawater erosion. At $98.8\text{ °C}$, Super Duplex 2507 (PREN $>40$) and Ti-6Al-4V operate well within their proven marine chloride-corrosion envelope even with aerated seawater.

### 3.4 Zero-NF Alternative Note: Hot-RO Blend Flash (`hot_ro_flash`, `[MARG]`)

For ship operators who already carry excess **Seawater Reverse Osmosis (SWRO)** capacity and wish to avoid specialized 2-stage NF membranes entirely, **Hot-RO Blend Flash** heats pure RO permeate ($47.1\text{ L/min}$ on 4-stroke) to $315.0\text{ °C}$ ($12.14\text{ MPa}$) and injects cold raw seawater ($6.8\text{ L/min}$; $6.90:1$ blend ratio) inside a compact coaxial micromixer ($L/D = 12.0$) milliseconds before a $256.6\text{ µm}$ de Laval throat ($AR = 15.09$, $D_e = 996.9\text{ µm}$, $L_{\text{div}} = 2.099\text{ mm}$, $N = 250$). Residence time in the hot mixed zone is engineered to stay far shorter than the Davies-corrected $\text{CaSO}_4$ nucleation induction time. On 4-stroke vessels it achieves **$83.79\text{ kW}$** ($22.73\text{ kW/GW}$ nominal, $23.66\text{ kW/GW}$ MC P50, complexity $4.59$, $69.48\%$ MC feasible), making it an attractive secondary fallback if 2-stage NF fouling proves problematic during Phase 4 endurance tests.

---

## 4. Full Shipboard Balance-of-Plant (BoP) P&ID & Stream Tables

### 4.1 P&ID — System 1: Marine Diesel 2-Stage NF Flash de Laval Skid

For the A2 heat-pump alternative, see the [two-stage steam booster design](steam_booster.html). The 255 °C value below is the direct-heating ceiling. The modeled economizer delivers 245.2 °C. Put the steam condenser upstream of the retained electric heater and the steam evaporator downstream of the economizer on the gas side. The tables here retain the resistance-heated baseline.

```mermaid
flowchart LR
    SW["Seawater Intake (20 C, 3.5% S, 74.4 L/min)"] --> UF["UF Hollow-Fiber Module (0.02 um, Backwashable)"]
    UF --> NF1["NF Stage 1 (SR90, 22 bar, 65% Rec)"]
    NF1 -->|"Brine Reject (35%)"| OB1["Overboard Brine Return"]
    NF1 --> NF2["NF Stage 2 (SR90, 36 bar, 75% Rec, 49% Overall)"]
    NF2 -->|"Stage-2 Reject (25%)"| OB1
    NF2 -->|"Softened Brine (36.4 L/min, 2.65% S, >99.5% SO4-free)"| ACID["HCl Acid Dosing (pH 4.5-5.0)"]
    ACID --> DEGAS["Vacuum Membrane Degasser (CO2 Strip + O2 < 20 ppb)"]
    DEGAS --> PUMP["Triplex Plunger Pump (8.14 MPa 4-stk / 10.25 MPa 2-stk)"]
    PUMP --> HX1["Ti Plate Preheaters (Lube Oil 65 C + Jacket Water 92 C)"]
    HX1 --> HX2["Charge-Air Cooler Recovery (to 160 C)"]
    HX2 --> EGE["Exhaust Gas Economizer (Pinch 15 K: to 286.6 C 4-stk / 255 C 2-stk)"]
    EGE --> TRIM["PID Electric Trim Heater (0 kW 4-stk / 110.5 kW 2-stk)"]
    TRIM --> FILT["50 um Sintered Inconel/316L Guard Filters (1 per Cassette)"]
    FILT --> NOZ["Swappable 48-Nozzle Flash de Laval Cassettes (Dt=220 um, N=364 / 259)"]
    NOZ --> PLUME["Supersonic Flash Plume + Funnel Exhaust Lofting (1e15 CCN/s)"]
```

### 4.2 P&ID — System 2: Electric / Wind Lorenz-HP Warm Effervescent Skid

```mermaid
flowchart LR
    SW2["Seawater Intake (20 C, 3.5% S, 19.32 L/min)"] --> UF2["UF Hollow-Fiber Module (0.02 um)"]
    UF2 --> ACID2["HCl Acid Dosing (pH 4.5-5.0, Anti-CaCO3)"]
    ACID2 --> DEGAS2["Vacuum Membrane CO2 Degasser (No NF Needed)"]
    OCEAN["Ocean Heat Source Loop (20 C Seawater)"] --> LHP["Transcritical CO2 Lorenz Heat Pump (COP 3.14, 33.11 kWe -> 103.95 kWth)"]
    DEGAS2 --> LHP
    LHP -->|"Warm Brine (98.8 C, 19.32 L/min)"| PUMP2["Super Duplex Triplex Pump (22.0 MPa, 9.44 kWe)"]
    AIR["Filtered Marine Air Intake (0.2785 kg/s)"] --> COMP["4-Stage Intercooled Air Compressor (22.0 MPa, 213.61 kWe)"]
    PUMP2 --> FILT2["35 um Sintered Guard Filters"]
    COMP --> DRY["Oil-Free Coalescing Filter & Air Rail"]
    FILT2 --> NOZ2["Warm Effervescent Cassettes (150 um Orifice, L/D=1.50, GLR 0.844, N=956)"]
    DRY --> NOZ2
    NOZ2 --> PLUME2["High-Velocity Effervescent Plume (355.6 m/s, 1e15 CCN/s)"]
```

### 4.3 Exact Shipboard Stream, Power & Footprint Breakdown Table

All mass flows, enthalpies, electrical loads, free waste-heat duties, and deck areas match [`benchmark_results.json`](benchmark_results.json) exactly. Note that on marine diesel ships, the simulator conservatively assesses a $5\%$ electrical parasitic/backpressure/control overhead on all recovered waste heat (`0.05 × p_thermal_free_kw`) inside `p_thermal_paid_kw`.

| Stream / Power / BoP Metric | Design A1: 4-Stroke NF Flash (`flash_delaval`) | Design A2: 2-Stroke NF Flash (`flash_delaval`) | Design B: 2-Stroke Air-Seeded Flash (`hybrid_flash_eff`) | Design C: Electric Lorenz-HP Effervescent (`warm_effervescent`) |
| :--- | ---: | ---: | ---: | ---: |
| **Nozzle Liquid Mass Flow ($\dot{m}_w$)** | $0.6224\text{ kg/s}$ ($36.43\text{ L/min}$) | $0.6317\text{ kg/s}$ ($36.98\text{ L/min}$) | $0.7070\text{ kg/s}$ ($41.39\text{ L/min}$) | $0.3300\text{ kg/s}$ ($19.32\text{ L/min}$) |
| **Raw Seawater Intake (incl. 49% NF2 rec.)** | $1.2702\text{ kg/s}$ ($74.35\text{ L/min}$) | $1.2891\text{ kg/s}$ ($75.46\text{ L/min}$) | $1.4429\text{ kg/s}$ ($84.46\text{ L/min}$) | $0.3300\text{ kg/s}$ ($19.32\text{ L/min}$) |
| **Compressed Air Mass Flow ($\dot{m}_{\text{air}}$)** | $0.0000\text{ kg/s}$ | $0.0000\text{ kg/s}$ | $0.1347\text{ kg/s}$ (GLR $0.191$) | $0.2785\text{ kg/s}$ (GLR $0.844$) |
| **Spray Enthalpy Rise ($h_{\text{in}}$)** | $1{,}117.50\text{ kJ/kg}$ | $1{,}094.97\text{ kJ/kg}$ | $897.34\text{ kJ/kg}$ (+ air heat) | $315.04\text{ kJ/kg}$ |
| **Free Engine Waste Heat Used** | **$695.55\text{ kW}_{\text{th}}$** (100% thermal) | **$581.13\text{ kW}_{\text{th}}$** (84.0% thermal) | **$658.85\text{ kW}_{\text{th}}$** (100% thermal) | $0.00\text{ kW}_{\text{th}}$ |
| **Exhaust Heat Remaining (for Lofting)** | $3{,}653.00\text{ kW}_{\text{th}}$ | $3{,}972.62\text{ kW}_{\text{th}}$ | $3{,}952.31\text{ kW}_{\text{th}}$ | $0.00\text{ kW}_{\text{th}}$ |
| **Compressor Electrical Power** | $0.00\text{ kW}_e$ | $0.00\text{ kW}_e$ | $68.66\text{ kW}_e$ | $213.61\text{ kW}_e$ |
| **High-P Liquid Pump Power** | $6.59\text{ kW}_e$ | $8.43\text{ kW}_e$ | $3.56\text{ kW}_e$ | $9.44\text{ kW}_e$ |
| **Pretreatment Power (UF + NF + Degas)** | $8.26\text{ kW}_e$ | $8.37\text{ kW}_e$ | $9.27\text{ kW}_e$ | $1.04\text{ kW}_e$ |
| **Paid Thermal / Electric Trim / HP Power** | $34.78\text{ kW}_e$ (5% HX parasitic) | $139.60\text{ kW}_e$ ($110.55$ trim + $29.06$ HX) | $32.94\text{ kW}_e$ (5% HX parasitic) | $33.11\text{ kW}_e$ (Lorenz HP, $\text{COP}=3.14$) |
| **Auxiliary Power (Fans / Controls / PLC)** | $8.14\text{ kW}_e$ | $8.16\text{ kW}_e$ | $8.36\text{ kW}_e$ | $8.08\text{ kW}_e$ |
| **TOTAL NET ELECTRICAL POWER** | **$57.77\text{ kW}_e$** | **$164.56\text{ kW}_e$** | **$122.79\text{ kW}_e$** | **$265.28\text{ kW}_e$** |
| **Machinery Skid Footprint / Emitter Span** | $19.48\text{ m}^2$ / $16.56\text{ m}^2$ | $23.29\text{ m}^2$ / $15.06\text{ m}^2$ | $23.93\text{ m}^2$ / $18.56\text{ m}^2$ | $16.27\text{ m}^2$ / $23.04\text{ m}^2$ |
| **TOTAL DECK FOOTPRINT ($\le 50\text{ m}^2$)** | **$36.04\text{ m}^2$** | **$38.36\text{ m}^2$** | **$42.48\text{ m}^2$** | **$39.31\text{ m}^2$** |
| **Activated CCN Rate / Fraction** | $6.859\times 10^{14}\text{ /s}$ ($68.6\%$) | $6.780\times 10^{14}\text{ /s}$ ($67.8\%$) | $7.693\times 10^{14}\text{ /s}$ ($76.9\%$) | $4.822\times 10^{14}\text{ /s}$ ($48.2\%$) |
| **Net Cloud Cooling / Global Fleet Power\*** | $4{,}608.9\text{ MW}$ / $888.5\text{ MW}$ | $4{,}555.6\text{ MW}$ / $2{,}560.8\text{ MW}$ | $5{,}178.3\text{ MW}$ / $1{,}681.0\text{ MW}$ | $3{,}466.9\text{ MW}$ / $5{,}424.4\text{ MW}$ |

*\*Exhaust Economizer Pinch & Footprint Basis: $15\text{ K}$ minimum approach pinch, $80\%$ HX thermal effectiveness, $115\text{ °C}$ (2-stroke) / $120\text{ °C}$ (4-stroke) stack sulfuric acid dewpoint floor, compact plate HX density ($0.008\text{ m}^2/\text{kW}$) below the $160\text{ °C}$ charge-air ceiling, and explicit LMTD/NTU footprint escalation ($0.014\text{ m}^2/\text{kW} \times \text{pinch multiplier}$) in the high-temperature exhaust gas economizer leg. Global Fleet Power is scaled to offset the IMO 2020 marine sulfur radiative forcing benchmark.*

---

## 5. Off-the-Shelf Commercial Bill of Materials (COTS BOM)

### 5.1 Full-Scale Shipboard Skid BOM ($10^{15}\text{ usable CCN/s}$, Containerized 40-ft High-Cube Equivalent)

| Subsystem | Component Description & Duty | Commercial OEM / Model Class Examples | Applicable Systems | Qty / Rating |
| :--- | :--- | :--- | :---: | :--- |
| **Pre-Filtration** | Backwashable hollow-fiber Ultrafiltration ($0.02\text{ µm}$ nominal) + $100\text{ µm}$ basket strainer | DuPont **IntegraFlux SFP-2660** or Toray **HFU-2020N** | A1, A2, B, C | 1 skid ($2\text{--}5\text{ m}^3/\text{h}$) |
| **2-Stage Nanofiltration** | High-sulfate-rejection NF spiral-wound elements ($>99.5\%\ \text{SO}_4^{2-}$ over 2 stages, $49\%$ recovery) + booster pump | DuPont **FilmTec SR90-400** or Veolia/Suez **DK8040F** in 40-bar FRP vessels | A1, A2, B *(not C)* | 2-stage array ($2.5\text{ m}^3/\text{h}$ permeate) |
| **Acid & Degassing** | 32% HCl peristaltic dosing skid (pH 4.5–5.0) + hydrophobic hollow-fiber vacuum membrane contactor ($\text{CO}_2$ + $O_2 < 20\text{ ppb}$) | **Prominent / Grundfos** dosing + **3M Liqui-Cel EXF-8x20** + liquid-ring vacuum pump | A1, A2, B, C | 1 skid ($2.5\text{ m}^3/\text{h}$) |
| **High-P Brine Pump** | Positive-displacement triplex plunger or axial-piston seawater pump, Ti/Super Duplex wet-end + VFD + pulsation dampener | **CAT Pumps 3537HS** (316/Duplex) / **Danfoss APP 2.5–3.5** (Super Duplex) / **Kammerer-Hammelmann** Ti plunger | A1, A2, B, C | 1 duty + 1 standby ($12\text{--}25\text{ MPa}$) |
| **Marine Air Compressor** | Oil-free or synthetic-lubed 4-stage intercooled marine HP air compressor + coalescing filter + air receiver | **Sauer WP4351 / WP5000** (22–30 MPa), **Hamworthy / Sperre**, or **Bauer Verticus** | C ($22\text{ MPa}$); B ($4.1\text{ MPa}$) | C: $250\text{ kW}_e$ / B: $75\text{ kW}_e$ |
| **Lorenz Heat Pump** | Industrial transcritical $\text{CO}_2$ (R744) gliding-temperature marine heat pump ($20\text{ °C}$ seawater evaporator $\to 98.8\text{ °C}$ Ti gas cooler) | **Mayekawa Eco Cute Unimo**, **GEA Grasso**, or **Enerblue Purple CO2** | C only | $110\text{ kW}_{\text{th}}$ ($\sim 35\text{ kW}_e$) |
| **Waste-Heat Cascade** | Titanium gasketed/brazed plate HX (lube oil + jacket + charge air) + finned-tube Inconel 625 exhaust gas economizer | **Alfa Laval T-Series Ti** / **Kelvion** + **Alfa Laval Aalborg / Saacke** EGE coil | A1, A2, B | $600\text{--}750\text{ kW}_{\text{th}}$ total |
| **Electric Trim Heater** | High-pressure Inconel 625 flanged circulation immersion heater with SCR phase-angle PID controller | **Watlow / Chromalox** ASME Sec VIII high-P circulation heater | A1 ($30\text{ kW}$ trim), A2 ($150\text{ kW}$) | 1 unit ($15\text{ MPa}$ rated) |
| **Guard Filtration** | Inline sintered porous metal last-chance filters ($50\text{ µm}$ Flash; $35\text{ µm}$ Effervescent) with $\Delta P$ transmitters | **Mott Corp** or **Porvair** sintered 316L / Inconel 625 / Ti-Gr7 cartridges | A1, A2, B, C | 6–20 (1 per cassette bar) |
| **Nozzle Cassettes** | Swappable 48-nozzle DMLS + micro-EDM + AFM-finished manifold bars with quick-disconnect valves | Custom CNC/DMLS (**Inconel 625 / Ti-6Al-4V** for A; **Ti-Gr7 / C-276** for B; **Super Duplex + WC/Sapphire** for C) | A1 (8), A2 (6), B (10), C (20) | 259–956 active nozzles |
| **Controls & CIP Skid** | Marine-grade PLC (Siemens S7-1500), automated subcooling/pressure interlocks, 500 L CIP tank (freshwater/citric/EDTA) | **Siemens / Endress+Hauser** RTDs, Rosemount P-transmitters, optical DO meter | A1, A2, B, C | 1 integrated cabinet |

### 5.2 Scaled Single-Nozzle Physical Bench-Test Rig BOM (1–5 Interchangeable Nozzles)

| Bench Rig Subsystem | Target Operating Envelope | Commercial Lab / Pilot Hardware Example |
| :--- | :--- | :--- |
| **Feedwater Prep** | $0.02\text{--}0.8\text{ L/min}$ synthetic/natural seawater + 2-stage SR90 NF permeate + HCl/vacuum $\text{CO}_2$/$O_2$ stripping | **Sterlitech SEPA CF / 2540 SR90** bench NF rig + **3M Liqui-Cel MM-1.7x5.5** mini-contactor + 200 L HDPE feed tank |
| **High-P Metering Pump** | $5\text{--}750\text{ mL/min}$ pulse-free up to $25\text{ MPa}$ (Ti / Hastelloy wetted) | **Teledyne ISCO 260D** (Hastelloy C-276) or **Eldex Optos / CAT 2SF** Ti triplex lab pump + Swagelok accumulator |
| **High-P Preheater** | $20\text{--}310\text{ °C}$ at $25\text{ MPa}$ (Inconel 625 / Hastelloy C-276 coiled tube, $6\text{ kW}_e$) | Custom $1/4\text{"}$ OD Inconel 625 coiled immersion/clamshell furnace with Eurotherm SCR PID ($\pm 0.5\text{ °C}$) |
| **HP Air Supply** | $0.1\text{--}2.0\text{ g/s}$ oil-free air at $4\text{--}25\text{ MPa}$ | **30 MPa Grade-D breathing air cylinder bank** + **Tescom 26-1000** dome regulator + **Bronkhorst CORI-FLOW** mass flow controller |
| **Test Nozzle Cartridges** | Quick-swap single-nozzle & 3-/5-nozzle linear bar test holders (Designs A, B, C) | DMLS + micro-EDM + AFM cartridges (Inconel 625, Ti-Gr5, Ti-Gr7, Hastelloy C-276, Super Duplex/Sapphire) |
| **Dilution Wind Tunnel** | Controlled drying & dilution ($100:1\text{--}5{,}000:1$ HEPA-filtered air, $40\text{--}70\%$ RH, $5\text{--}12\text{ m/s}$ crossflow) | $0.4\text{ m} \times 0.4\text{ m} \times 4.0\text{ m}$ stainless wind tunnel with isokinetic sampling rakes & gravimetric catch sump |

---

## 6. Failure Modes, Chemistry Limits & Mitigation Matrix (FMEA)

| Failure Mode | Affected Designs | Physical / Chemical Mechanism & Threshold | Engineering Design Mitigation | Operational Control & CIP Schedule |
| :--- | :---: | :--- | :--- | :--- |
| **1. $\text{CaSO}_4$ Anhydrite Scaling** | A1, A2, B *(Hot-RO)* | Retrograde solubility of calcium sulfate above $\sim 110\text{ °C}$ in raw seawater; 1-stage NF scales above $150\text{--}180\text{ °C}$; blocks heaters & throats. | **2-stage SR90 NF** removes $>99.5\%\ \text{SO}_4^{2-}$ and $\sim 85\%\ \text{Ca}^{2+}/\text{Mg}^{2+}$, shifting safe ceiling to $\sim 286\text{ °C}$. Design C stays at $98.8\text{ °C}$ ($<105\text{ °C}$ threshold). | Continuous ICP/conductivity check on NF permeate ($\text{SO}_4^{2-} < 15\text{ mg/L}$); bi-weekly **3–5% $\text{Na}_4\text{EDTA}$ chelant CIP** ($50\text{ °C}$, pH 10.5, 30 min). |
| **2. $\text{CaCO}_3$ / $\text{Mg(OH)}_2$ Alkaline Scaling** | A1, A2, B, C | Thermal decomposition of bicarbonate ($\text{HCO}_3^-$) above $68\text{--}95\text{ °C}$ precipitates aragonite/calcite & brucite in plate preheaters. | Upstream **HCl acid dosing to pH 4.5–5.0** converts $\text{HCO}_3^- \to \text{CO}_2$, followed by **vacuum membrane contactor** stripping $>98\%\ \text{CO}_2$. | Inline pH & alkalinity sensors; weekly **1–2% citric acid or 0.5% HCl CIP flush** (20 min) if HX $\Delta T$ or nozzle $\Delta P$ rises $>10\%$. |
| **3. Upstream Vapor-Lock / Premature Flashing** | A1, A2, B | Local static pressure drops below $P_{\text{sat}}(T_{\text{in}})$ in feed lines or sharp inlet corners, choking mass flow & triggering unstable slugging. | Enforce **$P_{\text{in}} \ge 1.15\,P_{\text{sat}}$** and **$\Delta T_{\text{sub}} \ge 8\text{ K}$**; rounded nozzle entry ($R/D_t \ge 1.5$); insulated short header to cassette bars. | Hardware PLC interlock: automatic heater ramp-down & bypass if $P_{\text{in}}/P_{\text{sat}} < 1.12$ or $\Delta T_{\text{sub}} < 6.5\text{ K}$. |
| **4. Chloride SCC & Pitting Corrosion** | A1, A2, B, C | Hot chloride brine causes rapid SCC in austenitic SS ($>60\text{ °C}$); dissolved $O_2$ accelerates crevice attack in Ti-Gr5 & Ni alloys at $>200\text{ °C}$. | **Deoxygenate to $<20\text{ ppb}\ O_2$** (vacuum degasser) for Design A (**Inconel 625 / Ti-Gr5**); mandate **Ti-Gr7 or Hastelloy C-276** for oxygenated Design B; **Super Duplex 2507 / Ti-6Al-4V** for $98.8\text{ °C}$ Design C. | Continuous optical dissolved-$O_2$ alarm ($>50\text{ ppb}$ trips Design A heater); scheduled 500-hr coupon borescope & dye-penetrant inspection. |
| **5. Biofouling & Particulate Throat Clogging** | A1, A2, B, C | Marine picoplankton, EPS biofilms, or pipe-scale flakes bridging $150\text{--}220\text{ µm}$ throats/orifices. | Upstream **$0.02\text{ µm}$ UF** + dedicated **$50\text{ µm}$ (Flash) / $35\text{ µm}$ (Effervescent) sintered guard filter** on every 48-nozzle cassette bar. | Automated UF backwash every 45 min; swappable cassette bar changeout if bar flow drops $>8\%$ at fixed $\Delta P$; mandatory freshwater flush on every shutdown. |
| **6. Two-Phase Sonic Erosion / Cavitation Wear** | A1, A2, B, C | High-velocity flashing droplets ($250\text{--}356\text{ m/s}$) and collapsing vapor pockets erode throat edges, drifting $D_t$ and enlarging $d_{\text{wet}}$. | Smooth $R_a \le 0.8\text{ µm}$ AFM finish, rounded entry, high-hardness **Ti-6Al-4V / Inconel 625** (Designs A/B) and **sapphire / WC-Ni inserts** (Design C). | Track flow coefficient $C_d$ weekly; replace cassette bar / orifice insert if effective hydraulic diameter grows $>5\%$ ($\sim 10\text{ µm}$). |
| **7. Hot Brine Backflow into Air Rail** | B, C | Compressor trip or pressure dip drives corrosive brine backward into air sparger & compressor stages. | Spring-loaded **$\Delta P = 0.25\text{ MPa}$ check valve** per cassette + fast-acting pneumatic air-purge solenoid on shutdown. | PLC sequence: always establish air flow before liquid pump start, and maintain air purge 60 s after liquid shutoff. |

---

## 7. Step-by-Step Single-Nozzle Physical Bench-Test Validation Protocol

### 7.1 Mapping Directly to the 5 Critic-Identified Empirical Unknowns

Our 5-iteration Critic audit established that simulation optimization has reached mathematical convergence (`VERDICT: SIMULATION_OPTIMUM_REACHED`), and that further progress requires resolving **five specific empirical physics and materials unknowns** on a scaled single-nozzle (and 3-to-5-nozzle array) bench rig:

1. **Unknown 1 — 3D Flashing Nucleation Delay & True Bimodal Coarse-Tail Mass Fraction:** Measure exact wet/dry size distribution and $>1\text{ µm}$ dry ($>4\text{ µm}$ wet) coarse-tail volume fraction of a $220\text{ µm}$ Flash de Laval bell ($AR = 14.9$, $\theta = 6^\circ$) at $282\text{--}287\text{ °C}$ ($8.1\text{--}10.3\text{ MPa}$), plus heterogeneous nucleation benefit of Air-Seeded Flash ($240\text{ °C}$, $3.9\text{ MPa}$, GLR $0.19$, $472\text{ µm}$ throat).
2. **Unknown 2 — 100–500 hr 2-Stage SR90 NF + HCl/Degas Scaling Endurance at $270\text{--}290\text{ °C}$:** Verify real-seawater 2-stage NF $\text{SO}_4^{2-}$ / $\text{Ca}^{2+}$ rejection stability and zero runaway $\text{CaSO}_4$ deposition inside the heater coil and $220\text{ µm}$ throat across extended continuous operation.
3. **Unknown 3 — Hot Chloride-Brine Corrosion & SCC Metallurgy Validation:** Quantify mass-loss corrosion rate, pitting depth, and U-bend stress-corrosion cracking resistance of **Inconel 625, Ti-6Al-4V Gr5, Ti-Gr7, and Hastelloy C-276** under both deoxygenated ($<20\text{ ppb}\ O_2$, $287\text{ °C}$) and air-seeded oxygenated ($3.9\text{ MPa}$ air, $240\text{ °C}$) hot NF brine.
4. **Unknown 4 — Warm ($99\text{--}150\text{ °C}$), High-Pressure ($15\text{--}22\text{ MPa}$) Effervescent Breakup Extending Harrison et al. (2025):** Directly measure the surface-tension reduction gain ($72.8 \to 59.1\text{ mN/m}$) and confirm stable annular-mist breakup without slugging collapse at $22\text{ MPa}$, GLR $0.60\text{--}0.85$, $D_o = 150\text{ µm}$, $L/D = 1.50$.
5. **Unknown 5 — Multi-Jet Near-Field Coagulation & Direct CCN Activation ($S = 0.15\text{--}0.40\%$):** Measure particle survival from 1-nozzle vs. 3-/5-nozzle spaced cassettes ($30\text{--}60\text{ mm}$ pitch) and verify actual cloud-droplet activation fraction across realistic marine stratocumulus supersaturations.

### 7.2 Required Instrumentation & Metrology Suite

| Measurement Target | Instrument / Method | Operating Range & Role |
| :--- | :--- | :--- |
| **Fine/Accumulation Dry Size Spectrum** | **TSI 3938 SMPS** (Nano/Long DMA + CPC) downstream of diffusion dryer ($\text{RH} < 15\%$) | $10\text{--}500\text{ nm}$ dry mobility diameter ($d_{\text{dry}}$ CMD, GSD, usable $30\text{--}1{,}000\text{ nm}$ count rate) |
| **Super-Micron / Coarse-Tail Aerosol** | **TSI 3330 OPS** + **TSI 3321 APS** | $0.3\text{--}10\text{ µm}$ optical/aerodynamic diameter (quantifies giant drizzle nuclei $>1\text{ µm}$ dry) |
| **Near-Field Spray & Coarse Mass Closure** | **Dantec/TSI Phase-Doppler Anemometry (PDA)** + **Malvern Spraytec** laser diffraction | $0.5\text{--}200\text{ µm}$ wet droplets + exit velocity ($v_{\text{exit}}$); closes coarse-tail volume ratio |
| **Direct CCN Activation Spectrum** | **Droplet Measurement Technologies (DMT) CCN-100** | Scans supersaturation $S = 0.15\%, 0.20\%, 0.26\%, 0.30\%, 0.40\%$ to measure true $\text{CCN}/\text{CN}$ ratio |
| **Liquid Fallout & Mass Balance Closure** | **Gravimetric Drain Catch Sump** + calibrated scale beneath wind tunnel | Captures non-aerosolized coarse wall/floor fallout; requires $\pm 10\%$ total salt/water mass closure |
| **Breakup & Shock/Plume Visualization** | **High-Speed Shadowgraphy** ($\ge 50\text{ kfps}$, $1\text{--}5\text{ µs}$ LED/laser backlight) | Visualizes flashing expansion cone, Mach shock diamonds, effervescent mist stability, and jet-merging zone |
| **Thermohydraulics & Chemistry** | **Kistler/Rosemount P-taps**, **Class-A Pt100 RTDs**, **Hamilton VisiFerm ppb DO sensor**, **ICP-OES** | Verifies $P_{\text{in}}/P_{\text{sat}}$, $\Delta T_{\text{sub}}$, $C_d$ drift, $<20\text{ ppb}\ O_2$, and $\text{Ca}^{2+}/\text{Mg}^{2+}/\text{SO}_4^{2-}$ NF rejection |

### 7.3 Phased Bench-Test Execution Matrix

| Phase | Duration | Hardware Tested | Operating Matrix | Primary Deliverables |
| :--- | :---: | :--- | :--- | :--- |
| **Phase 1: Cold/Warm Hydraulic Baseline & Closure** | Weeks 1–2 | Single-nozzle Cartridges A ($220\text{ µm}$), B ($472\text{ µm}$), C ($150\text{ µm}$) | Cold water ($20\text{ °C}$, $1\text{--}22\text{ MPa}$); Harrison 2025 anchor point ($15\text{ MPa}$, $20\text{ °C}$, GLR $1.0$, $200\text{ µm}$) | Discharge coefficient $C_d$, wind-tunnel dilution calibration, $\pm 10\%$ salt mass-balance closure, exact Harrison 2025 reproducibility check |
| **Phase 2: Single-Nozzle Flash & Air-Seeded Flash** | Weeks 3–5 | Design A (Inconel 625 / Ti-Gr5) & Design B (Ti-Gr7 / C-276) | Design A: $240\text{--}290\text{ °C}$, $P_{\text{in}}/P_{\text{sat}} = 1.15\text{--}1.55$; Design B: $220\text{--}245\text{ °C}$, $3.9\text{ MPa}$, GLR $0.05\text{--}0.25$ | Resolves **Unknown 1** (true $d_{\text{wet}}$, GSD, coarse-tail volume ratio, nucleation delay, exit velocity) and checks Design B promotion from `[MARG]` |
| **Phase 3: Warm 15–22 MPa Effervescent Sweep** | Weeks 6–7 | Design C (Super Duplex + WC/Sapphire $150\text{ µm}$, $L/D = 1.50$) | $T = 20, 60, 99, 125, 150\text{ °C}$; $P_{\text{air}} = 15, 18, 22\text{ MPa}$; GLR $= 0.50, 0.70, 0.85, 1.00$ | Resolves **Unknown 4** (confirms $98.8\text{ °C} / 22\text{ MPa}$ $1.57\times$ power gain over Harrison 2025 & zero slugging collapse) |
| **Phase 4: 200-Hr Endurance, Multi-Jet & Metallurgy** | Weeks 8–12 | 3- and 5-nozzle cassettes (pitch $30, 45, 60\text{ mm}$) + U-bend corrosion coupons | Continuous 200-hr run of Design A ($286\text{ °C}$, $8.1\text{ MPa}$, 2-stage SR90 NF + HCl/degas) + 100-hr autoclave/loop for Design B coupons; CCN-100 sweep ($S=0.15\text{--}0.40\%$) | Resolves **Unknowns 2, 3, and 5** (scaling/CIP interval, SEM/EDS metallography & SCC pass/fail, near-field coagulation survival & CCN activation) |

### 7.4 Quantitative Go / No-Go Acceptance Criteria (Tied to 10k-Sample GPU Monte Carlo Envelope)

A design advances from bench prototype to sea-trial skid fabrication (**GO**) if its measured physical metrics remain within the simulation's Monte Carlo P50–P90 feasibility envelope; any metric crossing the **NO-GO** trigger requires redesign or fallback to the secondary architecture before marine construction.

| Validation Metric | Design A: 2-Stage NF Flash (`flash_delaval`, 4-stk / 2-stk) | Design B: Air-Seeded Flash (`hybrid_flash_eff`, 2-stk R&D) | Design C: Lorenz-HP Warm Effervescent (`warm_effervescent`, Elec.) | Go / No-Go Decision Rule |
| :--- | :---: | :---: | :---: | :--- |
| **Dry Count-Median Diameter ($d_{\text{dry}}$)** | Target: $73.5\text{ nm}$ (Go: $58\text{--}92\text{ nm}$) | Target: $86.2\text{ nm}$ (Go: $65\text{--}105\text{ nm}$, $\sigma \le \pm 15\%$) | Target: $42.0\text{ nm}$ (Go: $38\text{--}60\text{ nm}$) | **NO-GO** if $d_{\text{dry}} < 35\text{ nm}$ (poor activation) or $>115\text{ nm}$ (excess water/power) |
| **Geometric Standard Deviation ($\text{GSD}$)** | Target: $1.90$ (Go: $\le 2.02$) | Target: $1.83$ (Go: $\le 1.98$) | Target: $1.98$ (Go: $\le 2.08$) | **NO-GO** if $\text{GSD} > 2.15$ |
| **Coarse-Tail Volume Ratio (to Usable Mode)** | Target: $\le 4.3$ (Go: $\le 5.8$) | Target: $\le 3.8$ (Go: $\le 5.0$) | Target: $\le 9.8$ (Go: $\le 12.0$) | **NO-GO** if $>2\times$ target (signals incomplete flashing or bubbly collapse) |
| **Measured CCN Activation at $S = 0.26\%$** | Target: $68\%$ (Go: $\ge 55\%$) | Target: $77\%$ (Go: $\ge 62\%$) | Target: $48\%$ (Go: $\ge 40\%$) | **NO-GO** if $<35\%$ activated of usable $30\text{--}1{,}000\text{ nm}$ flux |
| **Multi-Jet Coagulation Survival (3–5 Nozzles)** | Target: $91\text{--}93\%$ (Go: $\ge 82\%$) | Target: $98\%$ (Go: $\ge 88\%$) | Target: $88\%$ (Go: $\ge 78\%$) | Increase cassette pitch ($45 \to 65\text{ mm}$) if survival $<80\%$ |
| **200-Hr Scaling & Hydraulic Drift ($\Delta C_d$)** | Go: $\Delta C_d \le 5\%$ over 200 hr (recoverable $>98\%$ via EDTA CIP) | Go: $\Delta C_d \le 5\%$ over 200 hr | Go: $\Delta C_d \le 3\%$ over 200 hr (acid/citric CIP) | **NO-GO** if unrecoverable throat blockage $>10\%$ in $<100\text{ hr}$ |
| **Corrosion / SCC Metallurgy (SEM/U-Bend)** | **Zero SCC cracks**; general rate $<0.025\text{ mm/yr}$ (Inconel 625 / Ti-Gr5 at $<20\text{ ppb}\ O_2$) | **Zero SCC cracks**; pit depth $<10\text{ µm}$ (Ti-Gr7 / Hastelloy C-276) | **Zero SCC cracks**; orifice wear $<5\text{ µm}$ / 200 hr (Super Duplex / WC-Sapphire) | **HARD NO-GO** on any visible intergranular SCC or crevice perforation |
| **Implied Specific Cooling Power vs. MC Envelope** | **4-stk:** Go $\le 24.4\text{ kW/GW}$ (MC P90; P50 $13.7$) / **2-stk:** Go $\le 71.5\text{ kW/GW}$ (MC P90; P50 $39.2$) | Go $\le 39.0\text{ kW/GW}$ (must beat Design A2 P50 to justify `ROBUST` upgrade) | Go $\le 115.0\text{ kW/GW}$ (must beat Harrison 2025 baseline; P50 $80.0$, P90 $150.9$) | **NO-GO** if implied performance exceeds MC P90 ceiling or fails to beat incumbent baseline |
