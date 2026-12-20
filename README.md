# mcb-sim

First-principles **7-lever non-CAD atomization trade-space**, droplet microphysics, marine diesel waste-heat cascade, and **6D Projected Gradient Descent / Q-learning optimization** for **Marine Cloud Brightening (MCB)** seawater sprayers.

## Why Map the Complete Non-CAD Physical Space First?

Every MCB seawater atomizer—regardless of internal nozzle CAD—has to overcome seawater's surface tension ($\sigma \approx 72.8\text{ mN/m}$ at $20\ ^\circ\text{C}$) to produce **$10^{15}\text{–}10^{17}$ usable CCN/s** in the **30–200 nm dry sea-salt** sweet spot ($\sim 120\text{–}800\text{ nm}$ wet droplets) while surviving biofouling, $\text{CaSO}_4$ / $\text{Mg(OH)}_2$ scaling, and shipboard power limits.

Instead of committing to one nozzle geometry up front, `mcb-sim` maps **all seven continuous non-CAD physical levers** plus **four marine system flags** (nanofiltration softening, shrouded rotating nozzles, waste-heat steam twin-fluid, and exhaust-stack thermal lofting):

| # | Physical Lever | Canonical Regime | Core Scaling | Hard Physical Wall |
|---|---|---|---|---|
| 1 | **Gas / Air Pressure** ($P_{\text{air}}$) | Effervescent / Twin-Fluid | Multi-stage intercooled compression; $\text{We}$ shear | Broad size spread ($\text{GSD} \approx 2.0$) wastes >90% water in coarse tail; compressor dominates power |
| 2 | **Gas-to-Liquid Ratio** ($\text{GLR}$) | Effervescent / Waste-Heat Steam | Sovani saturating breakup vs. linear gas mass flow | Below $\sim 0.3$ breakup degrades; above $\sim 1.0$ extra gas wastes compressor power |
| 3 | **Seawater Pressure** ($P_{\text{liq}}$) | Rayleigh Micro-Jet | $P = \Delta P \cdot Q$, $d_{\text{jet}} \propto 4\sigma/\Delta P$ | Sub-micron orifices (~0.5–1 µm) clog rapidly without heavy ultrafiltration |
| 4 | **Seawater Heating** ($T$) | Warm Hybrid / Flash-Boiling / Supercritical | $\sigma(T)\to 0$ as $T\to 374\ ^\circ\text{C}$; 2nd-law engine exhaust cascade | Raw seawater scales ($\text{CaSO}_4$) above ~110 °C unless NF-softened; supercritical NaCl precipitation >374 °C |
| 5 | **High Voltage** ($V$) | Electrospray (Taylor Cone) | $\frac{1}{2}\varepsilon_0 E^2 \ge 2\sigma/r$ | $\sim 10^6$ tips for $10^{15}\text{ s}^{-1}$, charge neutralization, arcing in sea mist |
| 6 | **Air / Rotor Speed** ($v_{\text{air}}$) | Open / Shrouded Rotating Nozzle, Bubble-Burst | Rothalpy $W_{\text{exit}} < U$, $P_{\text{drag}} \propto U^3$; Lhuissier-Villermaux bubble volume | Direct air shear needs Mach 5; shrouded rotor obeys rothalpy ($P_{0,\text{rel}} \le 2.72\text{ bar}$ at 500 m/s); free-surface bubble bursting needs $\sim 7\times 10^4\text{ m}^3/\text{s}$ air & km² area |
| 7 | **Ultrasonic Frequency** ($f_{\text{US}}$) | MHz Capillary-Wave Atomization | Lang equation $d \propto (\sigma / \rho f^2)^{1/3}$ | Sub-micron drops require ~90 MHz, hitting MW-scale viscous bulk heating |

## Quickstart (Zero External Dependencies)

Requires only Python 3.10+.

```bash
# Run from repo root
PYTHONPATH=src python3 -m mcb_sim benchmarks
PYTHONPATH=src python3 -m mcb_sim benchmarks --waste-heat

# Sweep the 6D trade-space and export CSV + vector SVG Pareto plot
PYTHONPATH=src python3 -m mcb_sim sweep --waste-heat --x-axis clog_risk --out outputs

# Run constrained 6D Q-learning optimization starting from the 15 MPa effervescent baseline
PYTHONPATH=src python3 -m mcb_sim optimize --waste-heat --max-clog 5.0 --max-complexity 6.0 --max-footprint 40
PYTHONPATH=src python3 -m mcb_sim optimize --max-clog 3.0 --max-complexity 4.0 --max-footprint 150

# Run tests (17 conservation, thermodynamics, scaling & optimizer tests)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Critic-Verified Pareto Map (Free Ship Waste Heat)

![MCB Pareto Map](docs/pareto_waste_heat.svg)

## Full-Page Interactive Simulator (GitHub Pages)

* **Live Workbench:** https://jcnossen.github.io/mcb-sim/ (`docs/index.html`)
* Features a sticky 7-lever control rail with live per-slider power readouts (`kW`), marine system toggles (NF softening, shrouded rotor, waste-heat steam, exhaust lofting), a 2nd-law marine diesel waste-heat cascade chart, rothalpy rotating-nozzle telemetry, an animated ocean-to-stratocumulus plume cross-section, Köhler activation curve, 6D Pareto map, live in-browser **6D Projected Gradient Descent** & **6D Q-learning** optimizers (power or climate-leverage COP objective), and IMO 2020 fleet scaling.

## Repository Layout

```text
mcb-sim/
├── src/mcb_sim/
│   ├── physics.py      # 7-lever non-CAD atomization model, rothalpy rotors, scaling & presets
│   ├── cloud.py        # 1st-law exhaust lofting, Köhler activation, Twomey albedo & fleet scaling
│   ├── tradespace.py   # 6D sweep, Pareto frontier extraction, CSV & SVG export
│   ├── qlearning.py    # Constrained 6D MDP, tabular Q-learning & multi-start Projected Gradient Descent
│   └── cli.py          # CLI commands (benchmarks, sweep, optimize)
├── docs/
│   ├── index.html      # Full-page interactive MCB-Sim Workbench (GitHub Pages)
│   └── mcb_tradeoff_explorer.html
└── tests/
    └── test_physics_and_rl.py
```

## Literature Calibration Anchors

* **Harrison et al. (2025)** — *Effervescent nozzle design to enable outdoor marine cloud brightening experimentation*, *Environ. Sci.: Atmos.* 5, 1071.
* **Medcraft et al. (2025)** — *Flash atomisation of saltwater through convergent-divergent nozzles: implications for marine cloud brightening*, *J. Aerosol Sci.* 191, 106677.
* **Lhuissier & Villermaux (2012)** — *Bursting bubble aerosols*, *J. Fluid Mech.* 696, 5–44.
* **Wood (2021)** — *Assessing the potential efficacy of marine cloud brightening for cooling Earth using a simple heuristic model*, *Atmos. Chem. Phys.* 21, 14507–14533.
* **Connolly et al. (2014)** — *Factors determining the most efficient spray distribution for marine cloud brightening*, *Phil. Trans. R. Soc. A* 372, 20140056.
