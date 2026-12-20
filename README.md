# mcb-sim

First-principles **5-factor atomization trade-space**, droplet microphysics, and **Q-learning / Pareto optimization** for **Marine Cloud Brightening (MCB)** seawater sprayers.

## Why Map the 5 Energy Levers First?

Every MCB seawater atomizer—regardless of specific nozzle CAD—has to overcome seawater's surface tension ($\sigma \approx 72.8\text{ mN/m}$ at $20\ ^\circ\text{C}$) to produce **$10^{15}\text{–}10^{17}$ usable CCN/s** in the **30–200 nm dry sea-salt** sweet spot ($\sim 120\text{–}800\text{ nm}$ wet droplets) while surviving biofouling, salt scaling, and shipboard power limits.

Instead of committing to one nozzle geometry up front, `mcb-sim` maps the **five independent physical energy levers**:

| # | Physical Lever | Canonical Regime | Core Scaling | Hard Physical Wall |
|---|---|---|---|---|
| 1 | **Air Compression** ($P_{\text{air}}$) | Effervescent (15 MPa) | $W \propto \dot{m}_{\text{air}} RT \ln(P/P_0)$ | Broad size spread ($\text{GSD} \approx 2.0$) wastes ~93% water in coarse tail; >95% power in compressor |
| 2 | **Seawater Pressure** ($P_{\text{liq}}$) | Rayleigh Micro-Jet | $P = \Delta P \cdot Q$, $d_{\text{jet}} \propto 4\sigma/\Delta P$ | Sub-micron orifices (~0.5–1 µm) clog rapidly in seawater |
| 3 | **Thermal Heating** ($T$) | Flash-Boiling / Supercritical | $\sigma(T)\to 0$ as $T\to 374\ ^\circ\text{C}$ | High enthalpy cost **unless using free ship engine waste heat**; hot-brine scaling |
| 4 | **High Voltage** ($V$) | Electrospray (Taylor Cone) | $\frac{1}{2}\varepsilon_0 E^2 \ge 2\sigma/r$ | $\sim 10^6$ tips for $10^{15}\text{ s}^{-1}$, charge neutralization, arcing in sea mist |
| 5 | **Air / Wind Speed** ($v_{\text{air}}$) | Rotating Arm / Bubble-Burst + Wind | $d_{\min} \propto 12\sigma/(\rho v^2)$, $P_{\text{drag}} \propto v^3$ | Direct air shear needs Mach 5 at 1 atm; **low-P bubble bursting + natural wind** trades power for deck area |

## Quickstart (Zero External Dependencies)

Requires only Python 3.10+.

```bash
# Run from repo root
PYTHONPATH=src python3 -m mcb_sim benchmarks
PYTHONPATH=src python3 -m mcb_sim benchmarks --waste-heat

# Sweep the 5D trade-space and export CSV + vector SVG Pareto plot
PYTHONPATH=src python3 -m mcb_sim sweep --waste-heat --x-axis clog_risk --out outputs

# Run constrained Q-learning optimization starting from the 15 MPa effervescent baseline
PYTHONPATH=src python3 -m mcb_sim optimize --waste-heat --max-clog 5.0 --max-complexity 6.0 --max-footprint 40
PYTHONPATH=src python3 -m mcb_sim optimize --max-clog 3.0 --max-complexity 4.0 --max-footprint 150

# Run tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## 5-Factor Pareto Map (Free Ship Waste Heat)

![MCB 5-Factor Pareto Map](docs/pareto_waste_heat.svg)

## Full-Page Interactive Simulator (`docs/index.html`)

* Open [`docs/index.html`](docs/index.html) directly in any browser (zero build step, zero external CDNs), or enable **GitHub Pages** (`Settings -> Pages -> Branch: main, /docs` once the repository is public or on a plan supporting private Pages).
* Features a sticky 5-lever control rail with live per-slider power readouts (`kW`), marine diesel waste-heat temperature guidance, rotating-system Euler + drag + tip-pressure telemetry, an animated ocean-to-stratocumulus plume cross-section, Köhler activation curve, 5D Pareto map, live in-browser Q-learning optimizer, and IMO 2020 fleet scaling.

## Repository Layout

```text
mcb-sim/
├── src/mcb_sim/
│   ├── physics.py      # 5-factor atomization model & canonical presets
│   ├── cloud.py        # MBL plume buoyancy, Köhler activation, Twomey albedo & fleet scaling
│   ├── tradespace.py   # 5D sweep, Pareto frontier extraction, CSV & SVG export
│   ├── qlearning.py    # Constrained 5-lever MDP + tabular Q-learning optimizer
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
* **Wood (2021)** — *Assessing the potential efficacy of marine cloud brightening for cooling Earth using a simple heuristic model*, *Atmos. Chem. Phys.* 21, 14507–14533.
* **Connolly et al. (2014)** — *Factors determining the most efficient spray distribution for marine cloud brightening*, *Phil. Trans. R. Soc. A* 372, 20140056.
