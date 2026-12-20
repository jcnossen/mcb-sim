"""Command-line interface for mcb-sim."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .physics import PRESETS, evaluate_design
from .qlearning import MCBTradeSpaceEnv, run_qlearning_optimization
from .tradespace import compute_pareto_frontier, export_results_csv, sweep_5d, write_pareto_svg


def _cmd_benchmarks(waste_heat: bool) -> None:
    mode = "FREE ship waste heat" if waste_heat else "Full thermal cost"
    print(f"\nMCB 5-Factor Canonical Benchmarks (1e15 usable CCN/s | {mode})")
    print("-" * 102)
    print(
        f"{'Preset':22s} {'Power':>9s} {'Dry CMD':>9s} {'GSD':>6s} {'Seawater':>10s} "
        f"{'Orifice':>9s} {'Clog':>6s} {'Comp':>6s} {'Area':>7s}  Regime"
    )
    print("-" * 102)
    for name, params in PRESETS.items():
        r = evaluate_design(params, free_waste_heat=waste_heat)
        print(
            f"{name:22s} {r.p_total_kw:7.1f} kW {r.d_dry_cmd_nm:6.1f} nm {r.gsd:6.2f} "
            f"{r.q_water_l_min:7.1f} L/m {r.min_orifice_um:6.1f} um {r.clog_risk:6.1f} "
            f"{r.complexity:6.1f} {r.footprint_m2:5.0f} m²  {r.dominant_regime}"
        )


def _cmd_sweep(waste_heat: bool, out_dir: str, x_axis: str) -> None:
    out = Path(out_dir)
    results = sweep_5d(free_waste_heat=waste_heat)
    frontier = compute_pareto_frontier(results, x_attr=x_axis, y_attr="p_total_kw")
    csv_path = export_results_csv(results, out / "tradespace_5d.csv")
    svg_path = write_pareto_svg(results, out / f"pareto_{x_axis}.svg", x_attr=x_axis, free_waste_heat=waste_heat)
    print(f"Evaluated {len(results)} viable 5D operating points -> {len(frontier)} Pareto-optimal points.")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved SVG: {svg_path}")
    print("\nTop Pareto frontier points (lowest power vs. " + x_axis + "):")
    for r in frontier[:8]:
        print(
            f"  {r.dominant_regime:32s} | P={r.p_total_kw:6.1f} kW | {x_axis}={getattr(r, x_axis):5.2f} | "
            f"dry={r.d_dry_cmd_nm:5.1f} nm | air={r.params.air_pressure_mpa:.2f} MPa, "
            f"liq={r.params.liquid_pressure_mpa:.1f} MPa, T={r.params.temperature_c:.0f} C, "
            f"V={r.params.voltage_kv:.1f} kV, v={r.params.air_speed_ms:.0f} m/s"
        )


def _cmd_optimize(
    waste_heat: bool,
    max_clog: float,
    max_comp: float,
    max_footprint: float,
    episodes: int,
    seed: int,
) -> None:
    env = MCBTradeSpaceEnv(
        free_waste_heat=waste_heat,
        max_clog_risk=max_clog,
        max_complexity=max_comp,
        max_footprint_m2=max_footprint,
    )
    start = PRESETS["effervescent_15mpa"]
    summary = run_qlearning_optimization(env, start_params=start, episodes=episodes, seed=seed)
    best = summary.best_result
    print(f"\nQ-Learning Optimization ({episodes} episodes | waste_heat={waste_heat})")
    print(f"Constraints: clog <= {max_clog}, complexity <= {max_comp}, footprint <= {max_footprint} m²")
    print(f"Best regime : {best.dominant_regime}")
    print(f"Net power   : {best.p_total_kw:.1f} kW / 1e15 CCN/s (vs. 514.1 kW 15 MPa effervescent baseline)")
    print(
        f"5 Levers    : air={best.params.air_pressure_mpa:.2f} MPa, liq={best.params.liquid_pressure_mpa:.1f} MPa, "
        f"T={best.params.temperature_c:.0f} °C, V={best.params.voltage_kv:.1f} kV, v={best.params.air_speed_ms:.0f} m/s"
    )
    print(
        f"Performance : dry CMD={best.d_dry_cmd_nm:.1f} nm (GSD {best.gsd:.2f}), "
        f"Q={best.q_water_l_min:.1f} L/min, orifice={best.min_orifice_um:.1f} µm, "
        f"clog={best.clog_risk:.1f}/10, complexity={best.complexity:.1f}/10, area={best.footprint_m2:.0f} m²"
    )
    print(f"\nGreedy rollout from 15 MPa Effervescent ({len(summary.trajectory)} steps):")
    for idx, step_res in enumerate(summary.trajectory):
        print(
            f"  Step {idx:2d}: P={step_res.p_total_kw:6.1f} kW | clog={step_res.clog_risk:.1f} | "
            f"comp={step_res.complexity:.1f} | {step_res.dominant_regime}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mcb-sim",
        description="5-factor Marine Cloud Brightening atomization trade-space & Q-learning optimizer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmarks", help="Compare canonical MCB nozzle regimes")
    p_bench.add_argument("--waste-heat", action="store_true", help="Treat ship engine waste heat as 95%% free")

    p_sweep = sub.add_parser("sweep", help="Sweep 5D trade-space and export Pareto CSV + SVG")
    p_sweep.add_argument("--waste-heat", action="store_true", help="Treat ship engine waste heat as 95%% free")
    p_sweep.add_argument("--out", default="outputs", help="Output directory for CSV and SVG")
    p_sweep.add_argument(
        "--x-axis",
        default="clog_risk",
        choices=("clog_risk", "complexity", "footprint_m2", "gsd"),
        help="Engineering cost axis for the Pareto chart",
    )

    p_opt = sub.add_parser("optimize", help="Run Q-learning to find constrained 5-lever optimum")
    p_opt.add_argument("--waste-heat", action="store_true", help="Treat ship engine waste heat as 95%% free")
    p_opt.add_argument("--max-clog", type=float, default=5.0, help="Max clogging risk (0-10)")
    p_opt.add_argument("--max-complexity", type=float, default=6.0, help="Max hardware complexity (0-10)")
    p_opt.add_argument("--max-footprint", type=float, default=120.0, help="Max deck footprint (m^2)")
    p_opt.add_argument("--episodes", type=int, default=2000, help="Q-learning training episodes")
    p_opt.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args(argv)
    if args.command == "benchmarks":
        _cmd_benchmarks(args.waste_heat)
    elif args.command == "sweep":
        _cmd_sweep(args.waste_heat, args.out, args.x_axis)
    elif args.command == "optimize":
        _cmd_optimize(
            args.waste_heat,
            args.max_clog,
            args.max_complexity,
            args.max_footprint,
            args.episodes,
            args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
