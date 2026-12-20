"""Multi-dimensional MCB trade-space sweep, Pareto frontier extraction, CSV export, and SVG plotting."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from .cloud import MarineEnvironment, simulate_plume_and_cloud
from .physics import (
    PRESETS,
    REF_20LPM_SURFACE_KW,
    AtomizerParams,
    AtomizerResult,
    evaluate_design,
)


DEFAULT_AIR_GRID = (0.0, 1.0, 4.0, 8.0, 15.0)
DEFAULT_LIQ_GRID = (0.4, 4.0, 15.0, 24.0)
DEFAULT_TEMP_GRID = (20.0, 140.0, 210.0, 250.0, 320.0)
DEFAULT_VOLT_GRID = (0.0, 6.0)
DEFAULT_WIND_GRID = (12.0, 180.0, 340.0)
DEFAULT_GLR_GRID = (0.0, 0.40, 0.85)


def sweep_tradespace(
    free_waste_heat: bool = False,
    engine_type: str = "2stroke",
    engine_power_mw: float = 15.0,
    softened_seawater: bool = True,
    shrouded_rotor: bool = False,
    steam_assisted: bool = False,
    air_grid: Sequence[float] = DEFAULT_AIR_GRID,
    liq_grid: Sequence[float] = DEFAULT_LIQ_GRID,
    temp_grid: Sequence[float] = DEFAULT_TEMP_GRID,
    volt_grid: Sequence[float] = DEFAULT_VOLT_GRID,
    wind_grid: Sequence[float] = DEFAULT_WIND_GRID,
    glr_grid: Sequence[float] = DEFAULT_GLR_GRID,
    max_dry_cmd_nm: float = 220.0,
) -> List[AtomizerResult]:
    """Sweep the 6 primary continuous energy levers (plus canonical presets) and return viable CCN points."""
    results: List[AtomizerResult] = []
    for air_p in air_grid:
        for liq_p in liq_grid:
            for temp_c in temp_grid:
                for volt_kv in volt_grid:
                    for wind_v in wind_grid:
                        glrs = (0.0,) if (air_p <= 0.35 and wind_v <= 60.0) else glr_grid
                        for glr in glrs:
                            res = evaluate_design(
                                AtomizerParams(air_p, liq_p, temp_c, volt_kv, wind_v, glr=glr),
                                free_waste_heat=free_waste_heat,
                                engine_type=engine_type,
                                engine_power_mw=engine_power_mw,
                                softened_seawater=softened_seawater,
                                shrouded_rotor=shrouded_rotor,
                                steam_assisted=steam_assisted,
                            )
                            if 20.0 <= res.d_dry_cmd_nm <= max_dry_cmd_nm:
                                results.append(res)
    return results


# Backwards-compatible alias
sweep_5d = sweep_tradespace


def compute_pareto_frontier(
    results: Iterable[AtomizerResult],
    x_attr: str = "clog_risk",
    y_attr: str = "p_total_kw",
    env: MarineEnvironment | None = None,
) -> List[AtomizerResult]:
    """Return non-dominated points minimizing both x_attr and y_attr (or maximizing climate_leverage_ratio)."""
    use_cloud = x_attr in ("climate_leverage_ratio", "fleet_power_mw") or y_attr in (
        "climate_leverage_ratio",
        "fleet_power_mw",
    )
    e = env or MarineEnvironment()

    def get_metric(r: AtomizerResult, attr: str) -> float:
        if hasattr(r, attr):
            return float(getattr(r, attr))
        c = simulate_plume_and_cloud(r, e)
        val = float(getattr(c, attr))
        return -val if attr == "climate_leverage_ratio" else val

    if not use_cloud:
        ordered = sorted(results, key=lambda r: (getattr(r, x_attr), getattr(r, y_attr)))
        frontier: List[AtomizerResult] = []
        best_y = float("inf")
        for r in ordered:
            y = getattr(r, y_attr)
            if y < best_y - 1e-9:
                frontier.append(r)
                best_y = y
        return frontier

    scored = [(get_metric(r, x_attr), get_metric(r, y_attr), r) for r in results]
    scored.sort(key=lambda t: (t[0], t[1]))
    frontier = []
    best_y = float("inf")
    for _, y, r in scored:
        if y < best_y - 1e-9:
            frontier.append(r)
            best_y = y
    return frontier


def export_results_csv(results: Sequence[AtomizerResult], path: str | Path) -> Path:
    """Export evaluated trade-space points to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        out.write_text("", encoding="utf-8")
        return out
    rows = [r.to_flat_dict() for r in results]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out


def write_pareto_svg(
    results: Sequence[AtomizerResult],
    path: str | Path,
    x_attr: str = "clog_risk",
    free_waste_heat: bool = False,
) -> Path:
    """Render a zero-dependency vector SVG of the trade-off space & Pareto frontier."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = 860, 480
    pad_l, pad_r, pad_t, pad_b = 76, 36, 44, 58
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    x_labels = {
        "clog_risk": "Clogging & Scaling Risk (0 = rugged, 10 = clogs fast)",
        "complexity": "Hardware & Marine Scaling Complexity (0–10)",
        "footprint_m2": "Deck Footprint (m² per 10¹⁵ CCN/s)",
        "gsd": "Droplet Size Spread (GSD)",
    }
    x_bounds: dict[str, Tuple[float, float]] = {
        "clog_risk": (0.5, 10.0),
        "complexity": (0.5, 10.0),
        "footprint_m2": (0.0, 120.0),
        "gsd": (1.05, 2.35),
    }
    x_min, x_max = x_bounds.get(x_attr, (0.0, 10.0))
    y_min_log, y_max_log = -0.3, 3.7

    def map_x(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return pad_l + ((clamped - x_min) / (x_max - x_min)) * pw

    def map_y(kw: float) -> float:
        lk = max(y_min_log, min(y_max_log, math.log10(max(0.4, kw))))
        return pad_t + ph - ((lk - y_min_log) / (y_max_log - y_min_log)) * ph

    frontier = compute_pareto_frontier(results, x_attr=x_attr, y_attr="p_total_kw")
    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<style>text{font-family:system-ui,-apple-system,sans-serif;fill:#e2e8f0;} .mut{fill:#94a3b8;font-size:11px;font-family:ui-monospace,monospace;} .lbl{font-size:11px;font-weight:600;}</style>',
    ]
    mode = "Ship Waste Heat Cascade" if free_waste_heat else "Full Thermal Cost"
    lines.append(
        f'<text x="{pad_l}" y="24" font-size="15" font-weight="700">MCB Multi-Factor Pareto Map ({mode})</text>'
    )

    for kw in (1, 10, 100, 1000, 5000):
        y = map_y(kw)
        lbl = f"{kw // 1000} MW" if kw >= 1000 else f"{kw} kW"
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="#1e293b"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="mut">{lbl}</text>')

    for i in range(6):
        xv = x_min + (x_max - x_min) * (i / 5.0)
        x = map_x(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="#1e293b"/>')
        lines.append(f'<text x="{x:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" class="mut">{xv:.1f}</text>')

    y_ref = map_y(REF_20LPM_SURFACE_KW)
    lines.append(
        f'<line x1="{pad_l}" y1="{y_ref:.1f}" x2="{pad_l + pw}" y2="{y_ref:.1f}" stroke="#22c55e" stroke-dasharray="5,4"/>'
    )
    lines.append(
        f'<text x="{pad_l + pw - 4}" y="{y_ref - 5:.1f}" text-anchor="end" font-size="11" fill="#22c55e">20 L/min surface-energy ref (0.73 kW; 1e15 monodisperse floor = 9.2 W)</text>'
    )

    for r in results:
        if r.p_total_kw > 5000.0:
            continue
        x = map_x(getattr(r, x_attr))
        y = map_y(r.p_total_kw)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="#38bdf8" opacity="0.20"/>')

    if len(frontier) >= 2:
        pts_str = " ".join(
            f"{map_x(getattr(r, x_attr)):.1f},{map_y(r.p_total_kw):.1f}"
            for r in frontier
            if r.p_total_kw <= 5000.0
        )
        if pts_str:
            lines.append(
                f'<polyline points="{pts_str}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="6,4"/>'
            )

    palette = {
        "effervescent_15mpa": ("Effervescent 15 MPa", "#f97316"),
        "hybrid_warm_5mpa": ("Warm + 5 MPa Hybrid", "#2dd4bf"),
        "flash_boiling_250c": ("Flash-Boil 250 C", "#f59e0b"),
        "steam_twin_fluid": ("Waste-Heat Steam", "#a78bfa"),
        "rayleigh_mems": ("Rayleigh MEMS", "#38bdf8"),
        "electrospray_6kv": ("Electrospray 6 kV", "#0ea5e9"),
        "supercritical_374c": ("Supercritical 374 C", "#ef4444"),
    }
    for key, (label, color) in palette.items():
        if key not in PRESETS:
            continue
        r = evaluate_design(
            PRESETS[key],
            free_waste_heat=free_waste_heat,
            steam_assisted=(key == "steam_twin_fluid"),
        )
        if r.p_total_kw > 5000.0:
            continue
        x = map_x(getattr(r, x_attr))
        y = map_y(r.p_total_kw)
        lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="#f8fafc" stroke-width="1.5"/>')
        anchor = "end" if x > pad_l + pw * 0.72 else "start"
        dx = -9 if anchor == "end" else 9
        lines.append(
            f'<text x="{x + dx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" class="lbl">{label} ({r.p_total_kw:.0f} kW)</text>'
        )

    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="12" fill="#94a3b8">{x_labels.get(x_attr, x_attr)}</text>'
    )
    lines.append(
        f'<text transform="translate(20,{pad_t + ph / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="12" fill="#94a3b8">Net Power (kW / 10¹⁵ CCN/s)</text>'
    )
    lines.append("</svg>")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
