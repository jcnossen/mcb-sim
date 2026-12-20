"""5-dimensional trade-space sweep, Pareto frontier extraction, CSV export, and SVG plotting."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from .physics import (
    PRESETS,
    THERMODYNAMIC_FLOOR_KW,
    AtomizerParams,
    AtomizerResult,
    evaluate_design,
)


DEFAULT_AIR_GRID = (0.0, 0.12, 1.0, 4.0, 8.0, 15.0)
DEFAULT_LIQ_GRID = (0.2, 2.0, 6.0, 15.0, 24.0, 40.0)
DEFAULT_TEMP_GRID = (20.0, 140.0, 200.0, 250.0, 320.0, 374.0)
DEFAULT_VOLT_GRID = (0.0, 3.0, 6.0, 10.0)
DEFAULT_WIND_GRID = (10.0, 12.0, 180.0, 340.0)


def sweep_5d(
    free_waste_heat: bool = False,
    air_grid: Sequence[float] = DEFAULT_AIR_GRID,
    liq_grid: Sequence[float] = DEFAULT_LIQ_GRID,
    temp_grid: Sequence[float] = DEFAULT_TEMP_GRID,
    volt_grid: Sequence[float] = DEFAULT_VOLT_GRID,
    wind_grid: Sequence[float] = DEFAULT_WIND_GRID,
    max_dry_cmd_nm: float = 220.0,
) -> List[AtomizerResult]:
    """Sweep the 5 physical energy axes and return all viable CCN-producing points."""
    results: List[AtomizerResult] = []
    for air_p in air_grid:
        for liq_p in liq_grid:
            for temp_c in temp_grid:
                for volt_kv in volt_grid:
                    for wind_v in wind_grid:
                        res = evaluate_design(
                            AtomizerParams(air_p, liq_p, temp_c, volt_kv, wind_v),
                            free_waste_heat=free_waste_heat,
                        )
                        if 20.0 <= res.d_dry_cmd_nm <= max_dry_cmd_nm:
                            results.append(res)
    return results


def compute_pareto_frontier(
    results: Iterable[AtomizerResult],
    x_attr: str = "clog_risk",
    y_attr: str = "p_total_kw",
) -> List[AtomizerResult]:
    """Return non-dominated points minimizing both x_attr and y_attr, sorted by x_attr."""
    ordered = sorted(results, key=lambda r: (getattr(r, x_attr), getattr(r, y_attr)))
    frontier: List[AtomizerResult] = []
    best_y = float("inf")
    for r in ordered:
        y = getattr(r, y_attr)
        if y < best_y - 1e-9:
            frontier.append(r)
            best_y = y
    return frontier


def export_results_csv(results: Sequence[AtomizerResult], path: str | Path) -> Path:
    """Export evaluated 5D trade-space points to CSV."""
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
    """Render a zero-dependency vector SVG of the 5D trade-off space & Pareto frontier."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = 860, 480
    pad_l, pad_r, pad_t, pad_b = 76, 36, 44, 58
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    x_labels = {
        "clog_risk": "Clogging & Fouling Risk (0 = rugged, 10 = clogs fast)",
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
    y_min_log, y_max_log = -0.3, 3.7  # 0.5 kW .. 5000 kW

    def map_x(val: float) -> float:
        clamped = max(x_min, min(x_max, val))
        return pad_l + ((clamped - x_min) / (x_max - x_min)) * pw

    def map_y(kw: float) -> float:
        lk = max(y_min_log, min(y_max_log, math.log10(max(0.4, kw))))
        return pad_t + ph - ((lk - y_min_log) / (y_max_log - y_min_log)) * ph

    frontier = compute_pareto_frontier(results, x_attr=x_attr, y_attr="p_total_kw")
    presets_eval = [(k, evaluate_design(v, free_waste_heat=free_waste_heat)) for k, v in PRESETS.items()]

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        f'<text x="{pad_l}" y="26" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="15" font-weight="700">'
        f'MCB 5-Factor Atomization Trade-Off Space ({"Waste Heat Free" if free_waste_heat else "Full Thermal Cost"})</text>',
    ]

    # Grid lines (Y)
    for kw in (1, 10, 100, 1000, 5000):
        y = map_y(kw)
        label = f"{kw // 1000} MW" if kw >= 1000 else f"{kw} kW"
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="#334155" stroke-width="1"/>')
        lines.append(
            f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="12">{label}</text>'
        )

    # Thermodynamic floor
    y_floor = map_y(THERMODYNAMIC_FLOOR_KW)
    lines.append(
        f'<line x1="{pad_l}" y1="{y_floor:.1f}" x2="{pad_l + pw}" y2="{y_floor:.1f}" stroke="#22c55e" stroke-dasharray="5,4" stroke-width="1.5"/>'
    )
    lines.append(
        f'<text x="{pad_l + pw - 6}" y="{y_floor - 5:.1f}" text-anchor="end" fill="#22c55e" font-family="monospace" font-size="11">Thermodynamic floor (~0.73 kW)</text>'
    )

    # Sampled cloud of 5D points
    for r in results:
        cx = map_x(getattr(r, x_attr))
        cy = map_y(r.p_total_kw)
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.2" fill="#60a5fa" fill-opacity="0.28"/>')

    # Pareto polyline
    if len(frontier) >= 2:
        pts = " ".join(f"{map_x(getattr(r, x_attr)):.1f},{map_y(r.p_total_kw):.1f}" for r in frontier)
        lines.append(f'<polyline points="{pts}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-dasharray="6,4"/>')

    # Canonical presets
    palette = ["#f97316", "#a855f7", "#eab308", "#ef4444", "#ec4899", "#06b6d4", "#22c55e", "#f59e0b"]
    for idx, (name, res) in enumerate(presets_eval):
        cx = map_x(getattr(res, x_attr))
        cy = map_y(res.p_total_kw)
        col = palette[idx % len(palette)]
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}" stroke="#f8fafc" stroke-width="1.5"/>')
        anchor = "end" if cx > pad_l + pw * 0.72 else "start"
        dx = -9 if anchor == "end" else 9
        lines.append(
            f'<text x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" fill="#f1f5f9" font-family="system-ui, sans-serif" font-size="11">{name}</text>'
        )

    # Axis titles
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" font-size="12">{x_labels.get(x_attr, x_attr)}</text>'
    )
    lines.append(
        f'<text x="20" y="{pad_t + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-family="system-ui, sans-serif" font-size="12" transform="rotate(-90 20 {pad_t + ph / 2:.1f})">Net Power (kW per 10¹⁵ CCN/s)</text>'
    )
    lines.append("</svg>")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
