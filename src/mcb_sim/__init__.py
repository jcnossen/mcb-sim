"""First-principles 5-factor atomization trade-space and Q-learning optimization for Marine Cloud Brightening (MCB)."""

from .physics import (
    AtomizerParams,
    AtomizerResult,
    ENGINE_PROFILES,
    PRESETS,
    TARGET_CCN_PER_SEC,
    compute_waste_heat_coverage,
    engine_cascaded_capacity_frac,
    engine_heat_availability,
    evaluate_design,
    lognormal_cdf,
    saturation_pressure_mpa,
    surface_tension,
)
from .tradespace import (
    compute_pareto_frontier,
    export_results_csv,
    sweep_5d,
    write_pareto_svg,
)
from .qlearning import (
    MCBTradeSpaceEnv,
    QLearningAgent,
    OptimizationSummary,
    run_qlearning_optimization,
)
from .cloud import (
    CloudPlumeResult,
    IMO2020_FORCING_W_M2,
    MarineEnvironment,
    kohler_critical_dry_nm,
    simulate_plume_and_cloud,
)

__all__ = [
    "AtomizerParams",
    "AtomizerResult",
    "ENGINE_PROFILES",
    "PRESETS",
    "TARGET_CCN_PER_SEC",
    "compute_waste_heat_coverage",
    "engine_cascaded_capacity_frac",
    "engine_heat_availability",
    "evaluate_design",
    "lognormal_cdf",
    "saturation_pressure_mpa",
    "surface_tension",
    "compute_pareto_frontier",
    "export_results_csv",
    "sweep_5d",
    "write_pareto_svg",
    "MCBTradeSpaceEnv",
    "QLearningAgent",
    "OptimizationSummary",
    "run_qlearning_optimization",
    "MarineEnvironment",
    "CloudPlumeResult",
    "IMO2020_FORCING_W_M2",
    "kohler_critical_dry_nm",
    "simulate_plume_and_cloud",
]
