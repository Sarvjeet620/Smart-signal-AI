"""Side-by-side Fixed-Time vs. Smart Signal AI benchmark runner."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.data.collector import TrafficDataCollector
from src.ml.predictor import TrafficMLPredictor
from src.signal.adaptive_controller import (
    AdaptiveAISignalController,
    FixedSignalController,
    step_controlled_simulation,
)
from src.simulation.factory import create_simulator


def _run_episode(
    mode: str,
    scenario: str,
    steps: int,
    seed: int,
    backend: str,
    predictor: TrafficMLPredictor | None = None,
) -> tuple[pd.DataFrame, Dict[str, float]]:
    sim = create_simulator(backend=backend, scenario=scenario, seed=seed)
    collector = TrafficDataCollector(max_rows=steps + 10)
    controller = (
        AdaptiveAISignalController(predictor=predictor)
        if mode == "ai"
        else FixedSignalController()
    )

    sim.start()
    try:
        for _ in range(steps):
            step_controlled_simulation(sim, collector, controller)
    finally:
        sim.close()

    return collector.to_dataframe(), collector.summary_kpis()


def run_ab_benchmark(
    scenario: str = "morning_rush",
    steps: int = 300,
    seed: int = 77,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Run Fixed-Time and Smart AI on identical traffic seeds and compare KPIs."""
    predictor = TrafficMLPredictor(auto_train=True)
    fixed_df, fixed_kpis = _run_episode("fixed", scenario, steps, seed, backend)
    ai_df, ai_kpis = _run_episode("ai", scenario, steps, seed, backend, predictor=predictor)

    def _pct_improvement(baseline: float, adaptive: float, lower_is_better: bool = True) -> float:
        if baseline <= 0:
            return 0.0
        delta = (baseline - adaptive) if lower_is_better else (adaptive - baseline)
        return round((delta / baseline) * 100.0, 2)

    comparison = {
        "wait_reduction_pct": _pct_improvement(
            fixed_kpis["avg_wait_per_veh"], ai_kpis["avg_wait_per_veh"], lower_is_better=True
        ),
        "queue_reduction_pct": _pct_improvement(
            fixed_kpis["avg_queue"], ai_kpis["avg_queue"], lower_is_better=True
        ),
        "speed_gain_pct": _pct_improvement(
            fixed_kpis["avg_speed_mps"], ai_kpis["avg_speed_mps"], lower_is_better=False
        ),
        "throughput_gain_pct": _pct_improvement(
            float(fixed_kpis["total_throughput"]),
            float(ai_kpis["total_throughput"]),
            lower_is_better=False,
        ),
    }

    return {
        "scenario": scenario,
        "steps": steps,
        "fixed_df": fixed_df,
        "ai_df": ai_df,
        "fixed_kpis": fixed_kpis,
        "ai_kpis": ai_kpis,
        "comparison": comparison,
    }
