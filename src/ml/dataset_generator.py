"""Generate labeled traffic datasets across scenarios for Random Forest training."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.config import (
    CONGESTION_LABELS,
    DATA_DIR,
    MAX_GREEN_TIME,
    MIN_GREEN_TIME,
    PHASE_EW_GREEN,
    PHASE_EW_YELLOW,
    PHASE_NS_GREEN,
    PHASE_NS_YELLOW,
    SCENARIO_PROFILES,
    TRAINING_DATA_PATH,
    YELLOW_DURATION,
)
from src.data.collector import TrafficDataCollector
from src.simulation.factory import create_simulator


def _compute_optimal_green_target(row: dict) -> float:
    """Derive target optimal green duration (seconds) from traffic state."""
    active_axis = row["active_axis"]
    if active_axis == 0:
        active_q = row["ns_queue"]
        active_veh = row["ns_vehicles"]
        active_delta = row["ns_queue_delta_3s"]
        opp_q = row["ew_queue"]
        opp_wait = row["ew_wait_sec"]
    else:
        active_q = row["ew_queue"]
        active_veh = row["ew_vehicles"]
        active_delta = row["ew_queue_delta_3s"]
        opp_q = row["ns_queue"]
        opp_wait = row["ns_wait_sec"]

    # Base clearance time (~1.7s per queued vehicle + moving platoon momentum)
    clearance_need = 10.0 + 1.85 * active_q + 0.65 * max(0, active_veh - active_q)
    arrival_momentum = 1.15 * max(-2.0, active_delta)
    opposing_pressure = 0.75 * opp_q + 0.045 * min(opp_wait, 250.0)

    target = clearance_need + arrival_momentum - 0.55 * opposing_pressure
    return float(np.clip(target, MIN_GREEN_TIME, MAX_GREEN_TIME))


def _compute_congestion_label(row: dict) -> str:
    """Assign congestion severity class from queue, wait, and speed."""
    total_q = row["total_queue"]
    avg_wait = row["avg_wait_per_veh"]
    avg_speed = row["avg_speed_mps"]

    pressure = total_q * 1.4 + avg_wait * 0.45 + max(0.0, 12.0 - avg_speed) * 0.9
    if pressure < 11.0:
        return CONGESTION_LABELS[0]  # Low
    if pressure < 24.0:
        return CONGESTION_LABELS[1]  # Moderate
    if pressure < 40.0:
        return CONGESTION_LABELS[2]  # High
    return CONGESTION_LABELS[3]      # Critical


def generate_training_dataset(
    steps_per_episode: int = 360,
    backend: str = "auto",
    output_path: Path | None = None,
    seed_offset: int = 100,
) -> pd.DataFrame:
    """Run multi-scenario episodes and return a labeled Pandas DataFrame."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames: List[pd.DataFrame] = []
    cycle_schedules = [(20, 20), (35, 20), (20, 35), (40, 25)]

    ep_idx = 0
    for scenario_key in SCENARIO_PROFILES:
        for ns_dur, ew_dur in cycle_schedules:
            ep_idx += 1
            sim = create_simulator(
                backend=backend,
                scenario=scenario_key,
                seed=seed_offset + ep_idx,
            )
            collector = TrafficDataCollector(max_rows=steps_per_episode + 10)
            sim.start()
            try:
                phase = PHASE_NS_GREEN
                phase_timer = 0
                sim.set_phase(phase)

                for _ in range(steps_per_episode):
                    snap = sim.step()
                    row = collector.record(snap)
                    phase_timer += 1

                    # Only supervise during green phases (decision windows)
                    if phase in (PHASE_NS_GREEN, PHASE_EW_GREEN):
                        row["optimal_green_sec"] = round(_compute_optimal_green_target(row), 2)
                        row["congestion_level"] = _compute_congestion_label(row)

                    # Rotate signal according to schedule
                    if phase == PHASE_NS_GREEN and phase_timer >= ns_dur:
                        phase = PHASE_NS_YELLOW
                        phase_timer = 0
                        sim.set_phase(phase)
                    elif phase == PHASE_NS_YELLOW and phase_timer >= YELLOW_DURATION:
                        phase = PHASE_EW_GREEN
                        phase_timer = 0
                        sim.set_phase(phase)
                    elif phase == PHASE_EW_GREEN and phase_timer >= ew_dur:
                        phase = PHASE_EW_YELLOW
                        phase_timer = 0
                        sim.set_phase(phase)
                    elif phase == PHASE_EW_YELLOW and phase_timer >= YELLOW_DURATION:
                        phase = PHASE_NS_GREEN
                        phase_timer = 0
                        sim.set_phase(phase)
            finally:
                sim.close()

            ep_df = collector.to_dataframe()
            ep_df = ep_df[ep_df["phase"].isin([PHASE_NS_GREEN, PHASE_EW_GREEN])].copy()
            ep_df["episode_id"] = ep_idx
            frames.append(ep_df)

    dataset = pd.concat(frames, ignore_index=True)
    target_path = output_path or TRAINING_DATA_PATH
    dataset.to_csv(target_path, index=False)
    return dataset
