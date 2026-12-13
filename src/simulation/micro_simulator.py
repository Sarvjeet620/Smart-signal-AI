"""Built-in microscopic 4-way intersection simulator (fallback when SUMO is absent)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.config import (
    ALL_LANES,
    APPROACHES,
    INCOMING_LANES,
    PHASE_EW_GREEN,
    PHASE_NS_GREEN,
    SCENARIO_PROFILES,
)
from src.simulation.base import ApproachStats, BaseTrafficSimulator, SimulationSnapshot

ROAD_LENGTH_M = 150.0
FREE_SPEED_MPS = 13.89
VEHICLE_GAP_M = 7.2


@dataclass
class _SimVehicle:
    vid: str
    approach: str
    lane: str
    pos_m: float  # 0 (entry) -> ROAD_LENGTH_M (stop line)
    speed: float
    wait_sec: float = 0.0


class BuiltinMicroSimulator(BaseTrafficSimulator):
    """Physics-consistent 4-way 2-lane intersection simulator matching SUMO topology."""

    backend_name = "micro_sim"

    def __init__(self, scenario: str = "balanced", seed: int = 42) -> None:
        self.scenario = scenario
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._current_phase = PHASE_NS_GREEN
        self._phase_elapsed = 0
        self._total_throughput = 0
        self._veh_counter = 0
        self._vehicles: Dict[str, List[_SimVehicle]] = {lane: [] for lane in ALL_LANES}

    def start(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._step_count = 0
        self._current_phase = PHASE_NS_GREEN
        self._phase_elapsed = 0
        self._total_throughput = 0
        self._veh_counter = 0
        self._vehicles = {lane: [] for lane in ALL_LANES}

        # Seed initial vehicles so simulation starts with realistic traffic on roads
        for _ in range(12):
            self._spawn_vehicles(initial_warmup=True)

    def set_phase(self, phase: int) -> None:
        if phase != self._current_phase:
            self._current_phase = phase
            self._phase_elapsed = 0

    def get_phase(self) -> int:
        return self._current_phase

    def _is_approach_green(self, approach: str) -> bool:
        if self._current_phase == PHASE_NS_GREEN and approach in ("N", "S"):
            return True
        if self._current_phase == PHASE_EW_GREEN and approach in ("E", "W"):
            return True
        return False

    def _spawn_vehicles(self, initial_warmup: bool = False) -> None:
        profile = SCENARIO_PROFILES.get(self.scenario, SCENARIO_PROFILES["balanced"])
        rates = profile["arrival_rates_vph"]

        # Add gentle sinusoidal demand wave over time for realism
        wave = 1.0 + 0.18 * np.sin(self._step_count / 90.0)

        for app in APPROACHES:
            lam_per_sec = (rates[app] / 3600.0) * wave
            if initial_warmup:
                lam_per_sec *= 1.5
            arrivals = int(self._rng.poisson(lam_per_sec))
            for _ in range(arrivals):
                lanes = INCOMING_LANES[app]
                # Choose shorter lane (mimics SUMO departLane="best")
                lane = min(lanes, key=lambda l: len(self._vehicles[l]))
                existing = self._vehicles[lane]
                # Check space near entry (pos_m = 0)
                if existing and min(v.pos_m for v in existing) < VEHICLE_GAP_M:
                    continue
                if len(existing) >= 18:
                    continue
                self._veh_counter += 1
                start_pos = float(self._rng.uniform(0.0, 25.0)) if initial_warmup else 0.0
                self._vehicles[lane].append(
                    _SimVehicle(
                        vid=f"v_{self._veh_counter}",
                        approach=app,
                        lane=lane,
                        pos_m=start_pos,
                        speed=FREE_SPEED_MPS * 0.8,
                    )
                )

    def step(self) -> SimulationSnapshot:
        self._step_count += 1
        self._phase_elapsed += 1
        self._spawn_vehicles()

        step_departed = 0
        lane_stats: Dict[str, ApproachStats] = {}
        vehicle_positions: List[Dict[str, float | str | bool]] = []

        for app in APPROACHES:
            green = self._is_approach_green(app)
            for lane in INCOMING_LANES[app]:
                vehs = sorted(self._vehicles[lane], key=lambda v: v.pos_m, reverse=True)
                remaining: List[_SimVehicle] = []
                lead_pos = ROAD_LENGTH_M + 50.0  # virtual clear road ahead

                for idx, v in enumerate(vehs):
                    # First vehicle stops at stop-line if not green
                    stop_cap = ROAD_LENGTH_M - 2.0 if not green else ROAD_LENGTH_M + 20.0
                    max_allowed_pos = min(stop_cap, lead_pos - VEHICLE_GAP_M)

                    desired_step = FREE_SPEED_MPS
                    new_pos = min(v.pos_m + desired_step, max_allowed_pos)
                    actual_speed = max(0.0, new_pos - v.pos_m)

                    v.pos_m = new_pos
                    v.speed = actual_speed
                    if actual_speed < 0.8:
                        v.wait_sec += 1.0

                    if green and v.pos_m >= ROAD_LENGTH_M:
                        step_departed += 1
                        continue

                    remaining.append(v)
                    lead_pos = v.pos_m

                    vehicle_positions.append(
                        {
                            "id": v.vid,
                            "approach": app,
                            "lane": lane,
                            "pos_ratio": min(1.0, max(0.0, v.pos_m / ROAD_LENGTH_M)),
                            "speed": round(v.speed, 2),
                            "stopped": v.speed < 0.8,
                        }
                    )

                self._vehicles[lane] = remaining
                n_veh = len(remaining)
                n_queue = sum(1 for v in remaining if v.speed < 0.8)
                total_wait = sum(v.wait_sec for v in remaining)
                mean_spd = (
                    sum(v.speed for v in remaining) / n_veh if n_veh > 0 else FREE_SPEED_MPS
                )
                lane_stats[lane] = ApproachStats(
                    vehicles=n_veh,
                    queue=n_queue,
                    wait_sec=float(total_wait),
                    mean_speed=float(mean_spd),
                )

        self._total_throughput += step_departed

        approach_stats: Dict[str, ApproachStats] = {}
        for app in APPROACHES:
            lanes = INCOMING_LANES[app]
            vehs = sum(lane_stats[l].vehicles for l in lanes)
            queue = sum(lane_stats[l].queue for l in lanes)
            wait = sum(lane_stats[l].wait_sec for l in lanes)
            speeds = [lane_stats[l].mean_speed for l in lanes if lane_stats[l].vehicles > 0]
            mean_spd = sum(speeds) / len(speeds) if speeds else FREE_SPEED_MPS
            approach_stats[app] = ApproachStats(
                vehicles=vehs,
                queue=queue,
                wait_sec=float(wait),
                mean_speed=float(mean_spd),
            )

        return SimulationSnapshot(
            step=self._step_count,
            backend=self.backend_name,
            scenario=self.scenario,
            phase=self._current_phase,
            phase_elapsed=self._phase_elapsed,
            approach_stats=approach_stats,
            lane_stats=lane_stats,
            step_throughput=step_departed,
            total_throughput=self._total_throughput,
            vehicle_positions=vehicle_positions,
        )

    def close(self) -> None:
        self._vehicles = {lane: [] for lane in ALL_LANES}
