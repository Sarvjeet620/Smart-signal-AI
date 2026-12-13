"""Base interface and state schema for traffic intersection simulators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ApproachStats:
    vehicles: int
    queue: int
    wait_sec: float
    mean_speed: float


@dataclass
class SimulationSnapshot:
    step: int
    backend: str
    scenario: str
    phase: int
    phase_elapsed: int
    approach_stats: Dict[str, ApproachStats]
    lane_stats: Dict[str, ApproachStats]
    step_throughput: int
    total_throughput: int
    vehicle_positions: List[Dict[str, float | str | bool]] = field(default_factory=list)


class BaseTrafficSimulator(ABC):
    """Common interface implemented by SUMO TraCI and the built-in micro-simulator."""

    backend_name: str = "base"

    @abstractmethod
    def start(self) -> None:
        """Initialize and start the simulation session."""

    @abstractmethod
    def step(self) -> SimulationSnapshot:
        """Advance the simulation by 1 second and return live telemetry."""

    @abstractmethod
    def set_phase(self, phase: int) -> None:
        """Set the intersection traffic light phase index (0..3)."""

    @abstractmethod
    def get_phase(self) -> int:
        """Return current traffic light phase index."""

    @abstractmethod
    def close(self) -> None:
        """Cleanly shut down the simulation session."""