"""Factory for selecting SUMO TraCI or the built-in micro-simulator."""

from __future__ import annotations

import importlib.util

from src.simulation.base import BaseTrafficSimulator
from src.simulation.micro_simulator import BuiltinMicroSimulator
from src.simulation.traci_simulator import SumoTraCISimulator
from sumo_config.sumo_builder import find_sumo_binary


def is_sumo_available() -> bool:
    """Return True if both traci Python module and sumo binary are available."""
    has_traci = importlib.util.find_spec("traci") is not None
    has_sumo = find_sumo_binary("sumo") is not None
    return has_traci and has_sumo


def create_simulator(
    backend: str = "auto",
    scenario: str = "balanced",
    seed: int = 42,
    use_gui: bool = False,
) -> BaseTrafficSimulator:
    """Instantiate either SumoTraCISimulator or BuiltinMicroSimulator."""
    if backend == "sumo_traci":
        if not is_sumo_available():
            raise RuntimeError(
                "SUMO TraCI backend requested, but 'sumo' binary or 'traci' package is not installed."
            )
        return SumoTraCISimulator(scenario=scenario, seed=seed, use_gui=use_gui)

    if backend == "auto" and is_sumo_available():
        return SumoTraCISimulator(scenario=scenario, seed=seed, use_gui=use_gui)

    return BuiltinMicroSimulator(scenario=scenario, seed=seed)
