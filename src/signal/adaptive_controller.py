"""Fixed-Time baseline vs. Random Forest Adaptive Traffic Signal Controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.config import (
    FIXED_GREEN_DURATION,
    MAX_GREEN_TIME,
    MIN_GREEN_TIME,
    PHASE_EW_GREEN,
    PHASE_EW_YELLOW,
    PHASE_NS_GREEN,
    PHASE_NS_YELLOW,
    YELLOW_DURATION,
)
from src.data.collector import TrafficDataCollector
from src.ml.predictor import TrafficMLPredictor, TrafficPrediction
from src.simulation.base import BaseTrafficSimulator, SimulationSnapshot


@dataclass
class SignalDecision:
    next_phase: int
    reason: str
    prediction: Optional[TrafficPrediction] = None


class FixedSignalController:
    """Traditional fixed-cycle traffic signal controller (30s N-S / 30s E-W)."""

    mode_name = "Fixed-Time"

    def __init__(self, green_duration: int = FIXED_GREEN_DURATION) -> None:
        self.green_duration = green_duration

    def decide(
        self,
        snapshot: SimulationSnapshot,
        collector: TrafficDataCollector,
    ) -> SignalDecision:
        phase = snapshot.phase
        elapsed = snapshot.phase_elapsed

        if phase == PHASE_NS_GREEN and elapsed >= self.green_duration:
            return SignalDecision(PHASE_NS_YELLOW, f"Fixed {self.green_duration}s N-S cycle complete")
        if phase == PHASE_NS_YELLOW and elapsed >= YELLOW_DURATION:
            return SignalDecision(PHASE_EW_GREEN, "Yellow clearance complete -> E-W Green")
        if phase == PHASE_EW_GREEN and elapsed >= self.green_duration:
            return SignalDecision(PHASE_EW_YELLOW, f"Fixed {self.green_duration}s E-W cycle complete")
        if phase == PHASE_EW_YELLOW and elapsed >= YELLOW_DURATION:
            return SignalDecision(PHASE_NS_GREEN, "Yellow clearance complete -> N-S Green")

        return SignalDecision(phase, f"Hold fixed phase ({elapsed}s / {self.green_duration}s)")


class AdaptiveAISignalController:
    """Smart Signal AI controller driven by Random Forest green-time & congestion predictions."""

    mode_name = "Smart Signal AI (Random Forest)"

    def __init__(self, predictor: TrafficMLPredictor | None = None) -> None:
        self.predictor = predictor or TrafficMLPredictor(auto_train=True)
        self._last_prediction: Optional[TrafficPrediction] = None

    def decide(
        self,
        snapshot: SimulationSnapshot,
        collector: TrafficDataCollector,
    ) -> SignalDecision:
        phase = snapshot.phase
        elapsed = snapshot.phase_elapsed

        # Handle mandatory yellow clearance transitions
        if phase == PHASE_NS_YELLOW:
            if elapsed >= YELLOW_DURATION:
                return SignalDecision(PHASE_EW_GREEN, "Yellow clearance -> E-W Green", self._last_prediction)
            return SignalDecision(phase, "Yellow clearance active", self._last_prediction)

        if phase == PHASE_EW_YELLOW:
            if elapsed >= YELLOW_DURATION:
                return SignalDecision(PHASE_NS_GREEN, "Yellow clearance -> N-S Green", self._last_prediction)
            return SignalDecision(phase, "Yellow clearance active", self._last_prediction)

        features_df = collector.latest_features_df()
        pred = self.predictor.predict(features_df)
        self._last_prediction = pred

        app = snapshot.approach_stats
        ns_queue = app["N"].queue + app["S"].queue
        ew_queue = app["E"].queue + app["W"].queue
        ns_vehs = app["N"].vehicles + app["S"].vehicles
        ew_vehs = app["E"].vehicles + app["W"].vehicles

        if phase == PHASE_NS_GREEN:
            active_q, active_v = ns_queue, ns_vehs
            opp_q, opp_v = ew_queue, ew_vehs
            yellow_phase = PHASE_NS_YELLOW
            axis_label = "N-S"
        else:
            active_q, active_v = ew_queue, ew_vehs
            opp_q, opp_v = ns_queue, ns_vehs
            yellow_phase = PHASE_EW_YELLOW
            axis_label = "E-W"

        # Safety minimum green
        if elapsed < MIN_GREEN_TIME:
            return SignalDecision(
                phase,
                f"Min-green guard ({elapsed}s/{MIN_GREEN_TIME}s) | Target={pred.optimal_green_sec:.0f}s",
                pred,
            )

        # Hard starvation cap
        if elapsed >= MAX_GREEN_TIME and opp_v > 0:
            return SignalDecision(
                yellow_phase,
                f"Max-green cap ({MAX_GREEN_TIME}s) reached; serving waiting opposing axis",
                pred,
            )

        # Early gap-out when active axis is clear and opposing queue is waiting
        if active_q <= 1 and active_v <= 1 and opp_q >= 2:
            return SignalDecision(
                yellow_phase,
                f"Early gap-out on {axis_label} (clear lane, opposing queue={opp_q})",
                pred,
            )

        # Adaptive switch at Random Forest predicted green duration when opposing demand exists
        if elapsed >= pred.optimal_green_sec and (opp_q >= 1 or opp_v >= 2):
            return SignalDecision(
                yellow_phase,
                f"AI target reached ({elapsed}s >= {pred.optimal_green_sec:.0f}s) | {pred.congestion_level}",
                pred,
            )

        return SignalDecision(
            phase,
            f"Extend {axis_label} Green ({elapsed}s / AI target {pred.optimal_green_sec:.0f}s)",
            pred,
        )


def step_controlled_simulation(
    sim: BaseTrafficSimulator,
    collector: TrafficDataCollector,
    controller: FixedSignalController | AdaptiveAISignalController,
) -> tuple[SimulationSnapshot, SignalDecision]:
    """Execute one simulation tick, record telemetry, and apply signal control."""
    snapshot = sim.step()

    # Record initial state to build features, then run decision
    temp_row = collector.record(snapshot)
    decision = controller.decide(snapshot, collector)

    # Update latest record with AI prediction metadata if available
    if decision.prediction is not None:
        temp_row["predicted_green_sec"] = decision.prediction.optimal_green_sec
        temp_row["predicted_congestion"] = decision.prediction.congestion_level
    else:
        temp_row["predicted_green_sec"] = FIXED_GREEN_DURATION
        temp_row["predicted_congestion"] = "Baseline"

    if decision.next_phase != snapshot.phase:
        sim.set_phase(decision.next_phase)

    return snapshot, decision
