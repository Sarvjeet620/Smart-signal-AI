"""Pandas/NumPy real-time traffic data collector and feature extractor."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, PHASE_EW_GREEN, PHASE_EW_YELLOW, PHASE_LABELS
from src.simulation.base import SimulationSnapshot


class TrafficDataCollector:
    """Buffers real-time simulation snapshots and computes ML/dashboard features."""

    def __init__(self, max_rows: int = 3600) -> None:
        self.max_rows = max_rows
        self._records: List[Dict[str, Any]] = []

    def reset(self) -> None:
        """Clear collected history."""
        self._records.clear()

    def record(
        self,
        snapshot: SimulationSnapshot,
        predicted_green_sec: float | None = None,
        predicted_congestion: str | None = None,
    ) -> Dict[str, Any]:
        """Extract engineered features from a SimulationSnapshot and append to history."""
        app = snapshot.approach_stats
        n, s, e, w = app["N"], app["S"], app["E"], app["W"]

        ns_vehicles = n.vehicles + s.vehicles
        ew_vehicles = e.vehicles + w.vehicles
        ns_queue = n.queue + s.queue
        ew_queue = e.queue + w.queue
        ns_wait = n.wait_sec + s.wait_sec
        ew_wait = e.wait_sec + w.wait_sec
        ns_speed = float(np.mean([n.mean_speed, s.mean_speed]))
        ew_speed = float(np.mean([e.mean_speed, w.mean_speed]))

        # Rolling 3-step queue velocity
        if len(self._records) >= 3:
            prev = self._records[-3]
            ns_delta_3s = float(ns_queue - prev["ns_queue"])
            ew_delta_3s = float(ew_queue - prev["ew_queue"])
        elif self._records:
            prev = self._records[-1]
            ns_delta_3s = float(ns_queue - prev["ns_queue"])
            ew_delta_3s = float(ew_queue - prev["ew_queue"])
        else:
            ns_delta_3s = 0.0
            ew_delta_3s = 0.0

        active_axis = 1 if snapshot.phase in (PHASE_EW_GREEN, PHASE_EW_YELLOW) else 0
        total_vehicles = ns_vehicles + ew_vehicles
        total_queue = ns_queue + ew_queue
        total_wait = ns_wait + ew_wait
        avg_wait_per_veh = total_wait / max(1, total_vehicles)
        avg_speed = float(np.mean([ns_speed, ew_speed]))

        row: Dict[str, Any] = {
            "step": snapshot.step,
            "backend": snapshot.backend,
            "scenario": snapshot.scenario,
            "phase": snapshot.phase,
            "phase_label": PHASE_LABELS.get(snapshot.phase, "Unknown"),
            "active_axis": active_axis,
            "elapsed_green_sec": snapshot.phase_elapsed,
            "n_vehicles": n.vehicles,
            "s_vehicles": s.vehicles,
            "e_vehicles": e.vehicles,
            "w_vehicles": w.vehicles,
            "n_queue": n.queue,
            "s_queue": s.queue,
            "e_queue": e.queue,
            "w_queue": w.queue,
            "n_wait_sec": round(n.wait_sec, 2),
            "s_wait_sec": round(s.wait_sec, 2),
            "e_wait_sec": round(e.wait_sec, 2),
            "w_wait_sec": round(w.wait_sec, 2),
            "ns_vehicles": ns_vehicles,
            "ew_vehicles": ew_vehicles,
            "ns_queue": ns_queue,
            "ew_queue": ew_queue,
            "ns_wait_sec": round(ns_wait, 2),
            "ew_wait_sec": round(ew_wait, 2),
            "ns_mean_speed": round(ns_speed, 2),
            "ew_mean_speed": round(ew_speed, 2),
            "ns_queue_delta_3s": ns_delta_3s,
            "ew_queue_delta_3s": ew_delta_3s,
            "queue_imbalance": float(ns_queue - ew_queue),
            "total_vehicles": total_vehicles,
            "total_queue": total_queue,
            "total_wait_sec": round(total_wait, 2),
            "avg_wait_per_veh": round(avg_wait_per_veh, 2),
            "avg_speed_mps": round(avg_speed, 2),
            "step_throughput": snapshot.step_throughput,
            "total_throughput": snapshot.total_throughput,
            "predicted_green_sec": predicted_green_sec,
            "predicted_congestion": predicted_congestion,
        }
        self._records.append(row)
        if len(self._records) > self.max_rows:
            self._records.pop(0)
        return row

    def latest_features_df(self) -> pd.DataFrame:
        """Return a 1-row DataFrame ordered by FEATURE_COLUMNS for Random Forest inference."""
        if not self._records:
            raise ValueError("No traffic records collected yet.")
        latest = self._records[-1]
        return pd.DataFrame([{col: latest[col] for col in FEATURE_COLUMNS}])

    def to_dataframe(self) -> pd.DataFrame:
        """Return all collected telemetry as a Pandas DataFrame."""
        if not self._records:
            return pd.DataFrame()
        return pd.DataFrame(self._records)

    def summary_kpis(self) -> Dict[str, float]:
        """Compute aggregate KPIs across the current episode."""
        df = self.to_dataframe()
        if df.empty:
            return {
                "steps": 0,
                "avg_wait_per_veh": 0.0,
                "avg_queue": 0.0,
                "max_queue": 0.0,
                "avg_speed_mps": 0.0,
                "total_throughput": 0,
            }
        return {
            "steps": int(len(df)),
            "avg_wait_per_veh": float(df["avg_wait_per_veh"].mean()),
            "avg_queue": float(df["total_queue"].mean()),
            "max_queue": float(df["total_queue"].max()),
            "avg_speed_mps": float(df["avg_speed_mps"].mean()),
            "total_throughput": int(df["total_throughput"].iloc[-1]),
        }
