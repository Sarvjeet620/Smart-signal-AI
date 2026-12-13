"""Runtime inference wrapper for Random Forest green-time & congestion models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CONGESTION_MODEL_PATH,
    EVAL_METRICS_PATH,
    FEATURE_COLUMNS,
    GREEN_MODEL_PATH,
    MAX_GREEN_TIME,
    MIN_GREEN_TIME,
)
from src.ml.train_model import train_and_evaluate


@dataclass
class TrafficPrediction:
    optimal_green_sec: float
    congestion_level: str
    congestion_confidence: float


class TrafficMLPredictor:
    """Loads trained Random Forest models and performs real-time inference."""

    def __init__(self, auto_train: bool = True) -> None:
        if (not GREEN_MODEL_PATH.exists() or not CONGESTION_MODEL_PATH.exists()) and auto_train:
            train_and_evaluate(force_regenerate=False)

        self.reg_model = joblib.load(GREEN_MODEL_PATH)
        self.cls_model = joblib.load(CONGESTION_MODEL_PATH)

    def predict(self, features_df: pd.DataFrame) -> TrafficPrediction:
        """Predict optimal green duration and congestion class from a 1-row feature frame."""
        X = features_df[FEATURE_COLUMNS].astype(float)
        green_pred = float(self.reg_model.predict(X)[0])
        green_clipped = float(np.clip(green_pred, MIN_GREEN_TIME, MAX_GREEN_TIME))

        probs = self.cls_model.predict_proba(X)[0]
        best_idx = int(np.argmax(probs))
        congestion_label = str(self.cls_model.classes_[best_idx])
        confidence = float(probs[best_idx])

        return TrafficPrediction(
            optimal_green_sec=round(green_clipped, 1),
            congestion_level=congestion_label,
            congestion_confidence=round(confidence, 3),
        )

    @staticmethod
    def load_evaluation_report() -> Dict[str, Any] | None:
        """Read saved Scikit-learn evaluation metrics if available."""
        if not EVAL_METRICS_PATH.exists():
            return None
        return json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
