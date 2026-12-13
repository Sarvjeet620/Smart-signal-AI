"""Train and evaluate Random Forest models using Scikit-learn."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split

from src.config import (
    CONGESTION_LABELS,
    CONGESTION_MODEL_PATH,
    EVAL_METRICS_PATH,
    FEATURE_COLUMNS,
    GREEN_MODEL_PATH,
    MODELS_DIR,
    TRAINING_DATA_PATH,
)
from src.ml.dataset_generator import generate_training_dataset


def train_and_evaluate(
    dataset_path: Path | None = None,
    force_regenerate: bool = False,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Train Random Forest Regressor & Classifier and persist models + evaluation JSON."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = dataset_path or TRAINING_DATA_PATH

    if force_regenerate or not csv_path.exists():
        df = generate_training_dataset(backend=backend, output_path=csv_path)
    else:
        df = pd.read_csv(csv_path)

    X = df[FEATURE_COLUMNS].astype(float)
    y_reg = df["optimal_green_sec"].astype(float)
    y_cls = df["congestion_level"].astype(str)

    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_cls_train,
        y_cls_test,
    ) = train_test_split(
        X,
        y_reg,
        y_cls,
        test_size=0.2,
        random_state=42,
        stratify=y_cls,
    )

    # 1. Random Forest Regressor for adaptive green duration
    reg_model = RandomForestRegressor(
        n_estimators=160,
        max_depth=14,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    reg_model.fit(X_train, y_reg_train)
    y_reg_pred = reg_model.predict(X_test)

    cv_r2 = cross_val_score(reg_model, X_train, y_reg_train, cv=5, scoring="r2")

    reg_metrics = {
        "mae": round(float(mean_absolute_error(y_reg_test, y_reg_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_reg_test, y_reg_pred)), 4),
        "r2": round(float(r2_score(y_reg_test, y_reg_pred)), 4),
        "cv_r2_mean": round(float(np.mean(cv_r2)), 4),
        "cv_r2_std": round(float(np.std(cv_r2)), 4),
    }

    # 2. Random Forest Classifier for congestion severity
    cls_model = RandomForestClassifier(
        n_estimators=160,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    cls_model.fit(X_train, y_cls_train)
    y_cls_pred = cls_model.predict(X_test)

    present_labels = [lbl for lbl in CONGESTION_LABELS if lbl in set(y_cls)]
    cm = confusion_matrix(y_cls_test, y_cls_pred, labels=present_labels)

    cls_metrics = {
        "accuracy": round(float(accuracy_score(y_cls_test, y_cls_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_cls_test, y_cls_pred, average="weighted", zero_division=0)),
            4,
        ),
        "recall_weighted": round(
            float(recall_score(y_cls_test, y_cls_pred, average="weighted", zero_division=0)),
            4,
        ),
        "f1_weighted": round(
            float(f1_score(y_cls_test, y_cls_pred, average="weighted", zero_division=0)),
            4,
        ),
        "labels": present_labels,
        "confusion_matrix": cm.tolist(),
    }

    # Feature importances
    reg_importance = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(
            zip(FEATURE_COLUMNS, reg_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]
    cls_importance = [
        {"feature": feat, "importance": round(float(imp), 4)}
        for feat, imp in sorted(
            zip(FEATURE_COLUMNS, cls_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    # Sample actual vs predicted points for dashboard scatter plot
    sample_n = min(350, len(y_reg_test))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(y_reg_test), size=sample_n, replace=False)
    y_reg_test_arr = y_reg_test.to_numpy()
    scatter_samples = {
        "actual": [round(float(y_reg_test_arr[i]), 2) for i in sample_idx],
        "predicted": [round(float(y_reg_pred[i]), 2) for i in sample_idx],
    }

    # Persist artifacts
    joblib.dump(reg_model, GREEN_MODEL_PATH)
    joblib.dump(cls_model, CONGESTION_MODEL_PATH)

    report = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURE_COLUMNS,
        "regressor": reg_metrics,
        "classifier": cls_metrics,
        "feature_importance_regressor": reg_importance,
        "feature_importance_classifier": cls_importance,
        "scatter_samples": scatter_samples,
    }
    EVAL_METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    metrics = train_and_evaluate(force_regenerate=True)
    print(json.dumps(
        {
            "dataset_rows": metrics["dataset_rows"],
            "regressor": metrics["regressor"],
            "classifier": {k: v for k, v in metrics["classifier"].items() if k != "confusion_matrix"},
        },
        indent=2,
    ))
