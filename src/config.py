"""Central configuration for Smart Signal AI."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMO_DIR = PROJECT_ROOT / "sumo_config"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

TLS_ID = "J0"

APPROACHES = ("N", "S", "E", "W")
INCOMING_EDGES = {
    "N": "N2J",
    "S": "S2J",
    "E": "E2J",
    "W": "W2J",
}
INCOMING_LANES = {
    "N": ["N2J_0", "N2J_1"],
    "S": ["S2J_0", "S2J_1"],
    "E": ["E2J_0", "E2J_1"],
    "W": ["W2J_0", "W2J_1"],
}
ALL_LANES = [lane for lanes in INCOMING_LANES.values() for lane in lanes]

# Phase definitions matching intersection.tll.xml
PHASE_NS_GREEN = 0
PHASE_NS_YELLOW = 1
PHASE_EW_GREEN = 2
PHASE_EW_YELLOW = 3

PHASE_LABELS = {
    PHASE_NS_GREEN: "North-South Green",
    PHASE_NS_YELLOW: "North-South Yellow",
    PHASE_EW_GREEN: "East-West Green",
    PHASE_EW_YELLOW: "East-West Yellow",
}

# Signal timing safety bounds (seconds)
MIN_GREEN_TIME = 10
MAX_GREEN_TIME = 55
YELLOW_DURATION = 3
FIXED_GREEN_DURATION = 30

CONGESTION_LABELS = ["Low", "Moderate", "High", "Critical"]

SCENARIO_PROFILES = {
    "balanced": {
        "label": "Balanced Urban Flow",
        "description": "Moderate steady traffic across all four approaches.",
        "arrival_rates_vph": {"N": 480, "S": 470, "E": 400, "W": 400},
    },
    "morning_rush": {
        "label": "Morning Rush Hour (N-S Heavy)",
        "description": "Heavy commuter surge on North-South corridor.",
        "arrival_rates_vph": {"N": 920, "S": 840, "E": 380, "W": 360},
    },
    "evening_rush": {
        "label": "Evening Rush Hour (E-W Heavy)",
        "description": "High East-West outbound arterial demand.",
        "arrival_rates_vph": {"N": 410, "S": 390, "E": 900, "W": 860},
    },
    "asymmetric_surge": {
        "label": "Asymmetric Event Surge (North Spike)",
        "description": "Sudden heavy load from Northbound arterial.",
        "arrival_rates_vph": {"N": 1080, "S": 420, "E": 340, "W": 330},
    },
    "night_low": {
        "label": "Off-Peak / Late Evening",
        "description": "Light traffic with sporadic arrivals.",
        "arrival_rates_vph": {"N": 190, "S": 180, "E": 170, "W": 160},
    },
}

FEATURE_COLUMNS = [
    "ns_vehicles",
    "ew_vehicles",
    "ns_queue",
    "ew_queue",
    "ns_wait_sec",
    "ew_wait_sec",
    "ns_mean_speed",
    "ew_mean_speed",
    "n_queue",
    "s_queue",
    "e_queue",
    "w_queue",
    "active_axis",          # 0 = N-S green, 1 = E-W green
    "elapsed_green_sec",
    "ns_queue_delta_3s",
    "ew_queue_delta_3s",
    "queue_imbalance",
]

GREEN_MODEL_PATH = MODELS_DIR / "rf_green_duration.joblib"
CONGESTION_MODEL_PATH = MODELS_DIR / "rf_congestion_level.joblib"
EVAL_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
TRAINING_DATA_PATH = DATA_DIR / "traffic_training_data.csv"
