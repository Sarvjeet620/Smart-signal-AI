# Smart Signal AI

**Real-Time Adaptive Traffic Signal Optimization Using SUMO TraCI, Random Forest ML, and Live Telemetry Analytics**

Smart Signal AI is an end-to-end intelligent transportation system (ITS) that replaces static fixed-timer traffic lights with a data-driven **Random Forest** controller. It ingests live per-lane vehicle telemetry from **SUMO (via TraCI)**, predicts optimal green-phase durations and intersection congestion severity in real time, and visualizes intersection dynamics and A/B performance gains in an interactive **Streamlit + Plotly** dashboard.

---

## Key Features

- **Live Traffic Simulation (`SUMO` + `TraCI`)**
  - Models a 4-way, 2-lane signalized intersection (`J0`) defined in standard SUMO XML files (`intersection.nod.xml`, `intersection.edg.xml`, `intersection.con.xml`, `intersection.tll.xml`, `intersection.net.xml`, `intersection.rou.xml`, `intersection.sumocfg`).
  - Automatically falls back to a physics-consistent built-in microscopic simulator (`BuiltinMicroSimulator`) if native SUMO binaries are not installed, ensuring zero-friction local execution.

- **Real-Time Traffic Data Pipeline (`Pandas`, `NumPy`)**
  - Captures 1-second simulation snapshots across all 8 incoming lanes (`N2J_0/1`, `S2J_0/1`, `E2J_0/1`, `W2J_0/1`).
  - Engineers rolling 3-second queue growth deltas, axis imbalance, waiting time accumulation, and mean corridor speeds.

- **AI/ML Prediction & Evaluation (`Random Forest`, `Scikit-learn`)**
  - **`RandomForestRegressor`**: Predicts optimal active green-phase duration (`10s`–`55s`) from current queue pressure, arrival momentum, and opposing demand.
  - **`RandomForestClassifier`**: Classifies intersection congestion into `Low`, `Moderate`, `High`, or `Critical`.
  - Evaluated with MAE, RMSE, $R^2$, 5-Fold Cross-Validation, Accuracy, Precision, Recall, Weighted F1-Score, and Confusion Matrix.

- **Adaptive Traffic Signal Control & A/B Benchmarking**
  - Enforces minimum green (`10s`), maximum green starvation cap (`55s`), mandatory yellow clearance (`3s`), and early gap-out when an active axis clears while opposing vehicles wait.
  - Includes a controlled A/B benchmark runner comparing **Smart Signal AI** against a **Fixed-Time (30s)** baseline on identical random seeds.

- **Interactive Live Dashboard (`Streamlit`, `Plotly`)**
  - **Tab 1 — Live Traffic Simulation**: Animated 2D intersection canvas with moving/stopped vehicles, live signal beacons, and Play/Pause/Step controls.
  - **Tab 2 — Real-Time Traffic Data**: Streaming axis queue, delay, and speed charts plus live Pandas table and CSV export.
  - **Tab 3 — AI/ML Model & Evaluation**: Regression scatter plot, confusion matrix heatmap, feature importances, and one-click model retraining.
  - **Tab 4 — Adaptive vs. Fixed Benchmark**: Side-by-side KPI delta cards and wait/queue comparison curves.

---

## Technology Stack
| Component | Technology |
| --- | --- |
| Programming Language | Python 3.13 |
| Traffic Simulation | SUMO (Simulation of Urban MObility) |
| Simulation Control | SUMO TraCI (`traci`, `sumolib`) |
| Data Processing | Pandas, NumPy |
| Machine Learning | Random Forest (`RandomForestRegressor`, `RandomForestClassifier`) |
| Model Evaluation | Scikit-learn (`MAE`, `RMSE`, `R²`, `Cross-Validation`, `F1`, `Confusion Matrix`) |
| Visualization & UI | Streamlit, Plotly |
| Testing | Python `unittest` |
---

## System Architecture

```text
+-------------------------------------------------------------------+
|               SUMO (TraCI) / Built-in Micro-Simulator             |
|        4-Way 2-Lane Intersection (J0) | 1s Simulation Ticks       |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|              TrafficDataCollector (Pandas & NumPy)                |
|  Per-lane queues, waiting times, speeds, 3s deltas, imbalance     |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|            TrafficMLPredictor (Scikit-learn Random Forest)        |
|  - Regressor: Optimal Green Duration (10s - 55s)                  |
|  - Classifier: Congestion Level (Low / Moderate / High / Critical)|
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|           AdaptiveAISignalController -> TraCI Phase Set           |
|  Min-Green (10s) | Early Gap-Out | Max-Green Cap (55s) | Yellow 3s|
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                 Streamlit + Plotly Live Dashboard                 |
|  Live Intersection View | Telemetry | ML Metrics | A/B Benchmark  |
+-------------------------------------------------------------------+
```

---

## Model Evaluation Summary

Models are trained across 20 multi-scenario simulation episodes (`6,495` total samples: `5,196` train / `1,299` test) stored in `models/evaluation_metrics.json`:

| Model | Metric | Score |
| :--- | :--- | :--- |
| **Random Forest Regressor** *(Green Duration)* | MAE | `0.0803 s` |
| | RMSE | `0.2171 s` |
| | $R^2$ Score | `0.9727` |
| | 5-Fold CV $R^2$ | `0.9647` (± `0.0078`) |
| **Random Forest Classifier** *(Congestion Level)* | Accuracy | `97.61%` |
| | Precision (Weighted) | `97.63%` |
| | Recall (Weighted) | `97.61%` |
| | F1-Score (Weighted) | `97.62%` |

---

## Project Structure

```text
smart-signal-ai/
├── app.py                              # Streamlit + Plotly live dashboard entry point
├── README.md                           # Project documentation
├── requirements.txt                    # Python dependencies
├── .venv/                              # Project Python virtual environment
│
├── data/
│   └── traffic_training_data.csv       # Multi-scenario simulation training dataset
│
├── models/
│   ├── rf_green_duration.joblib        # Trained Random Forest Regressor
│   ├── rf_congestion_level.joblib      # Trained Random Forest Classifier
│   └── evaluation_metrics.json         # Scikit-learn metrics & plot samples
│
├── src/
│   ├── __init__.py
│   ├── config.py                       # Topology, phase IDs, scenarios & model paths
│   ├── dashboard_charts.py             # Reusable Plotly chart builders
│   ├── data/
│   │   ├── __init__.py
│   │   └── collector.py                # Real-time Pandas/NumPy feature extractor
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── dataset_generator.py        # Scenario episode data generator
│   │   ├── train_model.py              # Random Forest training & evaluation script
│   │   └── predictor.py                # Runtime ML inference wrapper
│   ├── signal/
│   │   ├── __init__.py
│   │   ├── adaptive_controller.py      # Fixed-Time vs. Adaptive AI controllers
│   │   └── benchmark.py                # Controlled A/B comparison runner
│   └── simulation/
│       ├── __init__.py
│       ├── base.py                     # Simulator interface & snapshot dataclasses
│       ├── traci_simulator.py          # SUMO TraCI simulation controller
│       ├── micro_simulator.py          # Built-in fallback micro-simulator
│       └── factory.py                  # Auto-selects SUMO TraCI or fallback engine
│
├── sumo_config/
│   ├── intersection.nod.xml            # Junction & perimeter nodes
│   ├── intersection.edg.xml            # 2-lane incoming/outgoing edges
│   ├── intersection.con.xml            # Lane-to-lane connections
│   ├── intersection.tll.xml            # Traffic light phase states
│   ├── intersection.net.xml            # Compiled SUMO road network
│   ├── intersection.rou.xml            # Vehicle types & demand flows
│   ├── intersection.sumocfg            # Main SUMO configuration file
│   └── sumo_builder.py                 # netconvert wrapper & route generator
│
└── tests/
    └── test_smart_signal.py            # Unit & integration test suite
```

---

## Getting Started (Windows PowerShell)

### 1. Navigate to the Project Directory
```powershell
cd "C:\Users\Sarvjeet Kumar\.gemini\antigravity\scratch\smart-signal-ai"
```

### 2. Install Dependencies (if setting up fresh)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Note on SUMO:** Installing `eclipse-sumo`, `traci`, and `sumolib` (included in `requirements.txt`) enables native **SUMO TraCI** simulation automatically. If SUMO is not installed, the application seamlessly uses the built-in micro-simulator.

### 3. Launch the Live Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### 4. Retrain Models or Run Tests
```powershell
# Regenerate dataset and retrain Random Forest models
.\.venv\Scripts\python.exe -m src.ml.train_model

# Run the unit and integration test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Supported Traffic Scenarios

| Scenario Key | Description |
| :--- | :--- |
| `balanced` | Moderate steady traffic across North, South, East, and West approaches |
| `morning_rush` | Heavy commuter surge along the North-South corridor |
| `evening_rush` | High East-West outbound arterial demand |
| `asymmetric_surge` | Sudden heavy load spike on the Northbound approach |
| `night_low` | Off-peak light traffic with sporadic arrivals |
