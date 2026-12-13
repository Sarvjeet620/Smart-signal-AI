"""Smart Signal AI — Live Streamlit & Plotly Dashboard."""

from __future__ import annotations

import time

import plotly.graph_objects as go
import streamlit as st

from src.config import PHASE_LABELS, SCENARIO_PROFILES
from src.dashboard_charts import (
    build_actual_vs_pred_chart,
    build_confusion_matrix_chart,
    build_feature_importance_chart,
)
from src.data.collector import TrafficDataCollector
from src.ml.predictor import TrafficMLPredictor
from src.ml.train_model import train_and_evaluate
from src.signal.adaptive_controller import (
    AdaptiveAISignalController,
    FixedSignalController,
    step_controlled_simulation,
)
from src.signal.benchmark import run_ab_benchmark
from src.simulation.factory import create_simulator, is_sumo_available


st.set_page_config(
    page_title="Smart Signal AI | Adaptive Traffic Control",
    page_icon="🚦",
    layout="wide",
)


def _init_session_state() -> None:
    """Create the predictor and simulation only once per Streamlit session."""
    if "predictor" not in st.session_state:
        st.session_state.predictor = TrafficMLPredictor(auto_train=True)

    defaults = {
        "scenario": "morning_rush",
        "control_mode": "Smart Signal AI (Random Forest)",
        "backend_choice": "auto",
        "seed": 42,
        "running": False,
        "bench_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "sim" not in st.session_state:
        _reset_simulation()


def _reset_simulation() -> None:
    """Close the old simulator and create a new one using current settings."""
    old_sim = st.session_state.get("sim")
    if old_sim is not None:
        try:
            old_sim.close()
        except Exception:
            pass

    sim = create_simulator(
        backend=st.session_state.backend_choice,
        scenario=st.session_state.scenario,
        seed=int(st.session_state.seed),
    )
    sim.start()

    collector = TrafficDataCollector(max_rows=1800)

    if st.session_state.control_mode.startswith("Smart"):
        controller = AdaptiveAISignalController(
            predictor=st.session_state.predictor
        )
    else:
        controller = FixedSignalController()

    snapshot, decision = step_controlled_simulation(
        sim, collector, controller
    )

    st.session_state.sim = sim
    st.session_state.collector = collector
    st.session_state.controller = controller
    st.session_state.last_snapshot = snapshot
    st.session_state.last_decision = decision


def _advance_steps(n_steps: int) -> None:
    """Advance the current simulation by the requested number of steps."""
    for _ in range(n_steps):
        snapshot, decision = step_controlled_simulation(
            st.session_state.sim,
            st.session_state.collector,
            st.session_state.controller,
        )
        st.session_state.last_snapshot = snapshot
        st.session_state.last_decision = decision


def _load_report():
    """Load the saved model evaluation report."""
    try:
        return TrafficMLPredictor.load_evaluation_report()
    except (OSError, ValueError, TypeError):
        return None


_init_session_state()


# ---------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------
with st.sidebar:
    st.title("🚦 Smart Signal AI")

    sumo_ok = is_sumo_available()
    st.caption(
        "SUMO TraCI Binary: "
        f"**{'Detected' if sumo_ok else 'Not Detected (Using Built-in Engine)'}**"
    )

    scenario_keys = list(SCENARIO_PROFILES.keys())
    current_scenario_index = (
        scenario_keys.index(st.session_state.scenario)
        if st.session_state.scenario in scenario_keys
        else 0
    )

    selected_scenario = st.selectbox(
        "Traffic Scenario",
        options=scenario_keys,
        index=current_scenario_index,
        format_func=lambda key: SCENARIO_PROFILES[key]["label"],
    )
    st.caption(SCENARIO_PROFILES[selected_scenario]["description"])

    selected_mode = st.radio(
        "Signal Controller Mode",
        options=[
            "Smart Signal AI (Random Forest)",
            "Fixed-Time (30s Baseline)",
        ],
        index=0 if st.session_state.control_mode.startswith("Smart") else 1,
    )

    backend_options = ["auto", "micro_sim"]
    if sumo_ok:
        backend_options.append("sumo_traci")

    selected_backend = st.selectbox(
        "Simulation Engine",
        options=backend_options,
        index=(
            backend_options.index(st.session_state.backend_choice)
            if st.session_state.backend_choice in backend_options
            else 0
        ),
    )

    seed_val = st.number_input(
        "Random Seed",
        min_value=1,
        max_value=9999,
        value=int(st.session_state.seed),
    )
    step_delay = st.slider(
        "Live Refresh Interval (s)",
        min_value=0.1,
        max_value=1.5,
        value=0.35,
        step=0.05,
    )

    config_changed = (
        selected_scenario != st.session_state.scenario
        or selected_mode != st.session_state.control_mode
        or selected_backend != st.session_state.backend_choice
        or int(seed_val) != int(st.session_state.seed)
    )

    if config_changed:
        st.session_state.scenario = selected_scenario
        st.session_state.control_mode = selected_mode
        st.session_state.backend_choice = selected_backend
        st.session_state.seed = int(seed_val)
        st.session_state.running = False
        _reset_simulation()
        st.rerun()

    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button(
            "▶ Start" if not st.session_state.running else "⏸ Pause",
            width="stretch",
        ):
            st.session_state.running = not st.session_state.running
            st.rerun()

    with col_b:
        if st.button("↺ Reset", width="stretch"):
            st.session_state.running = False
            _reset_simulation()
            st.rerun()

    col_c, col_d = st.columns(2)
    with col_c:
        if st.button("+1 Step", width="stretch"):
            _advance_steps(1)
            st.rerun()

    with col_d:
        if st.button("+15 Steps", width="stretch"):
            _advance_steps(15)
            st.rerun()


# ---------------------------------------------------------------------
# Main header and live KPIs
# ---------------------------------------------------------------------
st.header("Smart Signal AI — Real-Time Adaptive Traffic Control")

snapshot = st.session_state.last_snapshot
decision = st.session_state.last_decision
kpis = st.session_state.collector.summary_kpis()
df_live = st.session_state.collector.to_dataframe()

m1, m2, m3, m4, m5, m6 = st.columns(6)

m1.metric("Sim Step", f"{snapshot.step}s", f"Engine: {snapshot.backend}")
m2.metric(
    "Active Phase",
    PHASE_LABELS.get(snapshot.phase, str(snapshot.phase)),
    f"Elapsed: {snapshot.phase_elapsed}s",
)

latest_row = df_live.iloc[-1] if not df_live.empty else {}

m3.metric(
    "Total Queue",
    int(latest_row.get("total_queue", 0)),
    f"Avg: {kpis.get('avg_queue', 0):.1f}",
)
m4.metric(
    "Avg Wait / Veh",
    f"{latest_row.get('avg_wait_per_veh', 0):.1f}s",
    f"Mean: {kpis.get('avg_wait_per_veh', 0):.1f}s",
)
m5.metric(
    "Throughput",
    f"{snapshot.total_throughput} veh",
    f"+{snapshot.step_throughput}/s",
)

if decision.prediction is not None:
    m6.metric(
        "RF Predicted Green",
        f"{decision.prediction.optimal_green_sec:.0f}s",
        f"Congestion: {decision.prediction.congestion_level}",
    )
else:
    m6.metric("Signal Target", "30s Fixed", "Baseline Mode")

st.info(f"**Controller Decision:** {decision.reason}")


# ---------------------------------------------------------------------
# Dashboard tabs
# ---------------------------------------------------------------------
tab_live, tab_data, tab_ml, tab_bench = st.tabs(
    [
        "1. Live Traffic Simulation",
        "2. Real-Time Traffic Data",
        "3. AI/ML Model & Evaluation",
        "4. Benchmarking",
    ]
)


# Live simulation tab
with tab_live:
    st.subheader("Live Traffic Simulation")
    st.write(
        "This page displays the latest state of the simulated intersection."
    )

    live_col1, live_col2 = st.columns(2)
    with live_col1:
        st.metric("Simulation backend", str(snapshot.backend))
        st.metric("Simulation step", f"{snapshot.step} seconds")
        st.metric("Current signal phase", str(snapshot.phase))

    with live_col2:
        st.metric("Total throughput", f"{snapshot.total_throughput} vehicles")
        st.metric("Vehicles passed this step", snapshot.step_throughput)
        st.metric("Average queue", f"{kpis.get('avg_queue', 0):.2f}")

    st.caption(
        "Use Start/Pause, Reset, +1 Step, and +15 Steps in the sidebar "
        "to control the simulation."
    )


# Real-time data tab
with tab_data:
    st.subheader("Real-Time Traffic Data")

    if df_live.empty:
        st.info("No traffic data has been collected yet.")
    else:
        st.dataframe(df_live, width="stretch", hide_index=True)

        csv_data = df_live.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download traffic data (CSV)",
            data=csv_data,
            file_name="smart_signal_traffic_data.csv",
            mime="text/csv",
        )


# Machine learning tab
with tab_ml:
    st.subheader("AI/ML Model & Evaluation")

    col_btn, col_info = st.columns([1, 3])
    report = _load_report()

    with col_btn:
        if st.button(
            "🔄 Retrain Random Forest Models",
            width="stretch",
        ):
            try:
                with st.spinner(
                    "Generating simulation episodes and training Random Forest..."
                ):
                    train_and_evaluate(
                        force_regenerate=True,
                        backend=st.session_state.backend_choice,
                    )

                    st.session_state.predictor = TrafficMLPredictor(
                        auto_train=False
                    )

                    # Update the controller to use the newly trained predictor.
                    if st.session_state.control_mode.startswith("Smart"):
                        st.session_state.controller = AdaptiveAISignalController(
                            predictor=st.session_state.predictor
                        )

                    report = _load_report()

                st.success("Random Forest models retrained and evaluated.")
            except Exception as exc:
                st.error(f"Model training failed: {exc}")

    if report:
        reg = report["regressor"]
        cls = report["classifier"]

        with col_info:
            st.caption(
                f"Trained on {report['dataset_rows']:,} simulation snapshots "
                f"({report['train_rows']:,} train / "
                f"{report['test_rows']:,} test)."
            )

        r1, r2, r3, r4, r5, r6 = st.columns(6)
        r1.metric("RF Regressor MAE", f"{reg['mae']:.2f} s")
        r2.metric("RF Regressor RMSE", f"{reg['rmse']:.2f} s")
        r3.metric("RF Regressor R²", f"{reg['r2']:.4f}")
        r4.metric("5-Fold CV R²", f"{reg['cv_r2_mean']:.4f}")
        r5.metric("RF Classifier Acc", f"{cls['accuracy'] * 100:.2f}%")
        r6.metric("RF Classifier F1", f"{cls['f1_weighted'] * 100:.2f}%")

        p1, p2 = st.columns(2)

        with p1:
            if "scatter_samples" in report:
                st.plotly_chart(
                    build_actual_vs_pred_chart(report["scatter_samples"]),
                    width="stretch",
                )

            if "feature_importance_regressor" in report:
                st.plotly_chart(
                    build_feature_importance_chart(
                        report["feature_importance_regressor"],
                        "Top Features — Green Duration Regressor",
                    ),
                    width="stretch",
                )

        with p2:
            if "labels" in cls and "confusion_matrix" in cls:
                st.plotly_chart(
                    build_confusion_matrix_chart(
                        cls["labels"],
                        cls["confusion_matrix"],
                    ),
                    width="stretch",
                )

            if "feature_importance_classifier" in report:
                st.plotly_chart(
                    build_feature_importance_chart(
                        report["feature_importance_classifier"],
                        "Top Features — Congestion Classifier",
                    ),
                    width="stretch",
                )
    else:
        st.info(
            "No evaluation report is available yet. "
            "Click Retrain Random Forest Models to generate one."
        )


# Benchmark tab
with tab_bench:
    st.subheader("Controlled A/B Comparison (Identical Traffic Seed)")

    b1, b2, b3 = st.columns([1.5, 1, 1])

    scenario_keys = list(SCENARIO_PROFILES.keys())
    current_index = (
        scenario_keys.index(st.session_state.scenario)
        if st.session_state.scenario in scenario_keys
        else 0
    )

    with b1:
        bench_scenario = st.selectbox(
            "Benchmark Scenario",
            options=scenario_keys,
            index=current_index,
            format_func=lambda key: SCENARIO_PROFILES[key]["label"],
        )

    with b2:
        bench_steps = st.slider(
            "Episode Steps (s)",
            min_value=120,
            max_value=600,
            value=300,
            step=60,
        )

    with b3:
        run_bench = st.button(
            "⚡ Run A/B Benchmark",
            width="stretch",
        )

    if run_bench:
        try:
            with st.spinner(
                "Running Fixed-Time vs. Smart Signal AI episodes..."
            ):
                st.session_state.bench_result = run_ab_benchmark(
                    scenario=bench_scenario,
                    steps=bench_steps,
                    seed=int(st.session_state.seed),
                    backend=st.session_state.backend_choice,
                )
        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")

    bench = st.session_state.get("bench_result")

    if bench:
        comp = bench["comparison"]
        fixed_kpis = bench["fixed_kpis"]
        ai_kpis = bench["ai_kpis"]

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Avg Wait / Veh (AI vs Fixed)",
            f"{ai_kpis['avg_wait_per_veh']:.2f}s",
            f"{-comp['wait_reduction_pct']:+.1f}% vs "
            f"{fixed_kpis['avg_wait_per_veh']:.2f}s",
            delta_color="inverse",
        )
        k2.metric(
            "Avg Queue Length",
            f"{ai_kpis['avg_queue']:.2f}",
            f"{-comp['queue_reduction_pct']:+.1f}% vs "
            f"{fixed_kpis['avg_queue']:.2f}",
            delta_color="inverse",
        )
        k3.metric(
            "Mean Speed (m/s)",
            f"{ai_kpis['avg_speed_mps']:.2f}",
            f"{comp['speed_gain_pct']:+.1f}% vs "
            f"{fixed_kpis['avg_speed_mps']:.2f}",
        )
        k4.metric(
            "Total Throughput",
            f"{ai_kpis['total_throughput']} veh",
            f"{comp['throughput_gain_pct']:+.1f}% vs "
            f"{fixed_kpis['total_throughput']}",
        )

        fig_wait = go.Figure()
        fig_wait.add_trace(
            go.Scatter(
                x=bench["fixed_df"]["step"],
                y=bench["fixed_df"]["avg_wait_per_veh"],
                name="Fixed-Time Avg Wait (s)",
            )
        )
        fig_wait.add_trace(
            go.Scatter(
                x=bench["ai_df"]["step"],
                y=bench["ai_df"]["avg_wait_per_veh"],
                name="Smart Signal AI Avg Wait (s)",
            )
        )
        fig_wait.update_layout(
            title="Average Wait Time: Fixed-Time vs. Smart Signal AI",
            xaxis_title="Step (s)",
            yaxis_title="Average wait per vehicle (s)",
            height=360,
        )
        st.plotly_chart(fig_wait, width="stretch")

        fig_queue = go.Figure()
        fig_queue.add_trace(
            go.Scatter(
                x=bench["fixed_df"]["step"],
                y=bench["fixed_df"]["total_queue"],
                name="Fixed-Time Total Queue",
            )
        )
        fig_queue.add_trace(
            go.Scatter(
                x=bench["ai_df"]["step"],
                y=bench["ai_df"]["total_queue"],
                name="Smart Signal AI Total Queue",
            )
        )
        fig_queue.update_layout(
            title="Total Queue Length: Fixed-Time vs. Smart Signal AI",
            xaxis_title="Step (s)",
            yaxis_title="Queued vehicles",
            height=360,
        )
        st.plotly_chart(fig_queue, width="stretch")
    else:
        st.info("Click Run A/B Benchmark to compare both controllers.")


# ---------------------------------------------------------------------
# Live auto-step loop
# ---------------------------------------------------------------------
if st.session_state.running:
    time.sleep(step_delay)
    _advance_steps(1)
    st.rerun()
