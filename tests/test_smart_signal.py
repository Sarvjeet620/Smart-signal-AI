"""Unit and integration tests for Smart Signal AI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import FEATURE_COLUMNS, MAX_GREEN_TIME, MIN_GREEN_TIME, PHASE_NS_GREEN
from src.dashboard_charts import (
    build_approach_bar_chart,
    build_intersection_figure,
    build_queue_timeseries,
    build_wait_speed_timeseries,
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
from src.simulation.factory import create_simulator
from sumo_config.sumo_builder import write_scenario_routes


class TestSmartSignalAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = train_and_evaluate(force_regenerate=True, backend="micro_sim")
        cls.predictor = TrafficMLPredictor(auto_train=False)

    def test_sumo_route_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "test.rou.xml"
            written = write_scenario_routes("morning_rush", output_path=out, duration_sec=600)
            self.assertTrue(written.exists())
            content = written.read_text(encoding="utf-8")
            self.assertIn('id="f_NS"', content)
            self.assertIn('end="600"', content)

    def test_random_forest_evaluation_quality(self) -> None:
        self.assertGreater(self.report["dataset_rows"], 1000)
        self.assertGreater(self.report["regressor"]["r2"], 0.80)
        self.assertLess(self.report["regressor"]["mae"], 4.0)
        self.assertGreater(self.report["classifier"]["accuracy"], 0.80)

    def test_simulation_and_data_collector_features(self) -> None:
        sim = create_simulator(backend="micro_sim", scenario="balanced", seed=11)
        collector = TrafficDataCollector()
        sim.start()
        try:
            for _ in range(15):
                snap = sim.step()
                collector.record(snap)
        finally:
            sim.close()

        feat_df = collector.latest_features_df()
        self.assertEqual(list(feat_df.columns), FEATURE_COLUMNS)
        pred = self.predictor.predict(feat_df)
        self.assertGreaterEqual(pred.optimal_green_sec, MIN_GREEN_TIME)
        self.assertLessEqual(pred.optimal_green_sec, MAX_GREEN_TIME)

    def test_adaptive_vs_fixed_controllers_and_charts(self) -> None:
        sim = create_simulator(backend="micro_sim", scenario="asymmetric_surge", seed=21)
        collector = TrafficDataCollector()
        controller = AdaptiveAISignalController(predictor=self.predictor)
        sim.start()
        try:
            last_snap = None
            for _ in range(45):
                last_snap, _ = step_controlled_simulation(sim, collector, controller)
        finally:
            sim.close()

        df = collector.to_dataframe()
        self.assertEqual(len(df), 45)
        self.assertIsNotNone(last_snap)

        fig_int = build_intersection_figure(last_snap)
        fig_q = build_queue_timeseries(df)
        fig_w = build_wait_speed_timeseries(df)
        fig_b = build_approach_bar_chart(last_snap)
        self.assertGreater(len(fig_int.data), 0)
        self.assertEqual(len(fig_q.data), 3)
        self.assertEqual(len(fig_w.data), 2)
        self.assertGreater(len(fig_b.data), 0)

    def test_ab_benchmark_comparison(self) -> None:
        result = run_ab_benchmark(
            scenario="morning_rush",
            steps=180,
            seed=99,
            backend="micro_sim",
        )
        self.assertIn("wait_reduction_pct", result["comparison"])
        self.assertEqual(len(result["fixed_df"]), 180)
        self.assertEqual(len(result["ai_df"]), 180)
        # Adaptive AI should outperform or at least meaningfully reduce wait on asymmetric rush
        self.assertGreater(result["comparison"]["wait_reduction_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
