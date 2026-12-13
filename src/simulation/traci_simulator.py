"""SUMO TraCI traffic simulation controller."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List

from src.config import (
    ALL_LANES,
    APPROACHES,
    INCOMING_LANES,
    PHASE_NS_GREEN,
    SUMO_DIR,
    TLS_ID,
)
from src.simulation.base import ApproachStats, BaseTrafficSimulator, SimulationSnapshot
from sumo_config.sumo_builder import (
    build_sumo_network,
    find_sumo_binary,
    write_scenario_routes,
)


class SumoTraCISimulator(BaseTrafficSimulator):
    """Controls a live SUMO simulation using TraCI."""

    backend_name = "sumo_traci"

    def __init__(
        self,
        scenario: str = "balanced",
        seed: int = 42,
        use_gui: bool = False,
        duration_sec: int = 3600,
    ) -> None:
        self.scenario = scenario
        self.seed = seed
        self.use_gui = use_gui
        self.duration_sec = duration_sec
        self._label = f"smart_signal_{uuid.uuid4().hex[:8]}"
        self._conn = None
        self._step_count = 0
        self._current_phase = PHASE_NS_GREEN
        self._phase_elapsed = 0
        self._total_throughput = 0
        self._temp_cfg: Path | None = None
        self._temp_rou: Path | None = None

    
    def start(self) -> None:
        import traci
        from xml.sax.saxutils import quoteattr

        print("\n========== SMART SIGNAL AI ==========")
        print("Starting SUMO traffic simulation...")

        binary_name = "sumo-gui" if self.use_gui else "sumo"
        sumo_bin = find_sumo_binary(binary_name)

        if not sumo_bin:
            raise RuntimeError(
                f"SUMO binary '{binary_name}' not found. "
                "Check your SUMO installation and PATH."
            )

        print(f"SUMO binary: {sumo_bin}")

        # Step 1: Generate SUMO network
        net_path = build_sumo_network(force=False)

        if not net_path or not Path(net_path).exists():
            raise FileNotFoundError(
                f"SUMO network file not found: {net_path}"
            )

        # Step 2: Generate traffic routes
        self._temp_rou = SUMO_DIR / f".tmp_{self._label}.rou.xml"

        write_scenario_routes(
            self.scenario,
            output_path=self._temp_rou,
            duration_sec=self.duration_sec,
        )

        if not self._temp_rou.exists():
            raise FileNotFoundError(
                f"SUMO route file not found: {self._temp_rou}"
            )

        # Step 3: Generate SUMO configuration
        self._temp_cfg = SUMO_DIR / f".tmp_{self._label}.sumocfg"

        self._temp_cfg.write_text(
            f"""<configuration>
    <input>
        <net-file value={quoteattr(str(Path(net_path).resolve()))}/>
        <route-files value={quoteattr(str(self._temp_rou.resolve()))}/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{self.duration_sec}"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <time-to-teleport value="-1"/>
        <no-step-log value="true"/>
    </processing>
</configuration>
""",
            encoding="utf-8",
        )

        # Step 4: Create SUMO log file
        log_path = SUMO_DIR / f"{self._label}.log"

        cmd = [
            str(sumo_bin),
            "-c",
            str(self._temp_cfg.resolve()),
            "--seed",
            str(self.seed),
            "--duration-log.disable",
            "true",
            "--log",
            str(log_path.resolve()),
        ]

        print("SUMO configuration:", self._temp_cfg)
        print("SUMO route file:", self._temp_rou)
        print("SUMO log file:", log_path)

        # Step 5: Start SUMO and connect TraCI
        try:
            traci.start(cmd, label=self._label)

            self._conn = traci.getConnection(self._label)

            # Verify traffic light exists
            traffic_lights = self._conn.trafficlight.getIDList()

            if TLS_ID not in traffic_lights:
                raise RuntimeError(
                    f"Traffic light '{TLS_ID}' not found. "
                    f"Available traffic lights: {traffic_lights}"
                )

            self._conn.trafficlight.setPhase(
                TLS_ID, self._current_phase
            )

            self._conn.trafficlight.setPhaseDuration(
                TLS_ID, 99999
            )

            print("SUMO connected successfully!")
            print("Traffic lights:", traffic_lights)
            print("====================================\n")

        except Exception as e:
            print("\nSUMO STARTUP FAILED!")
            print("Error:", repr(e))

            if log_path.exists():
                print("\n========== SUMO LOG ==========")
                print(
                    log_path.read_text(
                        encoding="utf-8",
                        errors="replace"
                    )
                )
                print("==============================")

            raise RuntimeError(
                "Could not start SUMO. Check the SUMO log above."
            ) from e

    def set_phase(self, phase: int) -> None:
        if phase != self._current_phase:
            self._current_phase = phase
            self._phase_elapsed = 0
            if self._conn is not None:
                self._conn.trafficlight.setPhase(TLS_ID, phase)
                self._conn.trafficlight.setPhaseDuration(TLS_ID, 99999)

    def get_phase(self) -> int:
        return self._current_phase

    def step(self) -> SimulationSnapshot:
        if self._conn is None:
            raise RuntimeError("Simulator not started. Call start() first.")

        self._conn.simulationStep()
        self._step_count += 1
        self._phase_elapsed += 1

        step_arrived = int(self._conn.simulation.getArrivedNumber())
        self._total_throughput += step_arrived

        lane_stats: Dict[str, ApproachStats] = {}
        for lane_id in ALL_LANES:
            vehs = int(self._conn.lane.getLastStepVehicleNumber(lane_id))
            halt = int(self._conn.lane.getLastStepHaltingNumber(lane_id))
            wait = float(self._conn.lane.getWaitingTime(lane_id))
            speed = float(self._conn.lane.getLastStepMeanSpeed(lane_id))
            lane_stats[lane_id] = ApproachStats(
                vehicles=vehs,
                queue=halt,
                wait_sec=wait,
                mean_speed=speed,
            )

        approach_stats: Dict[str, ApproachStats] = {}
        for app in APPROACHES:
            lanes = INCOMING_LANES[app]
            vehs = sum(lane_stats[l].vehicles for l in lanes)
            queue = sum(lane_stats[l].queue for l in lanes)
            wait = sum(lane_stats[l].wait_sec for l in lanes)
            speeds = [lane_stats[l].mean_speed for l in lanes if lane_stats[l].vehicles > 0]
            mean_speed = sum(speeds) / len(speeds) if speeds else 13.89
            approach_stats[app] = ApproachStats(
                vehicles=vehs,
                queue=queue,
                wait_sec=wait,
                mean_speed=mean_speed,
            )

        vehicle_positions: List[Dict[str, float | str | bool]] = []
        for vid in self._conn.vehicle.getIDList():
            lane_id = self._conn.vehicle.getLaneID(vid)
            if lane_id in ALL_LANES:
                lane_len = max(1.0, float(self._conn.lane.getLength(lane_id)))
                pos_ratio = min(1.0, max(0.0, float(self._conn.vehicle.getLanePosition(vid)) / lane_len))
                speed = float(self._conn.vehicle.getSpeed(vid))
                approach = lane_id[0]
                vehicle_positions.append(
                    {
                        "id": vid,
                        "approach": approach,
                        "lane": lane_id,
                        "pos_ratio": pos_ratio,
                        "speed": speed,
                        "stopped": speed < 0.5,
                    }
                )

        return SimulationSnapshot(
            step=self._step_count,
            backend=self.backend_name,
            scenario=self.scenario,
            phase=self._current_phase,
            phase_elapsed=self._phase_elapsed,
            approach_stats=approach_stats,
            lane_stats=lane_stats,
            step_throughput=step_arrived,
            total_throughput=self._total_throughput,
            vehicle_positions=vehicle_positions,
        )

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None
        for tmp in (self._temp_cfg, self._temp_rou):
            if tmp and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
