"""SUMO network and route file builder for the 4-way intersection."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict

from src.config import SCENARIO_PROFILES, SUMO_DIR


def find_sumo_binary(name: str = "sumo") -> str | None:
    """Locate a SUMO binary (sumo, sumo-gui, netconvert) on PATH or SUMO_HOME."""
    exe_name = f"{name}.exe" if os.name == "nt" else name
    found = shutil.which(name) or shutil.which(exe_name)
    if found:
        return found

    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home:
        candidate = Path(sumo_home) / "bin" / exe_name
        if candidate.exists():
            return str(candidate)

    # Check eclipse-sumo Python package if installed
    try:
        import sumo  # type: ignore

        pkg_bin = Path(sumo.__file__).resolve().parent / "bin" / exe_name
        if pkg_bin.exists():
            return str(pkg_bin)
    except Exception:
        pass

    return None


def build_sumo_network(force: bool = False) -> Path:
    """Compile intersection.net.xml using SUMO netconvert if available."""
    net_path = SUMO_DIR / "intersection.net.xml"
    if net_path.exists() and not force:
        return net_path

    netconvert = find_sumo_binary("netconvert")
    if not netconvert:
        raise FileNotFoundError(
            "SUMO 'netconvert' binary not found. Install SUMO or eclipse-sumo to compile .net.xml."
        )

    cmd = [
        netconvert,
        "--node-files",
        str(SUMO_DIR / "intersection.nod.xml"),
        "--edge-files",
        str(SUMO_DIR / "intersection.edg.xml"),
        "--connection-files",
        str(SUMO_DIR / "intersection.con.xml"),
        "--tllogic-files",
        str(SUMO_DIR / "intersection.tll.xml"),
        "--output-file",
        str(net_path),
        "--no-turnarounds",
        "true",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return net_path


def write_scenario_routes(
    scenario_key: str,
    output_path: Path | None = None,
    duration_sec: int = 3600,
) -> Path:
    """Write a scenario-specific SUMO .rou.xml file from SCENARIO_PROFILES."""
    profile = SCENARIO_PROFILES.get(scenario_key, SCENARIO_PROFILES["balanced"])
    rates: Dict[str, float] = profile["arrival_rates_vph"]

    target = output_path or (SUMO_DIR / "intersection.rou.xml")

    ns_main = max(40, int(rates["N"] * 0.68))
    ns_turn = max(15, int(rates["N"] * 0.16))
    sn_main = max(40, int(rates["S"] * 0.68))
    sn_turn = max(15, int(rates["S"] * 0.16))
    ew_main = max(40, int(rates["E"] * 0.68))
    ew_turn = max(15, int(rates["E"] * 0.16))
    we_main = max(40, int(rates["W"] * 0.68))
    we_turn = max(15, int(rates["W"] * 0.16))

    xml = f"""<routes>
    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="4.5" minGap="2.5" maxSpeed="13.89" color="0.2,0.7,1.0"/>
    <vType id="bus" accel="1.2" decel="4.0" sigma="0.5" length="10.0" minGap="3.0" maxSpeed="11.11" color="1.0,0.8,0.0"/>

    <route id="N_S" edges="N2J J2S"/>
    <route id="N_W" edges="N2J J2W"/>
    <route id="N_E" edges="N2J J2E"/>

    <route id="S_N" edges="S2J J2N"/>
    <route id="S_E" edges="S2J J2E"/>
    <route id="S_W" edges="S2J J2W"/>

    <route id="E_W" edges="E2J J2W"/>
    <route id="E_N" edges="E2J J2N"/>
    <route id="E_S" edges="E2J J2S"/>

    <route id="W_E" edges="W2J J2E"/>
    <route id="W_S" edges="W2J J2S"/>
    <route id="W_N" edges="W2J J2N"/>

    <flow id="f_NS" type="car" route="N_S" begin="0" end="{duration_sec}" vehsPerHour="{ns_main}" departLane="best" departSpeed="max"/>
    <flow id="f_NW" type="car" route="N_W" begin="0" end="{duration_sec}" vehsPerHour="{ns_turn}" departLane="best" departSpeed="max"/>
    <flow id="f_NE" type="car" route="N_E" begin="0" end="{duration_sec}" vehsPerHour="{ns_turn}" departLane="best" departSpeed="max"/>

    <flow id="f_SN" type="car" route="S_N" begin="0" end="{duration_sec}" vehsPerHour="{sn_main}" departLane="best" departSpeed="max"/>
    <flow id="f_SE" type="car" route="S_E" begin="0" end="{duration_sec}" vehsPerHour="{sn_turn}" departLane="best" departSpeed="max"/>
    <flow id="f_SW" type="car" route="S_W" begin="0" end="{duration_sec}" vehsPerHour="{sn_turn}" departLane="best" departSpeed="max"/>

    <flow id="f_EW" type="car" route="E_W" begin="0" end="{duration_sec}" vehsPerHour="{ew_main}" departLane="best" departSpeed="max"/>
    <flow id="f_EN" type="car" route="E_N" begin="0" end="{duration_sec}" vehsPerHour="{ew_turn}" departLane="best" departSpeed="max"/>
    <flow id="f_ES" type="car" route="E_S" begin="0" end="{duration_sec}" vehsPerHour="{ew_turn}" departLane="best" departSpeed="max"/>

    <flow id="f_WE" type="car" route="W_E" begin="0" end="{duration_sec}" vehsPerHour="{we_main}" departLane="best" departSpeed="max"/>
    <flow id="f_WS" type="car" route="W_S" begin="0" end="{duration_sec}" vehsPerHour="{we_turn}" departLane="best" departSpeed="max"/>
    <flow id="f_WN" type="car" route="W_N" begin="0" end="{duration_sec}" vehsPerHour="{we_turn}" departLane="best" departSpeed="max"/>
</routes>
"""
    target.write_text(xml, encoding="utf-8")
    return target
