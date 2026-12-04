"""Independent component replacement on a fixed traffic observation panel."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .assign import assign_scenario
from .paths import runs_root
from .score import mean_geh_squared, recovery


CASE_FILES = ("demand.csv", "link.csv", "sensor_data.csv", "node.csv", "zone_id.csv",
              "reference_flows.csv", "meta.json", "ground_truth.json", "aliases.json",
              "assign_meta.json", "reference_manifest.json")


def copy_case(source: Path, destination: Path) -> Path:
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name in CASE_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)
    manifest = destination / "reference_manifest.json"
    if manifest.is_file():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        ref = Path(record["directory"])
        if not ref.is_absolute():
            ref = (source / ref).resolve()
        record = {"directory": os.path.relpath(ref, destination)}
        manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return destination


def reference_action(truth: dict) -> dict:
    fault = str(truth.get("fault_class") or "none")
    magnitude = truth.get("magnitude")
    operation = {
        "demand_deficit": "scale_od", "demand_surplus": "scale_od",
        "capacity_cut": "restore_capacity", "sensor_bias": "downweight_sensors",
        "none": "none",
    }.get(fault)
    if operation is None:
        raise ValueError(f"Unsupported fault: {fault}")
    return {
        "fault_class": fault,
        "intervention_type": operation,
        "intervention_magnitude": 1.0 / float(magnitude) if magnitude and operation in {"scale_od", "restore_capacity"} else 1.0,
        "target_zones": list(truth.get("target_zones") or []),
        "target_od_pairs": [list(pair) for pair in truth.get("target_od_pairs") or []],
        "target_sensor_ids": list(truth.get("target_sensor_ids") or []),
    }


def _apply_action(case: Path, action: dict) -> None:
    operation = action.get("intervention_type", "none")
    if operation in {"none", "escalate", "downweight_sensors"}:
        return
    magnitude = action.get("intervention_magnitude")
    if type(magnitude) not in (int, float) or not 0.2 <= float(magnitude) <= 8:
        raise ValueError("A numerical update needs a multiplier in [0.2, 8]")
    if operation == "scale_od":
        pairs = {tuple(map(int, pair)) for pair in action.get("target_od_pairs") or []}
        if not pairs:
            return
        path = case / "demand.csv"
        demand = pd.read_csv(path)
        mask = pd.Series([(int(o), int(d)) in pairs for o, d in zip(demand.o_zone_id, demand.d_zone_id)], index=demand.index)
        if not mask.any():
            return
        demand.loc[mask, "volume"] *= float(magnitude)
        demand.to_csv(path, index=False)
        return
    if operation == "restore_capacity":
        ids = {int(sensor) for sensor in action.get("target_sensor_ids") or []}
        if not ids:
            return
        sensors = pd.read_csv(case / "sensor_data.csv")
        targets = set(zip(sensors.loc[sensors.sensor_id.isin(ids), "from_node_id"].astype(int),
                          sensors.loc[sensors.sensor_id.isin(ids), "to_node_id"].astype(int)))
        if not targets:
            return
        path = case / "link.csv"
        links = pd.read_csv(path)
        mask = [(int(a), int(b)) in targets for a, b in zip(links.from_node_id, links.to_node_id)]
        if not any(mask):
            return
        links.loc[mask, "capacity"] *= float(magnitude)
        links.to_csv(path, index=False)
        return
    raise ValueError(f"Unsupported numerical intervention: {operation}")


def execute_action(
    scenario: Path,
    action: dict,
    *,
    max_iterations: int = 100000,
    sensor_ids: list[int] | None = None,
) -> dict:
    """Reassign an independent copy; retain flows for panel-specific analysis."""
    scenario = Path(scenario)
    destination = Path(tempfile.mkdtemp(prefix="outcome_", dir=runs_root()))
    destination.rmdir()
    copy_case(scenario, destination)
    _apply_action(destination, action)
    assignment = assign_scenario(destination, max_iterations=max_iterations, gap_tolerance=1e-5)
    panel = pd.read_csv(scenario / "sensor_data.csv")
    if sensor_ids is not None:
        panel = panel.loc[panel.sensor_id.isin(sensor_ids)]
    flows = destination / "reference_flows.csv"
    loss = mean_geh_squared(pd.read_csv(flows), panel)
    return {"loss": loss, "flows": flows, "scenario": destination,
            "converged": assignment["converged"],
            "iterations": assignment["iters"], "relative_gap": assignment["relative_gap"]}


def panel_loss(scenario: Path, action: dict, sensor_ids: list[int], *, max_iterations: int = 100000) -> float:
    return execute_action(scenario, action, sensor_ids=sensor_ids, max_iterations=max_iterations)["loss"]


def score_action(scenario: Path, action: dict, *, max_iterations: int = 100000) -> dict:
    truth = json.loads((Path(scenario) / "ground_truth.json").read_text(encoding="utf-8"))
    none = {"intervention_type": "none"}
    j0 = execute_action(scenario, none, max_iterations=max_iterations)["loss"]
    j_star = execute_action(scenario, reference_action(truth), max_iterations=max_iterations)["loss"]
    result = execute_action(scenario, action, max_iterations=max_iterations)
    return {**result, "J0": j0, "Jstar": j_star,
            "recovery": recovery(j0, result["loss"], j_star)}


def score_values(j0: float, j_star: float, j00: float, j01: float, j10: float, j11: float) -> dict:
    values = {name: recovery(j0, loss, j_star) for name, loss in
              (("R00", j00), ("R01", j01), ("R10", j10), ("R11", j11))}
    r00, r01, r10, r11 = (values[name] for name in ("R00", "R01", "R10", "R11"))
    return {"J0": j0, "Jstar": j_star, "J00": j00, "J01": j01, "J10": j10, "J11": j11,
            **values, "I": r11-r10-r01+r00,
            "target_shapley": 0.5*((r10-r00)+(r11-r01)),
            "update_shapley": 0.5*((r01-r00)+(r11-r10))}


def score_components(
    scenario: Path,
    proposed_action: dict,
    reference: dict,
    *,
    max_iterations: int = 100000,
) -> dict:
    """Four executions vary targets and update from one unchanged fault state."""
    none = {"intervention_type": "none"}
    target_keys = ("target_zones", "target_od_pairs", "target_sensor_ids", "road_class")
    mixed_01 = {**proposed_action, "intervention_type": reference["intervention_type"],
                "intervention_magnitude": reference["intervention_magnitude"]}
    mixed_10 = {**proposed_action, **{key: reference.get(key) for key in target_keys}}
    j0, jstar, j00, j01, j10 = [execute_action(scenario, action, max_iterations=max_iterations)["loss"] for action in
                                  (none, reference, proposed_action, mixed_01, mixed_10)]
    return score_values(j0, jstar, j00, j01, j10, jstar)
