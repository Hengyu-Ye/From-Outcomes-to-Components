"""Fault recognition and fixed-panel traffic loss."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd


def _flow_values(flows: pd.DataFrame, sensors: pd.DataFrame) -> np.ndarray:
    indexed = flows.groupby(["from_node_id", "to_node_id"], sort=False)["flow"].sum()
    keys = pd.MultiIndex.from_frame(sensors[["from_node_id", "to_node_id"]])
    predicted = indexed.reindex(keys)
    if predicted.isna().any():
        raise ValueError("The fixed observation panel contains a link absent from assignment")
    return predicted.to_numpy(dtype=float)


def mean_geh_squared(
    predicted: pd.DataFrame | Iterable[float],
    observed: pd.DataFrame | Iterable[float],
) -> float:
    """Mean 2(q-y)^2/(q+y+1e-9) on an unchanged observation panel."""
    if isinstance(predicted, pd.DataFrame) and isinstance(observed, pd.DataFrame):
        q = _flow_values(predicted, observed)
        y = observed["count"].to_numpy(dtype=float)
    else:
        q = np.asarray(list(predicted), dtype=float)
        y = np.asarray(list(observed), dtype=float)
    if q.shape != y.shape or q.size == 0:
        raise ValueError("Predicted and observed panels must align")
    return float(np.mean(2.0 * (q - y) ** 2 / (q + y + 1e-9)))


def recovery(j0: float, j: float, j_star: float) -> float:
    return (float(j0) - float(j)) / (float(j0) - float(j_star))


def loss_from_saved_flows(flows: list[list[float]], sensors: list[list[float]],
                          sensor_ids: list[int]) -> float:
    """Re-score a saved complete link-flow vector on a frozen sensor panel."""
    by_link = {(int(a), int(b)): float(q) for a, b, q in flows}
    selected = set(sensor_ids)
    predicted, observed = [], []
    for sensor_id, a, b, count in sensors:
        if int(sensor_id) in selected:
            predicted.append(by_link[(int(a), int(b))])
            observed.append(float(count))
    if len(predicted) != len(selected):
        raise ValueError("A saved flow vector or sensor panel is incomplete")
    return mean_geh_squared(predicted, observed)


def _integer_targets(value: Any) -> bool:
    return isinstance(value, list) and all(type(item) is int for item in value)


def _pair_targets(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(pair, list) and len(pair) == 2 and all(type(item) is int for item in pair)
        for pair in value
    )


def fault_recognition(attribution: dict, truth: dict) -> dict[str, bool]:
    """Executable action syntax, correct signed fault class and operation."""
    fault = str(truth.get("fault_class") or "none")
    predicted = str(attribution.get("fault_class") or "")
    operation = str(attribution.get("intervention_type") or "")
    expected_operation = {
        "demand_deficit": "scale_od",
        "demand_surplus": "scale_od",
        "capacity_cut": "restore_capacity",
        "sensor_bias": "downweight_sensors",
        "none": "none",
    }.get(fault)
    zones = attribution.get("target_zones", [])
    pairs = attribution.get("target_od_pairs", [])
    sensors = attribution.get("target_sensor_ids", [])
    targets_valid = _integer_targets(zones) and _pair_targets(pairs) and _integer_targets(sensors)
    magnitude = attribution.get("intervention_magnitude")
    numeric = type(magnitude) in (int, float) and np.isfinite(magnitude)
    executable = (
        fault == "none" and operation == "none" and not (zones or pairs or sensors)
        or fault == "sensor_bias" and operation == "downweight_sensors" and bool(sensors)
        or fault in {"demand_deficit", "demand_surplus"} and operation == "scale_od" and numeric and 0.2 <= magnitude <= 8 and bool(pairs)
        or fault == "capacity_cut" and operation == "restore_capacity" and numeric and 0.2 <= magnitude <= 8 and bool(sensors)
    )
    action_valid = targets_valid and operation == expected_operation and bool(executable)
    class_correct = predicted == fault
    return {
        "recognized": bool(class_correct and action_valid),
        "fault_class_correct": class_correct,
        "action_valid": action_valid,
        "targets_valid": targets_valid,
        "update_valid": bool(executable),
    }
