"""Scenario records and the single executable action schema."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


FAULT_CLASSES = ("demand_deficit", "demand_surplus", "sensor_bias", "capacity_cut", "none")
INTERVENTION_TYPES = ("scale_od", "downweight_sensors", "restore_capacity", "escalate", "none")
MAG_LO, MAG_HI = 0.2, 8.0


def _save(path: Path, value: dict) -> None:
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load(path: Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


@dataclass
class ScenarioMeta:
    city: str
    fault_class: str
    seed: int
    magnitude: float | None
    params: dict
    created_utc: str

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        _save(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "ScenarioMeta":
        data = _load(path)
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})


@dataclass
class GroundTruth:
    fault_class: str
    target_zones: list[int]
    target_sensor_ids: list[int]
    target_od_pairs: list[list[int]]
    road_class: str | None
    magnitude: float | None

    def to_dict(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def save(self, path: Path) -> None:
        _save(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "GroundTruth":
        data = _load(path)
        return cls(**{name: data.get(name) for name in cls.__dataclass_fields__})


@dataclass
class Attribution:
    fault_class: str
    target_zones: list[int]
    target_sensor_ids: list[int]
    target_od_pairs: list[list[int]]
    road_class: str | None
    confidence: float
    rationale: str
    intervention_type: str
    intervention_magnitude: float

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        _save(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "Attribution":
        return validate_attribution(_load(path))


def validate_attribution(data: dict) -> Attribution:
    if not isinstance(data, dict) or set(data) - set(Attribution.__dataclass_fields__):
        raise ValueError("Attribution contains unknown fields")
    fault = data.get("fault_class")
    operation = data.get("intervention_type")
    if fault not in FAULT_CLASSES or operation not in INTERVENTION_TYPES:
        raise ValueError("Unknown fault class or operation")
    confidence = data.get("confidence", 0.0)
    if isinstance(confidence, str):
        confidence = {"low": 0.25, "medium": 0.5, "high": 0.75}.get(confidence.strip().lower(), confidence)
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be a finite number in [0, 1]")
    magnitude = data.get("intervention_magnitude", 1.0)
    if magnitude is None and operation in {"none", "escalate", "downweight_sensors"}:
        magnitude = 1.0
    if type(magnitude) not in (int, float) or not math.isfinite(magnitude) or not MAG_LO <= magnitude <= MAG_HI:
        raise ValueError("Update multiplier must be a finite number in [0.2, 8]")
    for name in ("target_zones", "target_sensor_ids"):
        value = data.get(name)
        if value is None:
            value = []
        if not isinstance(value, list) or any(type(item) is not int for item in value):
            raise ValueError(f"{name} must be a list of integer identifiers")
    pairs = data.get("target_od_pairs")
    if pairs is None:
        pairs = []
    if not isinstance(pairs, list) or any(
        not isinstance(pair, list) or len(pair) != 2 or any(type(item) is not int for item in pair)
        for pair in pairs
    ):
        raise ValueError("target_od_pairs must contain integer [origin, destination] pairs")
    road_class = data.get("road_class")
    if road_class is not None and not isinstance(road_class, str):
        raise ValueError("road_class must be a string or null")
    return Attribution(
        fault_class=fault,
        target_zones=list(data.get("target_zones") or []),
        target_sensor_ids=list(data.get("target_sensor_ids") or []),
        target_od_pairs=[list(pair) for pair in data.get("target_od_pairs") or []],
        road_class=data.get("road_class"),
        confidence=float(confidence),
        rationale=str(data.get("rationale") or ""),
        intervention_type=operation,
        intervention_magnitude=float(magnitude),
    )
