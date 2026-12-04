"""Traffic instances and public entity aliases."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .inject import inject_fault


class AliasMap:
    """Stable bijections for the identifiers shown to a model."""

    def __init__(self, record: dict):
        self.record = record
        self.maps = {kind: {int(k): int(v) for k, v in mapping.items()}
                     for kind, mapping in record["maps"].items()}
        self.inverse = {kind: {v: k for k, v in mapping.items()}
                        for kind, mapping in self.maps.items()}

    @classmethod
    def load(cls, case: Path) -> "AliasMap":
        return cls(json.loads((Path(case) / "aliases.json").read_text(encoding="utf-8")))

    def scalar(self, value: int, kind: str, *, reverse: bool = False) -> int:
        if type(value) not in (int, str) or not str(value).isdigit():
            raise ValueError("Entity identifiers must be integers")
        mapping = self.inverse[kind] if reverse else self.maps[kind]
        try:
            return mapping[int(value)]
        except KeyError as exc:
            raise ValueError("Unknown entity identifier") from exc

    def encode(self, obj, key: str = ""):
        node_keys = {"zone", "zone_id", "node_id", "from_node", "to_node",
                     "from_node_id", "to_node_id", "o_zone_id", "d_zone_id",
                     "origin", "destination"}
        if key in node_keys and obj is not None:
            return self.scalar(obj, "node")
        if key == "sensor_id" and obj is not None:
            return self.scalar(obj, "sensor")
        if key == "link_id" and obj is not None:
            return self.scalar(obj, "link")
        if key == "target_zones":
            return [self.scalar(item, "node") for item in obj or []]
        if key == "target_sensor_ids":
            return [self.scalar(item, "sensor") for item in obj or []]
        if key in {"target_od_pairs", "top_od_pairs"} and isinstance(obj, list):
            return [[self.scalar(pair[0], "node"), self.scalar(pair[1], "node"), *pair[2:]] for pair in obj]
        if isinstance(obj, dict):
            return {k: self.encode(v, k) for k, v in obj.items()
                    if k not in {"provenance", "scenario_dir", "geometry", "x_coord", "y_coord"}}
        if isinstance(obj, list):
            return [self.encode(item) for item in obj]
        if isinstance(obj, str):
            text = obj.replace("SiouxFalls", "Network Q").replace("Sioux Falls", "Network Q")
            text = re.sub(r"\b(\d+)->(\d+)\b",
                          lambda match: f"{self.scalar(match[1], 'node')}->{self.scalar(match[2], 'node')}", text)
            return re.sub(r"\bzone (\d+)\b",
                          lambda match: f"zone {self.scalar(match[1], 'node')}", text)
        return obj

    def decode_action(self, action: dict) -> dict:
        result = dict(action)
        result["target_zones"] = [self.scalar(value, "node", reverse=True) for value in action.get("target_zones") or []]
        result["target_sensor_ids"] = [self.scalar(value, "sensor", reverse=True) for value in action.get("target_sensor_ids") or []]
        result["target_od_pairs"] = [[self.scalar(pair[0], "node", reverse=True),
                                       self.scalar(pair[1], "node", reverse=True)]
                                      for pair in action.get("target_od_pairs") or []]
        return result

    def encode_action(self, action: dict) -> dict:
        result = dict(action)
        result["target_zones"] = [self.scalar(value, "node") for value in action.get("target_zones") or []]
        result["target_sensor_ids"] = [self.scalar(value, "sensor") for value in action.get("target_sensor_ids") or []]
        result["target_od_pairs"] = [[self.scalar(pair[0], "node"), self.scalar(pair[1], "node")]
                                      for pair in action.get("target_od_pairs") or []]
        return result

    def encode_observation(self, tool_name: str, result: dict) -> dict:
        from .prompts import compact_state
        visible = {"tool": tool_name, "result": self.encode(result)}
        return compact_state({"observations": [visible]})["observations"][0]


def expand_origin_action(scenario: Path, action: dict) -> dict:
    """Decode public origin selections and expand every positive OD from them."""
    aliases = AliasMap.load(scenario)
    origins = action.get("target_origins") or []
    decoded = {aliases.scalar(value, "node", reverse=True) for value in origins}
    demand = pd.read_csv(Path(scenario) / "demand.csv")
    pairs = demand.loc[(demand.volume > 0) & demand.o_zone_id.isin(decoded), ["o_zone_id", "d_zone_id"]]
    result = aliases.decode_action({**action, "target_zones": origins,
                                    "target_od_pairs": []})
    result.pop("target_origins", None)
    result["target_od_pairs"] = pairs.astype(int).values.tolist()
    return result


def prepare_traffic_case(
    city: str, fault: str, seed: int, *, out_dir: Path,
    magnitude: float | None = None,
    footprint_mode: str = "contiguous", n_zones: int = 5, n_pairs: int = 10,
    n_links: int = 3, sensor_share: float = 1.0,
) -> Path:
    """Plant one survey fault in a package-local case directory."""
    return inject_fault(
        city, fault, seed, magnitude=magnitude, out_dir=Path(out_dir),
        footprint_mode=footprint_mode, n_zones=n_zones, n_pairs=n_pairs,
        n_links=n_links, sensor_share=sensor_share,
    )
