"""Plant one traffic fault in demand, sensor, or capacity tables."""

from __future__ import annotations

import csv
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import data_dir, scenario_dir
from .schemas import FAULT_CLASSES, GroundTruth, ScenarioMeta

try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)

_DEFAULT_MAGNITUDE = {
    "demand_deficit": 0.6,
    "demand_surplus": 3.0,
    "sensor_bias": 1.5,
    "capacity_cut": 0.5,
    "none": None,
}

_STALE_ASSIGN_FILES = ("reference_flows.csv", "assign_meta.json")

_COORD_PAIR = re.compile(
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)


_POINT_WKT = re.compile(
    r"^\s*POINT\s*\(\s*"
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\)",
    re.I,
)


def _wkt_centroid(wkt: str) -> tuple[float, float] | None:
    """Centroid from POINT (lon lat), or mean of POLYGON / MULTIPOLYGON vertices."""
    if not wkt:
        return None
    point = _POINT_WKT.match(wkt)
    if point:
        return (float(point.group(1)), float(point.group(2)))
    xs: list[float] = []
    ys: list[float] = []
    for ring in re.finditer(r"\(\(([^()]+)\)", wkt):
        for lon_s, lat_s in _COORD_PAIR.findall(ring.group(1)):
            xs.append(float(lon_s))
            ys.append(float(lat_s))
    if not xs:
        pairs = _COORD_PAIR.findall(wkt)
        if not pairs:
            return None
        xs = [float(a) for a, _ in pairs]
        ys = [float(b) for _, b in pairs]
    n = len(xs)
    return (sum(xs) / n, sum(ys) / n)


def _load_zone_centroids(zone_csv: Path) -> dict[int, tuple[float, float]]:
    centroids: dict[int, tuple[float, float]] = {}
    with zone_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw = (row.get("zone_id") or "").strip()
            if not raw:
                continue
            centroid = _wkt_centroid(row.get("geometry") or "")
            if centroid is None:
                continue
            centroids[int(float(raw))] = centroid
    return centroids


def _haversine_km(
    lon1: float, lat1: float, lon2: float, lat2: float
) -> float:
    radius = 6371.0
    latitude1_radians = np.radians(lat1)
    latitude2_radians = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(latitude1_radians) * np.cos(latitude2_radians) * np.sin(dlmb / 2.0) ** 2
    return float(2.0 * radius * np.arcsin(min(1.0, np.sqrt(a))))


def _is_geographic_lonlat(x: float, y: float) -> bool:
    return -180.0 <= float(x) <= 180.0 and -90.0 <= float(y) <= 90.0


def _zone_distance(
    origin: tuple[float, float], other: tuple[float, float]
) -> float:
    """Haversine km for lon/lat; Euclidean for projected TNTP coordinates."""
    if _is_geographic_lonlat(*origin) and _is_geographic_lonlat(*other):
        return _haversine_km(origin[0], origin[1], other[0], other[1])
    dx = float(origin[0]) - float(other[0])
    dy = float(origin[1]) - float(other[1])
    return float((dx * dx + dy * dy) ** 0.5)


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", **kwargs)


def _as_int_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _zone_sensor_counts(data: Path, sensors: pd.DataFrame) -> pd.Series:
    """Nearby-sensor count: zone -> connector nodes -> incident links -> sensors."""
    nodes = _read_csv(
        data / "node.csv",
        usecols=["node_id", "zone_id"],
    )
    nodes["node_id"] = _as_int_series(nodes["node_id"])
    nodes["zone_id"] = _as_int_series(nodes["zone_id"])
    connectors = nodes.dropna(subset=["node_id", "zone_id"]).copy()
    connectors["node_id"] = connectors["node_id"].astype(int)
    connectors["zone_id"] = connectors["zone_id"].astype(int)
    if connectors.empty:
        return pd.Series(dtype=int)

    links = _read_csv(
        data / "link.csv",
        usecols=["from_node_id", "to_node_id"],
    )
    links["from_node_id"] = _as_int_series(links["from_node_id"]).astype(int)
    links["to_node_id"] = _as_int_series(links["to_node_id"]).astype(int)

    connector_nodes = set(connectors["node_id"])
    incident = links[
        links["from_node_id"].isin(connector_nodes)
        | links["to_node_id"].isin(connector_nodes)
    ]
    node_to_zones = (
        connectors.groupby("node_id")["zone_id"].apply(lambda s: set(s.astype(int))).to_dict()
    )

    zone_to_pairs: dict[int, set[tuple[int, int]]] = {}
    for row in incident.itertuples(index=False):
        zones = node_to_zones.get(int(row.from_node_id), set()) | node_to_zones.get(
            int(row.to_node_id), set()
        )
        pair = (int(row.from_node_id), int(row.to_node_id))
        for zone in zones:
            zone_to_pairs.setdefault(zone, set()).add(pair)

    sensor_pairs = set(
        zip(
            _as_int_series(sensors["from_node_id"]).astype(int),
            _as_int_series(sensors["to_node_id"]).astype(int),
        )
    )
    counts = {
        zone: sum(1 for pair in pairs if pair in sensor_pairs)
        for zone, pairs in zone_to_pairs.items()
    }
    return pd.Series(counts, dtype=int)


def _nearest_zones(
    seed: int,
    centroids: dict[int, tuple[float, float]],
    pool: list[int],
    k: int,
) -> list[int]:
    origin = centroids[seed]
    ranked: list[tuple[float, int]] = []
    for zone in pool:
        if zone == seed or zone not in centroids:
            continue
        ranked.append((_zone_distance(origin, centroids[zone]), zone))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [zone for _, zone in ranked[:k]]


def _apply_sensor_bias(
    demand: pd.DataFrame,
    sensors: pd.DataFrame,
    data: Path,
    magnitude: float,
    rng: np.random.Generator | None = None,
    sensor_share: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, GroundTruth, dict]:
    sensors = sensors.copy()
    sensors["from_node_id"] = _as_int_series(sensors["from_node_id"]).astype(int)
    sensors["to_node_id"] = _as_int_series(sensors["to_node_id"]).astype(int)
    sensors["sensor_id"] = _as_int_series(sensors["sensor_id"]).astype(int)
    links = _read_csv(
        data / "link.csv",
        usecols=["from_node_id", "to_node_id", "link_type_name"],
    )
    links["from_node_id"] = _as_int_series(links["from_node_id"]).astype(int)
    links["to_node_id"] = _as_int_series(links["to_node_id"]).astype(int)
    links = links.drop_duplicates(subset=["from_node_id", "to_node_id"], keep="first")
    joined = sensors.merge(links, on=["from_node_id", "to_node_id"], how="left")
    counts = (
        joined["link_type_name"]
        .fillna("unknown")
        .value_counts()
        .sort_index()
        .sort_values(ascending=False)
    )
    road_class = str(counts.index[0])
    mask = joined["link_type_name"].astype(str) == road_class
    class_ids = [int(s) for s in sensors.loc[mask.to_numpy(), "sensor_id"].tolist()]
    n_class = len(class_ids)
    if sensor_share < 1.0:
        n_take = int(round(float(sensor_share) * n_class))
        n_take = min(max(n_take, 0), n_class)
        if n_take <= 0:
            target_ids: list[int] = []
        elif n_take >= n_class:
            target_ids = list(class_ids)
        else:
            if rng is None:
                rng = np.random.default_rng()
            picked = rng.choice(
                np.asarray(class_ids, dtype=int), size=n_take, replace=False
            )
            target_ids = [int(s) for s in picked]
        apply_mask = sensors["sensor_id"].isin(target_ids)
        sensors.loc[apply_mask, "count"] = (
            sensors.loc[apply_mask, "count"] * magnitude
        )
    else:
        sensors.loc[mask.to_numpy(), "count"] = (
            sensors.loc[mask.to_numpy(), "count"] * magnitude
        )
        target_ids = class_ids
    truth = GroundTruth(
        fault_class="sensor_bias",
        target_zones=[],
        target_sensor_ids=target_ids,
        target_od_pairs=[],
        road_class=road_class,
        magnitude=magnitude,
    )
    params = {
        "road_class": road_class,
        "n_sensors": len(target_ids),
        "n_class_sensors": n_class,
        "sensor_share": float(sensor_share),
    }
    return demand, sensors, truth, params


def _apply_demand_footprint(
    demand: pd.DataFrame,
    sensors: pd.DataFrame,
    data: Path,
    rng: np.random.Generator,
    magnitude: float,
    fault_class: str,
    *,
    footprint_mode: str,
    n_zones: int,
    n_pairs: int,
) -> tuple[pd.DataFrame, GroundTruth, dict]:
    """Plant one signed OD multiplier on a footprint, never a footprint class.

    Pair targets are canonical because every geometry can be represented
    precisely as OD entries. ``target_zones`` is retained only as a derived
    display aid. The same selector is used for deficit and surplus.
    """
    if fault_class not in {"demand_deficit", "demand_surplus"}:
        raise ValueError(f"not a signed demand class: {fault_class!r}")
    if magnitude <= 0.0:
        raise ValueError(f"demand magnitude must be > 0; got {magnitude!r}")
    if fault_class == "demand_deficit" and magnitude >= 1.0:
        raise ValueError("demand_deficit requires magnitude < 1")
    if fault_class == "demand_surplus" and magnitude <= 1.0:
        raise ValueError("demand_surplus requires magnitude > 1")

    out = demand.copy()
    out["o_zone_id"] = _as_int_series(out["o_zone_id"]).astype(int)
    out["d_zone_id"] = _as_int_series(out["d_zone_id"]).astype(int)
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
    production = out.groupby("o_zone_id")["volume"].sum().sort_values(ascending=False)
    origins = [int(zone) for zone in production.index]
    if not origins:
        raise ValueError("demand table has no origin zones")

    mode = str(footprint_mode).strip().lower()
    if mode == "fan":
        origin = origins[0]
        chosen = (
            out.loc[out["o_zone_id"] == origin]
            .sort_values(["volume", "d_zone_id"], ascending=[False, True])
            .head(n_pairs)
        )
    elif mode == "contiguous":
        nearby = _zone_sensor_counts(data, sensors)
        eligible = [z for z in origins[:50] if int(nearby.get(z, 0)) >= 1] or origins[:50]
        # The main localization axis stays in the observable core. Production
        # order is deterministic and shared by both demand signs.
        seed_zone = int(eligible[0])
        centroids = _load_zone_centroids(data / "zone_id.csv")
        zone_set = [seed_zone] + _nearest_zones(
            seed_zone, centroids, eligible, max(0, n_zones - 1)
        )
        chosen = out.loc[out["o_zone_id"].isin(zone_set)]
    elif mode == "dispersed":
        # One high-volume pair per independently selected origin. It changes
        # footprint coherence without introducing an unscored noise process.
        take = min(max(1, n_zones), len(origins))
        selected = rng.choice(np.asarray(origins[: max(take * 3, take)], dtype=int), take, replace=False)
        chunks = [
            out.loc[out["o_zone_id"] == int(origin)]
            .sort_values(["volume", "d_zone_id"], ascending=[False, True])
            .head(max(1, n_pairs // take))
            for origin in selected
        ]
        chosen = pd.concat(chunks, ignore_index=True)
    else:
        raise ValueError("footprint_mode must be one of contiguous, fan, dispersed")

    if chosen.empty:
        raise ValueError(f"empty demand footprint for mode={mode!r}")
    pairs = sorted(
        [[int(row.o_zone_id), int(row.d_zone_id)] for row in chosen.itertuples(index=False)]
    )
    pair_set = {(pair[0], pair[1]) for pair in pairs}
    mask = [
        (int(origin), int(dest)) in pair_set
        for origin, dest in zip(out["o_zone_id"], out["d_zone_id"])
    ]
    out.loc[np.asarray(mask, dtype=bool), "volume"] *= float(magnitude)
    target_zones = sorted({pair[0] for pair in pairs})
    truth = GroundTruth(
        fault_class=fault_class,
        target_zones=target_zones,
        target_sensor_ids=[],
        target_od_pairs=pairs,
        road_class=None,
        magnitude=float(magnitude),
    )
    return out, truth, {
        "footprint_mode": mode,
        "n_target_pairs": len(pairs),
        "n_target_origins": len(target_zones),
        "target_origins": target_zones,
    }


def _clear_stale_assign(out: Path) -> None:
    for name in _STALE_ASSIGN_FILES:
        stale = out / name
        if stale.is_file():
            stale.unlink()


def _apply_capacity_cut(
    data: Path,
    out: Path,
    magnitude: float,
    n_links: int,
) -> tuple[GroundTruth, dict]:
    src_links = data / "link.csv"
    src_ref = data / "reference_flows.csv"
    src_sensors = data / "sensor_data.csv"
    if not src_links.is_file():
        raise FileNotFoundError(f"city link.csv missing: {src_links}")
    if not src_ref.is_file():
        raise FileNotFoundError(f"city reference_flows.csv missing: {src_ref}")
    dst_links = out / "link.csv"
    shutil.copy2(src_links, dst_links)

    flows = _read_csv(src_ref)
    flows["from_node_id"] = _as_int_series(flows["from_node_id"]).astype(int)
    flows["to_node_id"] = _as_int_series(flows["to_node_id"]).astype(int)
    flows["flow"] = pd.to_numeric(flows["flow"], errors="coerce").fillna(0.0)
    picked = flows.sort_values(
        ["flow", "from_node_id", "to_node_id"],
        ascending=[False, True, True],
    ).head(int(n_links))
    cut_pairs = {
        (int(row.from_node_id), int(row.to_node_id))
        for row in picked.itertuples(index=False)
    }

    links = _read_csv(dst_links)
    links["from_node_id"] = _as_int_series(links["from_node_id"]).astype(int)
    links["to_node_id"] = _as_int_series(links["to_node_id"]).astype(int)
    links["capacity"] = pd.to_numeric(links["capacity"], errors="coerce")
    mask = [
        (int(a), int(b)) in cut_pairs
        for a, b in zip(links["from_node_id"], links["to_node_id"])
    ]
    links.loc[mask, "capacity"] = links.loc[mask, "capacity"] * float(magnitude)
    links.to_csv(dst_links, index=False, encoding="utf-8")

    sensors = _read_csv(src_sensors)
    sensors["sensor_id"] = _as_int_series(sensors["sensor_id"]).astype(int)
    sensors["from_node_id"] = _as_int_series(sensors["from_node_id"]).astype(int)
    sensors["to_node_id"] = _as_int_series(sensors["to_node_id"]).astype(int)
    target_ids: list[int] = []
    for row in sensors.itertuples(index=False):
        if (int(row.from_node_id), int(row.to_node_id)) in cut_pairs:
            target_ids.append(int(row.sensor_id))
    target_ids.sort()
    truth = GroundTruth(
        fault_class="capacity_cut",
        target_zones=[],
        target_sensor_ids=target_ids,
        target_od_pairs=[],
        road_class=None,
        magnitude=magnitude,
    )
    params = {
        "n_links": int(n_links),
        "cut_pairs": [[a, b] for a, b in sorted(cut_pairs)],
        "n_cut": len(cut_pairs),
    }
    return truth, params


def _truth_extra(truth: GroundTruth, params: dict) -> str:
    fault = truth.fault_class
    if fault in {"demand_deficit", "demand_surplus"}:
        return (
            f" mode={params.get('footprint_mode')}"
            f" n_pairs={params.get('n_target_pairs', params.get('n_pairs'))}"
            f" n_origins={params.get('n_target_origins')}"
        )
    if fault == "sensor_bias":
        return f" class={truth.road_class} n_sensors={len(truth.target_sensor_ids)}"
    if fault == "capacity_cut":
        return f" n_links={params.get('n_links')} sensors={truth.target_sensor_ids}"
    return ""


def inject_fault(
    city: str,
    fault_class: str,
    seed: int,
    magnitude: float | None = None,
    out_root: Path | None = None,
    sensor_share: float = 1.0,
    n_zones: int = 5,
    n_pairs: int = 10,
    n_links: int = 3,
    footprint_mode: str = "contiguous",
    out_dir: Path | None = None,
) -> Path:
    if fault_class not in FAULT_CLASSES:
        raise ValueError(f"Unknown fault class: {fault_class!r}")
    sensor_share_f = float(sensor_share)
    if not (0.0 < sensor_share_f <= 1.0):
        raise ValueError(
            f"sensor_share must satisfy 0 < sensor_share <= 1; got {sensor_share!r}"
        )
    n_zones_i = int(n_zones)
    if n_zones_i < 1:
        raise ValueError(f"n_zones must be >= 1; got {n_zones!r}")
    n_pairs_i = int(n_pairs)
    if n_pairs_i < 1:
        raise ValueError(f"n_pairs must be >= 1; got {n_pairs!r}")
    n_links_i = int(n_links)
    if n_links_i < 1:
        raise ValueError(f"n_links must be >= 1; got {n_links!r}")

    data = data_dir(city)
    if out_dir is not None:
        out = Path(out_dir)
    elif out_root is None:
        out = scenario_dir(city, fault_class, seed)
    else:
        out = Path(out_root) / f"{city.lower()}_{fault_class}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)

    src_demand = data / "demand.csv"
    src_sensors = data / "sensor_data.csv"
    dst_demand = out / "demand.csv"
    dst_sensors = out / "sensor_data.csv"
    shutil.copy2(src_demand, dst_demand)
    shutil.copy2(src_sensors, dst_sensors)

    rng = np.random.default_rng(seed)
    demand = _read_csv(dst_demand)
    sensors = _read_csv(dst_sensors)
    mag = _DEFAULT_MAGNITUDE[fault_class] if magnitude is None else float(magnitude)
    params: dict = {}
    if fault_class in {"demand_deficit", "demand_surplus"}:
        demand, truth, params = _apply_demand_footprint(
            demand, sensors, data, rng, float(mag), fault_class,
            footprint_mode=footprint_mode, n_zones=n_zones_i, n_pairs=n_pairs_i,
        )
    elif fault_class == "sensor_bias":
        demand, sensors, truth, params = _apply_sensor_bias(
            demand, sensors, data, float(mag), rng=rng, sensor_share=sensor_share_f,
        )
    elif fault_class == "capacity_cut":
        truth, params = _apply_capacity_cut(data, out, float(mag), n_links_i)
    else:
        truth = GroundTruth("none", [], [], [], None, None)

    demand.to_csv(dst_demand, index=False, encoding="utf-8")
    sensors.to_csv(dst_sensors, index=False, encoding="utf-8")

    shared = {
        "sensor_share": sensor_share_f,
        "n_zones": n_zones_i,
        "n_pairs": n_pairs_i,
        "n_links": n_links_i,
        "footprint_mode": str(footprint_mode),
    }
    params = {**params, "magnitude": mag, **shared}

    meta = ScenarioMeta(
        city=city,
        fault_class=fault_class,
        seed=int(seed),
        magnitude=truth.magnitude,
        params=params,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    meta.save(out / "meta.json")
    truth.save(out / "ground_truth.json")

    if fault_class in {"demand_deficit", "demand_surplus", "capacity_cut"}:
        from .assign import assign_scenario

        assign_scenario(out)
    else:
        _clear_stale_assign(out)

    extra = _truth_extra(truth, params)
    print(
        f"injected {fault_class} city={city} seed={seed} "
        f"magnitude={meta.magnitude}{extra} -> {out}"
    )
    return out
