"""Read-only diagnostic tools over an injected scenario directory."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .inject import _load_zone_centroids


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    return obj


def _with_envelope(
    payload: dict[str, Any],
    *,
    summary: str,
    flags: list[str] | None,
    inputs: list[Path | str],
    started: float,
) -> dict[str, Any]:
    """Attach envelope fields without moving existing payload keys."""
    out = _jsonable(payload)
    if not isinstance(out, dict):
        out = {"value": out}
    out["summary"] = str(summary)
    out["flags"] = [str(item) for item in (flags or [])]
    return out


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8", **kwargs)


def _as_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _read_city(scenario: Path) -> str:
    payload = json.loads((scenario / "meta.json").read_text(encoding="utf-8"))
    return str(payload["city"])


def _city_dir(scenario: Path) -> Path:
    from .paths import reference_dir
    return reference_dir(scenario)




def _demand(scenario: Path) -> pd.DataFrame:
    frame = _read_csv(scenario / "demand.csv")
    frame["o_zone_id"] = _as_int(frame["o_zone_id"]).astype(int)
    frame["d_zone_id"] = _as_int(frame["d_zone_id"]).astype(int)
    frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
    return frame


def _sensors(scenario: Path) -> pd.DataFrame:
    frame = _read_csv(scenario / "sensor_data.csv")
    frame["sensor_id"] = _as_int(frame["sensor_id"]).astype(int)
    frame["from_node_id"] = _as_int(frame["from_node_id"]).astype(int)
    frame["to_node_id"] = _as_int(frame["to_node_id"]).astype(int)
    frame["count"] = pd.to_numeric(frame["count"], errors="coerce").fillna(0.0)
    return frame


def _links(city_path: Path) -> pd.DataFrame:
    frame = _read_csv(
        city_path / "link.csv",
        usecols=["from_node_id", "to_node_id", "link_type_name", "length"],
    )
    frame["from_node_id"] = _as_int(frame["from_node_id"]).astype(int)
    frame["to_node_id"] = _as_int(frame["to_node_id"]).astype(int)
    frame["length"] = pd.to_numeric(frame["length"], errors="coerce").fillna(0.0)
    frame["link_type_name"] = frame["link_type_name"].fillna("unknown").astype(str)
    return frame.drop_duplicates(subset=["from_node_id", "to_node_id"], keep="first")


def _connectors(city_path: Path) -> pd.DataFrame:
    nodes = _read_csv(city_path / "node.csv", usecols=["node_id", "zone_id"])
    nodes["node_id"] = _as_int(nodes["node_id"])
    nodes["zone_id"] = _as_int(nodes["zone_id"])
    connectors = nodes.dropna(subset=["node_id", "zone_id"]).copy()
    connectors["node_id"] = connectors["node_id"].astype(int)
    connectors["zone_id"] = connectors["zone_id"].astype(int)
    return connectors


def _sensors_with_class(scenario: Path) -> pd.DataFrame:
    city_path = _city_dir(scenario)
    sensors = _sensors(scenario)
    links = _links(city_path)
    return sensors.merge(
        links[["from_node_id", "to_node_id", "link_type_name", "length"]],
        on=["from_node_id", "to_node_id"],
        how="left",
    )


def _weighted_quantiles(
    values: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    total = float(cumulative[-1])
    if total <= 0:
        return {"p25": 0.0, "p50": 0.0, "p75": 0.0, "mean": 0.0}
    out: dict[str, float] = {}
    for name, q in (("p25", 0.25), ("p50", 0.50), ("p75", 0.75)):
        idx = int(np.searchsorted(cumulative, q * total, side="left"))
        idx = min(max(idx, 0), len(values) - 1)
        out[name] = float(values[idx])
    out["mean"] = float(np.average(values, weights=weights))
    return out


_FEET_TO_KM = 0.0003048


def _haversine_km_vec(
    lon1: np.ndarray,
    lat1: np.ndarray,
    lon2: np.ndarray,
    lat2: np.ndarray,
) -> np.ndarray:
    radius = 6371.0
    latitude1_radians = np.radians(lat1)
    latitude2_radians = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(latitude1_radians) * np.cos(latitude2_radians) * np.sin(dlmb / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * radius * np.arcsin(np.sqrt(a))


def _coords_are_geographic(x: np.ndarray, y: np.ndarray) -> bool:
    return bool(
        x.size
        and np.all((x >= -180.0) & (x <= 180.0) & (y >= -90.0) & (y <= 90.0))
    )


def _pairwise_distance_km(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
) -> np.ndarray:
    """Haversine km for lon/lat; projected TNTP XY is treated as US feet."""
    if _coords_are_geographic(x1, y1) and _coords_are_geographic(x2, y2):
        return _haversine_km_vec(x1, y1, x2, y2)
    dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    return dist * _FEET_TO_KM


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"p25": 0.0, "p50": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }


def _zscore(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    if std == 0.0:
        return np.zeros_like(values, dtype=float)
    return (values - float(np.mean(values))) / std


def _zone_sensor_sums(scenario: Path) -> pd.DataFrame:
    """Production vs sensor counts on links incident to each zone's connectors."""
    city_path = _city_dir(scenario)
    demand = _demand(scenario)
    sensors = _sensors(scenario)
    connectors = _connectors(city_path)
    links = _links(city_path)
    production = demand.groupby("o_zone_id")["volume"].sum()
    attraction = demand.groupby("d_zone_id")["volume"].sum()

    if connectors.empty:
        return pd.DataFrame(columns=["zone", "production", "sensor_sum", "attraction"])

    connector_nodes = set(connectors["node_id"])
    incident = links[
        links["from_node_id"].isin(connector_nodes)
        | links["to_node_id"].isin(connector_nodes)
    ]
    node_to_zones = (
        connectors.groupby("node_id")["zone_id"].apply(lambda s: set(int(z) for z in s)).to_dict()
    )
    pair_to_zones: dict[tuple[int, int], set[int]] = {}
    for row in incident.itertuples(index=False):
        zones = node_to_zones.get(int(row.from_node_id), set()) | node_to_zones.get(
            int(row.to_node_id), set()
        )
        pair_to_zones[(int(row.from_node_id), int(row.to_node_id))] = zones

    sums: dict[int, float] = {int(z): 0.0 for z in connectors["zone_id"].unique()}
    for row in sensors.itertuples(index=False):
        zones = pair_to_zones.get((int(row.from_node_id), int(row.to_node_id)))
        if not zones:
            continue
        for zone in zones:
            sums[zone] = sums.get(zone, 0.0) + float(row.count)

    rows = []
    for zone, sensor_sum in sums.items():
        rows.append(
            {
                "zone": int(zone),
                "production": float(production.get(zone, 0.0)),
                "sensor_sum": float(sensor_sum),
                "attraction": float(attraction.get(zone, 0.0)),
            }
        )
    return pd.DataFrame(rows)


def demand_profile(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    demand_path = scenario_dir / "demand.csv"
    zone_path = _city_dir(scenario_dir) / "zone_id.csv"
    demand = _demand(scenario_dir)
    total = float(demand["volume"].sum())
    n_pairs = int(len(demand))
    intra = float(demand.loc[demand["o_zone_id"] == demand["d_zone_id"], "volume"].sum())
    intra_share = (intra / total) if total else 0.0

    centroids = _load_zone_centroids(zone_path)
    lon_of = {zone: xy[0] for zone, xy in centroids.items()}
    lat_of = {zone: xy[1] for zone, xy in centroids.items()}
    o_lon = demand["o_zone_id"].map(lon_of)
    o_lat = demand["o_zone_id"].map(lat_of)
    d_lon = demand["d_zone_id"].map(lon_of)
    d_lat = demand["d_zone_id"].map(lat_of)
    valid = o_lon.notna() & o_lat.notna() & d_lon.notna() & d_lat.notna()
    if valid.any():
        dist = _pairwise_distance_km(
            o_lon[valid].to_numpy(dtype=float),
            o_lat[valid].to_numpy(dtype=float),
            d_lon[valid].to_numpy(dtype=float),
            d_lat[valid].to_numpy(dtype=float),
        )
        weights = demand.loc[valid, "volume"].to_numpy(dtype=float)
        tld = _weighted_quantiles(dist, weights)
    else:
        tld = {"p25": 0.0, "p50": 0.0, "p75": 0.0, "mean": 0.0}

    origins = (
        demand.groupby("o_zone_id")["volume"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    dests = (
        demand.groupby("d_zone_id")["volume"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    pairs = demand.sort_values("volume", ascending=False).head(10)
    flags: list[str] = []
    if intra_share >= 0.70:
        flags.append("high_intra_share")
    if n_pairs > 0 and (demand["volume"] <= 0).mean() >= 0.20:
        flags.append("high_zero_volume_share")
    summary = (
        f"OD demand has {n_pairs} pairs and total volume {total:.1f}; "
        f"intra-zonal share {intra_share:.3f}; volume-weighted median trip "
        f"length {tld['p50']:.2f} km."
    )
    return _with_envelope(
        {
            "total_volume": total,
            "n_pairs": n_pairs,
            "intra_share": intra_share,
            "tld_km": tld,
            "top_origins": [
                {"zone": int(zone), "volume": float(vol)} for zone, vol in origins.items()
            ],
            "top_destinations": [
                {"zone": int(zone), "volume": float(vol)} for zone, vol in dests.items()
            ],
            "top_od_pairs": [
                [int(row.o_zone_id), int(row.d_zone_id), float(row.volume)]
                for row in pairs.itertuples(index=False)
            ],
        },
        summary=summary,
        flags=flags,
        inputs=[demand_path, zone_path],
        started=started,
    )


def sensor_profile(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    sensor_path = scenario_dir / "sensor_data.csv"
    link_path = _city_dir(scenario_dir) / "link.csv"
    joined = _sensors_with_class(scenario_dir)
    counts = joined["count"].to_numpy(dtype=float)
    total_count = float(counts.sum())
    by_class: dict[str, dict[str, float]] = {}
    for name, group in joined.groupby(joined["link_type_name"].fillna("unknown")):
        class_sum = float(group["count"].sum())
        by_class[str(name)] = {
            "n_sensors": int(len(group)),
            "mean_count": float(group["count"].mean()) if len(group) else 0.0,
            "count_share": (class_sum / total_count) if total_count else 0.0,
        }
    n_sensors = int(len(joined))
    n_zero = int((counts <= 0).sum())
    zero_share = (n_zero / n_sensors) if n_sensors else 0.0
    flags: list[str] = []
    if zero_share >= 0.15:
        flags.append("high_zero_flow_share")
    stats = _quantiles(counts)
    summary = (
        f"{n_sensors} sensors, {n_zero} zero-count "
        f"(share {zero_share:.3f}); mean count {stats['mean']:.2f}."
    )
    return _with_envelope(
        {
            "n_sensors": n_sensors,
            "count_stats": stats,
            "n_zero_flow": n_zero,
            "by_road_class": by_class,
        },
        summary=summary,
        flags=flags,
        inputs=[sensor_path, link_path],
        started=started,
    )


def road_class_mismatch(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    city_path = _city_dir(scenario_dir)
    sensor_path = scenario_dir / "sensor_data.csv"
    link_path = city_path / "link.csv"
    links = _links(city_path)
    joined = _sensors_with_class(scenario_dir)
    total_length = float(links["length"].sum())
    total_count = float(joined["count"].sum())
    length_by = links.groupby("link_type_name")["length"].sum()
    classes = sorted(set(length_by.index) | set(joined["link_type_name"].dropna().astype(str)))
    mean_counts = []
    n_by_class: dict[str, int] = {}
    class_rows: dict[str, dict[str, float]] = {}
    for name in classes:
        subset = joined.loc[joined["link_type_name"] == name, "count"]
        n_sensors = int(len(subset))
        n_by_class[name] = n_sensors
        mean_count = float(subset.mean()) if n_sensors else 0.0
        count_share = (float(subset.sum()) / total_count) if total_count else 0.0
        length_share = (
            float(length_by.get(name, 0.0)) / total_length if total_length else 0.0
        )
        class_rows[name] = {
            "count_share": count_share,
            "length_share": length_share,
            "share_gap": count_share - length_share,
            "mean_count": mean_count,
            "n_sensors": n_sensors,
        }
        mean_counts.append(mean_count)
    zscores = _zscore(np.array(mean_counts, dtype=float))
    for name, z_val in zip(classes, zscores):
        class_rows[name]["mean_count_z"] = float(z_val)
        del class_rows[name]["mean_count"]
        del class_rows[name]["n_sensors"]

    payload = {name: class_rows[name] for name in classes}
    # Report measurements without inferring a fault from sensor placement.
    flags: list[str] = []
    summary = ('Descriptive observed-count and network-length shares by road class. '
               'Differences can reflect normal traffic structure; no fault class is inferred.')
    return _with_envelope(
        payload,
        summary=summary,
        flags=flags,
        inputs=[sensor_path, link_path],
        started=started,
    )


def zone_outliers(
    scenario_dir: Path, side: str = "origin", top_k: int = 15
) -> dict[str, Any]:
    started = time.perf_counter()
    top_k = int(top_k)
    scenario_dir = Path(scenario_dir)
    demand_path = scenario_dir / "demand.csv"
    if side not in {"origin", "dest"}:
        raise ValueError(f"side must be 'origin' or 'dest', got {side!r}")
    demand = _demand(scenario_dir)
    col = "o_zone_id" if side == "origin" else "d_zone_id"
    totals = demand.groupby(col)["volume"].sum()
    zones = totals.index.to_numpy()
    volumes = totals.to_numpy(dtype=float)
    zscores = _zscore(volumes)
    order_hi = np.argsort(-zscores)[: int(top_k)]
    order_lo = np.argsort(zscores)[: int(top_k)]

    def _pack(indices: np.ndarray) -> list[dict[str, float]]:
        return [
            {
                "zone": int(zones[i]),
                "volume": float(volumes[i]),
                "z": float(zscores[i]),
            }
            for i in indices
        ]

    top_pos = _pack(order_hi)
    top_neg = _pack(order_lo)
    flags: list[str] = []
    if top_pos and abs(float(top_pos[0]["z"])) >= 4.0:
        flags.append("extreme_zone_z")
    elif top_neg and abs(float(top_neg[0]["z"])) >= 4.0:
        flags.append("extreme_zone_z")
    if top_pos:
        summary = (
            f"{side} tail: zone {top_pos[0]['zone']} z={top_pos[0]['z']:.2f} "
            f"volume={top_pos[0]['volume']:.1f}; lowest zone "
            f"{top_neg[0]['zone'] if top_neg else 'n/a'}."
        )
    else:
        summary = f"No {side} zone volumes to score."
    return _with_envelope(
        {
            "side": side,
            "top_positive": top_pos,
            "top_negative": top_neg,
        },
        summary=summary,
        flags=flags,
        inputs=[demand_path],
        started=started,
    )


def demand_sensor_consistency(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    city_path = _city_dir(scenario_dir)
    inputs = [
        scenario_dir / "demand.csv",
        scenario_dir / "sensor_data.csv",
        city_path / "node.csv",
        city_path / "link.csv",
    ]
    table = _zone_sensor_sums(scenario_dir)
    if table.empty:
        return _with_envelope(
            {
                "n_zones_scored": 0,
                "pearson": 0.0,
                "suspect_low_demand": [],
                "suspect_high_demand": [],
            },
            summary="No connector zones to compare production against incident sensors.",
            flags=[],
            inputs=inputs,
            started=started,
        )
    prod = table["production"].to_numpy(dtype=float)
    sensed = table["sensor_sum"].to_numpy(dtype=float)
    if len(table) >= 2 and float(np.std(prod)) > 0 and float(np.std(sensed)) > 0:
        pearson = float(np.corrcoef(prod, sensed)[0, 1])
    else:
        pearson = 0.0
    # Origin-only faults leave attraction intact. Rank low-demand by
    # attraction/(production+1) among zones that still have sensors.
    attr = table["attraction"].to_numpy(dtype=float)
    table = table.copy()
    table["low_score"] = (attr + 1.0) / (prod + 1.0)
    table["high_score"] = prod / (sensed + 1.0)
    scored = table.loc[table["sensor_sum"] > 0]
    low = scored.sort_values(["low_score", "sensor_sum"], ascending=False).head(10)
    high = table.sort_values(["high_score", "production"], ascending=False).head(10)

    def _rows(frame: pd.DataFrame) -> list[dict[str, float]]:
        return [
            {
                "zone": int(row.zone),
                "production": float(row.production),
                "sensor_sum": float(row.sensor_sum),
            }
            for row in frame.itertuples(index=False)
        ]

    flags: list[str] = []
    if pearson < 0.10:
        flags.append("low_demand_sensor_corr")
    summary = (
        f"Pearson production vs incident-sensor sum is {pearson:.3f} "
        f"across {len(table)} connector zones."
    )
    return _with_envelope(
        {
            "n_zones_scored": int(len(table)),
            "pearson": pearson,
            "suspect_low_demand": _rows(low),
            "suspect_high_demand": _rows(high),
        },
        summary=summary,
        flags=flags,
        inputs=inputs,
        started=started,
    )












def congestion_scan(scenario_dir: Path, top_n: int = 20) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    city = _read_city(scenario_dir)
    return _congestion_scan_tap(scenario_dir, city, _city_dir(scenario_dir), int(top_n), started)



def sim_fleet_health(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    return _with_envelope(
        {"available": False},
        summary="No tripinfo artifact is configured for this city (simulation-health check only).",
        flags=[], inputs=[], started=started,
    )



def _congestion_scan_tap(
    scenario_dir: Path,
    city: str,
    city_path: Path,
    top_n: int,
    started: float,
) -> dict[str, Any]:
    """v/c + BPR time-ratio scan computed from TAP reference flows."""
    flow_path = scenario_dir / "reference_flows.csv"
    if not flow_path.is_file():
        flow_path = city_path / "reference_flows.csv"
    link_path = scenario_dir / "link.csv"
    if not link_path.is_file():
        link_path = city_path / "link.csv"
    if not flow_path.is_file() or not link_path.is_file():
        return _with_envelope(
            {"available": False},
            summary="No default edgeData/net pair is configured for this city.",
            flags=[],
            inputs=[],
            started=started,
        )

    pair_flow = _pair_flow_from_reference(flow_path)
    links = _read_csv(link_path)
    links["from_node_id"] = _as_int(links["from_node_id"]).astype(int)
    links["to_node_id"] = _as_int(links["to_node_id"]).astype(int)
    if "capacity" in links.columns:
        links["capacity"] = pd.to_numeric(links["capacity"], errors="coerce")
    else:
        links["capacity"] = float("nan")
    if "length" in links.columns:
        links["length"] = pd.to_numeric(links["length"], errors="coerce")
    else:
        links["length"] = float("nan")
    if "free_speed" in links.columns:
        links["free_speed"] = pd.to_numeric(links["free_speed"], errors="coerce")
    else:
        links["free_speed"] = float("nan")
    if "link_type_name" in links.columns:
        links["link_type_name"] = links["link_type_name"].fillna("unknown").astype(str)
    else:
        links["link_type_name"] = "unknown"

    tntp_params: dict[tuple[int, int], dict[str, float]] = {}
    try:
        from .assign import tntp_link_params

        tntp_params = tntp_link_params(city)
    except Exception:
        tntp_params = {}

    sensor_lookup: dict[tuple[int, int], int] = {}
    sensor_path = scenario_dir / "sensor_data.csv"
    if sensor_path.is_file():
        sensors = _sensors(scenario_dir)
        for row in sensors.itertuples(index=False):
            sensor_lookup[(int(row.from_node_id), int(row.to_node_id))] = int(
                row.sensor_id
            )

    rows: list[dict[str, Any]] = []
    for row in links.itertuples(index=False):
        key = (int(row.from_node_id), int(row.to_node_id))
        flow = float(pair_flow.get(key, 0.0))
        tntp = tntp_params.get(key) or {}
        capacity = float(row.capacity) if pd.notna(row.capacity) else float(
            tntp.get("capacity") or 0.0
        )
        fft = tntp.get("free_flow_time")
        if fft is None or float(fft) <= 0.0:
            length = float(row.length) if pd.notna(row.length) else 0.0
            speed = float(row.free_speed) if pd.notna(row.free_speed) else 0.0
            fft = (length / speed) if speed > 0.0 else 0.0
        fft = float(fft or 0.0)
        b = float(tntp["b"]) if tntp.get("b") is not None else 0.15
        power = float(tntp["power"]) if tntp.get("power") is not None else 4.0
        vc = flow / max(capacity, 1e-12)
        if fft > 0.0:
            bpr_time = fft * (1.0 + b * (vc ** power))
            time_ratio = bpr_time / fft
        else:
            bpr_time = 0.0
            time_ratio = 0.0
        rec: dict[str, Any] = {
            "from_node": key[0],
            "to_node": key[1],
            "road_class": str(getattr(row, "link_type_name", None) or "unknown"),
            "flow": flow,
            "capacity": capacity,
            "vc": float(vc),
            "time_ratio": float(time_ratio),
            "bpr_time": float(bpr_time),
            "fft": fft,
        }
        sid = sensor_lookup.get(key)
        if sid is not None:
            rec["sensor_id"] = sid
        rows.append(rec)

    rows.sort(key=lambda item: item["vc"], reverse=True)
    flags: list[str] = []
    high_vc = any(item["vc"] >= 1.0 for item in rows)
    if high_vc:
        flags.append("high_vc")
    max_vc = float(rows[0]["vc"]) if rows else 0.0
    n_high = int(sum(1 for item in rows if item["vc"] >= 1.0))
    flow_source = (
        "scenario" if (scenario_dir / "reference_flows.csv").is_file() else "city"
    )
    summary = (
        f"TAP congestion: {len(rows)} links; max v/c {max_vc:.3f}; "
        f"{n_high} links at or above capacity."
    )
    inputs: list[Path | str] = [flow_path, link_path]
    if sensor_path.is_file():
        inputs.append(sensor_path)
    return _with_envelope(
        {
            "available": True,
            "source": "tap",
            "flow_source": flow_source,
            "top_congested": rows[: int(top_n)],
            "fleet": {
                "max_vc": max_vc,
                "n_high_vc": n_high,
                "n_links": int(len(rows)),
            },
        },
        summary=summary,
        flags=flags,
        inputs=inputs,
        started=started,
    )


def _pair_flow_from_reference(path: Path) -> dict[tuple[int, int], float]:
    frame = _read_csv(path)
    required = {"from_node_id", "to_node_id", "flow"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    pair_flow: dict[tuple[int, int], float] = {}
    frm = _as_int(frame["from_node_id"])
    to = _as_int(frame["to_node_id"])
    vol = pd.to_numeric(frame["flow"], errors="coerce").fillna(0.0)
    for a, b, flow in zip(frm, to, vol):
        if pd.isna(a) or pd.isna(b):
            continue
        key = (int(a), int(b))
        pair_flow[key] = pair_flow.get(key, 0.0) + float(flow)
    return pair_flow




def residual_geh_by_class(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    city_path = _city_dir(scenario_dir)
    sensor_path = scenario_dir / "sensor_data.csv"
    link_path = city_path / "link.csv"
    scenario_ref = scenario_dir / "reference_flows.csv"
    city_ref = city_path / "reference_flows.csv"
    note = (
        "note: packaged reference flows, not reassigned from scenario demand.csv"
    )
    source_label = "packaged reference flows"
    inputs: list[Path | str] = [sensor_path, link_path]
    if scenario_ref.is_file():
        pair_flow = _pair_flow_from_reference(scenario_ref)
        source_label = "scenario re-assigned reference_flows.csv"
        inputs.extend(
            [
                scenario_ref,
                "note: residuals from re-assigned flow under the scenario "
                "demand/network",
            ]
        )
    elif city_ref.is_file():
        pair_flow = _pair_flow_from_reference(city_ref)
        source_label = "city reference_flows.csv"
        inputs.extend(
            [
                city_ref,
                "note: simulated flows from city reference_flows.csv (from/to join)",
            ]
        )
    else:
        return _with_envelope(
            {"available": False},
            summary="No flow reference is available for this city.",
            flags=[], inputs=[sensor_path, note], started=started,
        )
    joined = _sensors_with_class(scenario_dir)

    eps = 1e-9
    matched_rows: list[dict[str, Any]] = []
    for row in joined.itertuples(index=False):
        key = (int(row.from_node_id), int(row.to_node_id))
        if key not in pair_flow:
            continue
        observed = float(row.count)
        simulated = float(pair_flow[key])
        geh = float(
            np.sqrt(2.0 * (simulated - observed) ** 2 / (simulated + observed + eps))
        )
        road_class = str(getattr(row, "link_type_name", None) or "unknown")
        matched_rows.append(
            {
                "sensor_id": int(row.sensor_id),
                "from_node": int(row.from_node_id),
                "to_node": int(row.to_node_id),
                "road_class": road_class,
                "observed": observed,
                "simulated": simulated,
                "geh": geh,
                "ratio": simulated / (observed + eps),
            }
        )

    by_class: dict[str, dict[str, float]] = {}
    if matched_rows:
        frame = pd.DataFrame(matched_rows)
        for name, group in frame.groupby("road_class"):
            geh_vals = group["geh"].to_numpy(dtype=float)
            ratio_vals = group["ratio"].to_numpy(dtype=float)
            by_class[str(name)] = {
                "n": int(len(group)),
                "median_geh": float(np.median(geh_vals)),
                "share_geh_lt5": float(np.mean(geh_vals < 5.0)),
                "median_sim_obs_ratio": float(np.median(ratio_vals)),
            }

    ranked = sorted(matched_rows, key=lambda item: item["geh"], reverse=True)
    worst = [
        {
            "sensor_id": item["sensor_id"],
            "from_node": item["from_node"],
            "to_node": item["to_node"],
            "road_class": item["road_class"],
            "observed": item["observed"],
            "simulated": item["simulated"],
            "geh": item["geh"],
        }
        for item in ranked[:10]
    ]

    flags: list[str] = []
    for name, rec in by_class.items():
        if rec["n"] >= 10 and rec["median_sim_obs_ratio"] < 0.80:
            flags.append("class_sim_obs_ratio_lt_0p8")
            break
    for name, rec in by_class.items():
        if rec["n"] >= 10 and rec["median_sim_obs_ratio"] > 1.25:
            flags.append("class_sim_obs_ratio_gt_1p25")
            break
    if matched_rows:
        med_geh = float(np.median([item["geh"] for item in matched_rows]))
        if med_geh >= 5.0:
            flags.append("high_median_geh")
    n_sensors = int(len(joined))
    n_matched = int(len(matched_rows))
    if by_class:
        worst_name = min(by_class, key=lambda name: by_class[name]["median_sim_obs_ratio"])
        summary = (
            f"Matched {n_matched}/{n_sensors} sensors to {source_label}; "
            f"lowest median sim/obs ratio is {worst_name} "
            f"({by_class[worst_name]['median_sim_obs_ratio']:.3f})."
        )
    else:
        summary = f"Matched {n_matched}/{n_sensors} sensors to {source_label}."
    return _with_envelope(
        {
            "available": True,
            "n_sensors": n_sensors,
            "n_matched": n_matched,
            "by_class": by_class,
            "worst_sensors": worst,
        },
        summary=summary,
        flags=flags,
        inputs=inputs,
        started=started,
    )


def link_residual_scan(scenario_dir: Path, top_n: int = 10) -> dict[str, Any]:
    """Per-link joint view: capacity, assigned flow, v/c, and -- when a
    sensor sits on the link -- observed count, sim/obs ratio, and GEH, plus
    Network time loss and relative speed when an edge-data pair exists.

    congestion_scan ranks links by jam; residual_geh_by_class ranks sensors
    by GEH. Neither shows whether the jammed links and the residual links
    are the same rows. This tool re-joins quantities those tools already
    compute onto shared link rows (no new information channel), so residual
    evidence and load evidence cannot be conflated across disjoint link
    sets.
    """
    started = time.perf_counter()
    top_n = int(top_n)
    scenario_dir = Path(scenario_dir)
    city = _read_city(scenario_dir)
    city_path = _city_dir(scenario_dir)

    link_path = scenario_dir / "link.csv"
    if not link_path.is_file():
        link_path = city_path / "link.csv"
    if not link_path.is_file():
        return _with_envelope(
            {"available": False},
            summary="No link.csv found for this scenario or city.",
            flags=[],
            inputs=[],
            started=started,
        )

    scenario_ref = scenario_dir / "reference_flows.csv"
    city_ref = city_path / "reference_flows.csv"
    inputs: list[Path | str] = [link_path]
    if scenario_ref.is_file():
        pair_flow = _pair_flow_from_reference(scenario_ref)
        flow_source = "scenario re-assigned reference_flows.csv"
        inputs.append(scenario_ref)
    elif city_ref.is_file():
        pair_flow = _pair_flow_from_reference(city_ref)
        flow_source = "city reference_flows.csv"
        inputs.append(city_ref)
    else:
        return _with_envelope(
            {"available": False},
            summary="No flow reference is available for this city.",
            flags=[], inputs=inputs, started=started,
        )

    sensor_path = scenario_dir / "sensor_data.csv"
    sensor_lookup: dict[tuple[int, int], tuple[int, float]] = {}
    if sensor_path.is_file():
        for srow in _sensors(scenario_dir).itertuples(index=False):
            sensor_lookup[(int(srow.from_node_id), int(srow.to_node_id))] = (
                int(srow.sensor_id),
                float(srow.count),
            )
        inputs.append(sensor_path)

    links = _read_csv(link_path)
    links["from_node_id"] = _as_int(links["from_node_id"]).astype(int)
    links["to_node_id"] = _as_int(links["to_node_id"]).astype(int)
    if "capacity" in links.columns:
        links["capacity"] = pd.to_numeric(links["capacity"], errors="coerce")
    else:
        links["capacity"] = float("nan")
    if "link_type_name" in links.columns:
        links["link_type_name"] = links["link_type_name"].fillna("unknown").astype(str)
    else:
        links["link_type_name"] = "unknown"
    links = links.drop_duplicates(
        subset=["from_node_id", "to_node_id"], keep="first"
    )

    eps = 1e-9
    rows: list[dict[str, Any]] = []
    for row in links.itertuples(index=False):
        key = (int(row.from_node_id), int(row.to_node_id))
        flow = float(pair_flow.get(key, 0.0))
        capacity = float(row.capacity) if pd.notna(row.capacity) else 0.0
        vc = flow / max(capacity, eps)
        rec: dict[str, Any] = {
            "from_node": key[0],
            "to_node": key[1],
            "road_class": str(row.link_type_name),
            "capacity": round(capacity, 1),
            "flow": round(flow, 1),
            "vc": round(vc, 4),
        }
        hit = sensor_lookup.get(key)
        if hit is not None:
            sid, observed = hit
            geh = float(
                np.sqrt(2.0 * (flow - observed) ** 2 / (flow + observed + eps))
            )
            rec["sensor_id"] = sid
            rec["observed"] = round(observed, 1)
            rec["sim_obs_ratio"] = round(flow / (observed + eps), 4)
            rec["geh"] = round(geh, 2)
        rows.append(rec)

    with_sensor = [r for r in rows if "geh" in r]
    worst_residual = sorted(with_sensor, key=lambda r: r["geh"], reverse=True)[
        : int(top_n)
    ]
    highest_vc = sorted(rows, key=lambda r: r["vc"], reverse=True)[: int(top_n)]

    vc_of_worst = [r["vc"] for r in worst_residual]
    geh_of_top_vc = [r["geh"] for r in highest_vc if "geh" in r]
    crosscheck = {
        "median_vc_of_worst_residual_links": (
            round(float(np.median(vc_of_worst)), 4) if vc_of_worst else None
        ),
        "median_geh_of_highest_vc_links": (
            round(float(np.median(geh_of_top_vc)), 2) if geh_of_top_vc else None
        ),
    }
    per_class_vc: dict[str, float] = {}
    if rows:
        frame = pd.DataFrame(rows)
        for name, group in frame.groupby("road_class"):
            per_class_vc[str(name)] = round(float(group["vc"].median()), 4)

    n_vc_ge_1 = int(sum(1 for r in rows if r["vc"] >= 1.0))
    flags: list[str] = []
    if n_vc_ge_1:
        flags.append("high_vc")
    top = worst_residual[0] if worst_residual else None
    summary = (
        f"Joined {len(rows)} links ({len(with_sensor)} with sensors) to "
        f"{flow_source}; {n_vc_ge_1} links at/above capacity"
        + (
            f"; worst residual link {top['from_node']}->{top['to_node']} "
            f"({top['road_class']}) geh={top['geh']} at vc={top['vc']}."
            if top
            else "."
        )
    )
    return _with_envelope(
        {
            "available": True,
            "flow_source": flow_source,
            "n_links": int(len(rows)),
            "n_with_sensor": int(len(with_sensor)),
            "n_vc_ge_1": n_vc_ge_1,
            "crosscheck": crosscheck,
            "median_vc_by_class": per_class_vc,
            "worst_residual": worst_residual,
            "highest_vc": highest_vc,
        },
        summary=summary,
        flags=flags,
        inputs=inputs,
        started=started,
    )


def support_coverage(scenario_dir: Path) -> dict[str, Any]:
    started = time.perf_counter()
    scenario_dir = Path(scenario_dir)
    demand_path = scenario_dir / "demand.csv"
    demand = _demand(scenario_dir)
    volumes = demand["volume"].to_numpy(dtype=float)
    n_pairs = int(len(volumes))
    total = float(volumes.sum()) if n_pairs else 0.0
    below_1 = volumes < 1.0
    below_0p5 = volumes < 0.5
    n_below_1 = int(below_1.sum())
    n_below_0p5 = int(below_0p5.sum())
    pair_loss_share = (n_below_1 / n_pairs) if n_pairs else 0.0
    volume_below_1_share = (float(volumes[below_1].sum()) / total) if total else 0.0
    flags: list[str] = []
    if pair_loss_share >= 0.30:
        flags.append("high_pair_loss_share")
    if volume_below_1_share >= 0.10:
        flags.append("high_volume_below_1_share")
    summary = (
        f"{n_below_1}/{n_pairs} OD pairs have volume < 1 "
        f"(pair-loss share {pair_loss_share:.3f}; "
        f"volume share {volume_below_1_share:.3f}); "
        f"{n_below_0p5} pairs are below 0.5."
    )
    return _with_envelope(
        {
            "n_pairs": n_pairs,
            "n_below_1": n_below_1,
            "pair_loss_share": pair_loss_share,
            "volume_below_1_share": volume_below_1_share,
            "n_below_0p5": n_below_0p5,
        },
        summary=summary,
        flags=flags,
        inputs=[demand_path],
        started=started,
    )


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "demand_profile": demand_profile,
    "sensor_profile": sensor_profile,
    "road_class_mismatch": road_class_mismatch,
    "zone_outliers": zone_outliers,
    "demand_sensor_consistency": demand_sensor_consistency,
    "congestion_scan": congestion_scan,
    "sim_fleet_health": sim_fleet_health,
    "residual_geh_by_class": residual_geh_by_class,
    "link_residual_scan": link_residual_scan,
    "support_coverage": support_coverage,
}

TOOL_CATALOGUE: list[dict[str, Any]] = [
    {
        "name": "demand_profile",
        "description": (
            "Summarize the scenario OD demand: total volume, pair count, intra-zonal "
            "share, volume-weighted trip-length distribution (haversine km between "
            "zone centroids), and the top origins, destinations, and OD pairs."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 0,
        "cost": "low",
        "discriminates": ["demand_deficit", "demand_surplus"],
    },
    {
        "name": "sensor_profile",
        "description": (
            "Summarize scenario sensor counts: n, distribution stats, zero-flow "
            "count, and per-road-class sensor counts / mean count / count share "
            "(joined to link.csv on from_node_id,to_node_id)."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 0,
        "cost": "low",
        "discriminates": ["sensor_bias"],
    },
    {
        "name": "road_class_mismatch",
        "description": (
            "Report observed-count share, network-length share, their difference "
            "(share_gap), and the z-score of each class mean count. "
            "These are descriptive statistics, not a fault diagnosis."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 0,
        "cost": "low",
        "discriminates": [],
    },
    {
        "name": "zone_outliers",
        "description": (
            "Z-score per-zone production (side='origin') or attraction "
            "(side='dest') and return the heaviest positive and negative tails."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
            "side": "'origin' for production or 'dest' for attraction.",
            "top_k": "How many zones to return on each tail (default 15).",
        },
        "tier": 0,
        "cost": "low",
        "discriminates": ["demand_deficit", "demand_surplus"],
    },
    {
        "name": "demand_sensor_consistency",
        "description": (
            "For each zone with connector nodes, compare origin production to the "
            "sum of sensor counts on incident links. Returns Pearson correlation "
            "plus the 10 most extreme low-demand (high sensors, collapsed production) "
            "and high-demand (high production, weak sensors) zones."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 0,
        "cost": "medium",
        "discriminates": ["demand_deficit", "demand_surplus"],
    },
    {
        "name": "congestion_scan",
        "description": (
            "If a scenario provides an edge-data pair, rank edges "
            "by timeLoss and summarize fleet speedRelative. Internal edges (id "
            "starting with ':') are skipped. Otherwise "
            "fall back to TAP: join reference_flows.csv to link.csv and rank "
            "links by v/c and BPR time_ratio. Returns {available: false} when "
            "neither artifact is available."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
            "top_n": "How many congested edges to return (default 20).",
        },
        "tier": 2,
        "cost": "high",
        "discriminates": ["capacity_cut"],
    },
    {
        "name": "sim_fleet_health",
        "description": (
            "Parse the city's default tripinfo XML (iterparse) for unfinished-trip "
            "share and duration / timeLoss / route-length quantiles. This is a "
            "simulation-health check, not a data-fault discriminator "
            "(discriminates is empty). Returns {available: false} when no tripinfo "
            "artifact is configured."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 1,
        "cost": "high",
        "discriminates": [],
    },
    {
        "name": "residual_geh_by_class",
        "description": (
            "Join scenario sensor counts to assigned link flows and score GEH "
            "per sensor / road class. Lookup order: scenario reference_flows.csv "
            "(re-assigned under the scenario demand/network), else city "
            "reference_flows.csv, else a pre-existing edgedata run. "
            "GEH = sqrt(2*(sim-obs)^2/(sim+obs+eps)). Returns the 10 worst sensors."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 3,
        "cost": "high",
        "discriminates": ["sensor_bias", "capacity_cut"],
    },
    {
        "name": "link_residual_scan",
        "description": (
            "Per-link joint view of the quantities congestion_scan and "
            "residual_geh_by_class report separately: for every link.csv row, "
            "capacity, assigned flow, and v/c; when a sensor sits on the link, "
            "also observed count, sim/obs ratio, and GEH; when an edge-data "
            "edgeData/net pair exists, also timeLoss and speedRelative. "
            "Returns the top_n links ranked by residual GEH and by v/c, a "
            "crosscheck block (median v/c of the worst-residual links, median "
            "GEH of the highest-v/c links), and median v/c per road class. "
            "Use it to check whether jam evidence and residual evidence sit "
            "on the same links before combining them."
        ),
        "params": {
            "scenario_dir": "Path to the scenario directory.",
            "top_n": "Rows per ranked list (default 10).",
        },
        "tier": 2,
        "cost": "high",
        "discriminates": ["capacity_cut"],
    },
    {
        "name": "support_coverage",
        "description": (
            "From scenario demand.csv, report how many OD pairs / how much volume "
            "would vanish under integer rounding (volume < 1 and < 0.5). Context "
            "for escalation decisions, not a data-fault discriminator "
            "(discriminates is empty)."
        ),
        "params": {
            "scenario_dir": "Path to an inject_fault scenario directory.",
        },
        "tier": 0,
        "cost": "low",
        "discriminates": [],
    },
]


def run_tool(scenario: Path, name: str, params: dict | None = None) -> dict:
    if name not in TOOLS:
        raise ValueError(f"Unknown diagnostic tool: {name}")
    return TOOLS[name](Path(scenario), **(params or {}))


def fixed_evidence(scenario: Path) -> dict:
    """A complete fixed packet computed before any model response."""
    scenario = Path(scenario)
    sensors = pd.read_csv(scenario / "sensor_data.csv")
    flows = pd.read_csv(scenario / "reference_flows.csv")
    links = pd.read_csv(scenario / "link.csv")
    rows = sensors.merge(flows, on=["from_node_id", "to_node_id"], validate="many_to_one")
    rows = rows.merge(links[["from_node_id", "to_node_id", "capacity", "link_type_name"]],
                      on=["from_node_id", "to_node_id"], validate="many_to_one")
    rows["geh_squared"] = 2 * (rows.flow - rows["count"]) ** 2 / (rows.flow + rows["count"] + 1e-9)
    rows["vc"] = rows.flow / rows.capacity
    columns = ["sensor_id", "from_node_id", "to_node_id", "count", "flow",
               "capacity", "link_type_name", "geh_squared", "vc"]
    packet = {"link_residuals": rows[columns].to_dict(orient="records"),
              "summaries": {name: run_tool(scenario, name) for name in
                            ("demand_profile", "sensor_profile", "road_class_mismatch",
                             "demand_sensor_consistency", "congestion_scan")}}
    alias_path = scenario / "aliases.json"
    if alias_path.is_file():
        from .instances import AliasMap
        return AliasMap.load(scenario).encode(packet)
    return packet
