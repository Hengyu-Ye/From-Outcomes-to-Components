"""Frank–Wolfe assignment for packaged Sioux Falls and Anaheim scenarios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .paths import data_dir, project_root
from .tntp import frank_wolfe, parse_net

_NET_FILES = {
    "siouxfalls": Path("dataset/tntp/SiouxFalls/SiouxFalls_net.tntp"),
    "anaheim": Path("dataset/tntp/Anaheim/Anaheim_net.tntp"),
}
_GAP_TOLERANCE = 1e-4
_MAX_ITERATIONS = 400


def is_sioux_falls(city: str) -> bool:
    return str(city).strip().lower() == "siouxfalls"


def tntp_net_path(city: str | None = None) -> Path:
    key = str(city or "SiouxFalls").strip().lower()
    if key not in _NET_FILES:
        raise ValueError(f"Only packaged traffic networks are supported: {city!r}")
    path = project_root() / _NET_FILES[key]
    if not path.is_file():
        raise FileNotFoundError(f"TNTP net not found: {path}")
    return path


def tntp_link_params(
    city: str | None = None,
) -> dict[tuple[int, int], dict[str, float]]:
    """BPR parameters keyed by (from_node, to_node) from the TNTP net."""
    net = parse_net(tntp_net_path(city))
    out: dict[tuple[int, int], dict[str, float]] = {}
    for link in net["links"]:
        key = (int(link["init"]), int(link["term"]))
        out[key] = {
            "b": float(link["b"]),
            "power": float(link["power"]),
            "free_flow_time": float(link["free_flow_time"]),
            "capacity": float(link["capacity"]),
        }
    return out


def _read_city(scenario_dir: Path) -> str:
    meta_path = Path(scenario_dir) / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"assign_scenario requires meta.json in {scenario_dir}")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    return str(payload.get("city") or "")


def _demand_from_csv(path: Path) -> dict[tuple[int, int], float]:
    frame = pd.read_csv(path, encoding="utf-8")
    demand: dict[tuple[int, int], float] = {}
    origins = pd.to_numeric(frame["o_zone_id"], errors="coerce")
    dests = pd.to_numeric(frame["d_zone_id"], errors="coerce")
    volumes = pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0)
    for origin, dest, volume in zip(origins, dests, volumes):
        if pd.isna(origin) or pd.isna(dest):
            continue
        o_id, d_id = int(origin), int(dest)
        vol = float(volume)
        if vol <= 0.0 or o_id == d_id:
            continue
        demand[(o_id, d_id)] = demand.get((o_id, d_id), 0.0) + vol
    return demand


def _overlay_capacities(net: dict[str, Any], link_csv: Path) -> None:
    """Overlay scenario link parameters on the packaged Sioux Falls network."""
    frame = pd.read_csv(link_csv, encoding="utf-8")
    if "from_node_id" not in frame.columns or "to_node_id" not in frame.columns:
        return
    frm = pd.to_numeric(frame["from_node_id"], errors="coerce")
    to = pd.to_numeric(frame["to_node_id"], errors="coerce")
    cap = (
        pd.to_numeric(frame["capacity"], errors="coerce")
        if "capacity" in frame.columns
        else pd.Series([float("nan")] * len(frame))
    )
    length = (
        pd.to_numeric(frame["length"], errors="coerce")
        if "length" in frame.columns
        else pd.Series([float("nan")] * len(frame))
    )
    fft = (
        pd.to_numeric(frame["free_flow_time"], errors="coerce")
        if "free_flow_time" in frame.columns
        else pd.Series([float("nan")] * len(frame))
    )
    lookup: dict[tuple[int, int], dict[str, float]] = {}
    for a, b, capacity, leng, free_t in zip(frm, to, cap, length, fft):
        if pd.isna(a) or pd.isna(b):
            continue
        key = (int(a), int(b))
        rec: dict[str, float] = {}
        if pd.notna(capacity):
            rec["capacity"] = float(capacity)
        if pd.notna(leng):
            rec["length"] = float(leng)
        if pd.notna(free_t):
            rec["free_flow_time"] = float(free_t)
        lookup[key] = rec
    for link in net["links"]:
        key = (int(link["init"]), int(link["term"]))
        rec = lookup.get(key)
        if rec is None:
            continue
        if "capacity" in rec:
            link["capacity"] = rec["capacity"]
        if "length" in rec:
            link["length"] = rec["length"]
        if "free_flow_time" in rec:
            link["free_flow_time"] = rec["free_flow_time"]


def _write_assign_meta(scenario_dir: Path, meta: dict) -> dict:
    (scenario_dir / "assign_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


def _assign_frank_wolfe(
    scenario_dir: Path,
    net: dict[str, Any],
    *,
    max_iterations: int | None = None,
    gap_tolerance: float | None = None,
    track_path_flows: bool = False,
) -> dict:
    demand_path = scenario_dir / "demand.csv"
    if not demand_path.is_file():
        raise FileNotFoundError(f"scenario demand.csv missing: {demand_path}")
    demand = _demand_from_csv(demand_path)
    if not demand:
        raise ValueError(f"no positive interzonal demand in {demand_path}")
    result = frank_wolfe(
        net,
        demand,
        max_iterations=int(max_iterations or _MAX_ITERATIONS),
        gap_tolerance=float(
            _GAP_TOLERANCE if gap_tolerance is None else gap_tolerance
        ),
        track_path_flows=bool(track_path_flows),
    )
    rows = [
        {
            "from_node_id": int(link["init"]),
            "to_node_id": int(link["term"]),
            "flow": float(volume),
        }
        for link, volume in zip(net["links"], result["volumes"])
    ]
    pd.DataFrame(rows).to_csv(
        scenario_dir / "reference_flows.csv", index=False, encoding="utf-8"
    )
    return {
        "iters": int(result.get("iterations") or 0),
        "relative_gap": float(result.get("relative_gap") or 0.0),
        "requested_gap_tolerance": float(_GAP_TOLERANCE if gap_tolerance is None else gap_tolerance),
        "max_iterations": int(max_iterations or _MAX_ITERATIONS),
        "converged": bool(float(result.get("relative_gap", float("inf"))) <= float(_GAP_TOLERANCE if gap_tolerance is None else gap_tolerance)),
        "n_links": int(len(net["links"])),
    }


def _assign_traffic(
    scenario_dir: Path,
    *,
    max_iterations: int | None = None,
    gap_tolerance: float | None = None,
) -> dict:
    city = _read_city(scenario_dir)
    net = parse_net(tntp_net_path(city))
    link_csv = scenario_dir / "link.csv"
    if not link_csv.is_file():
        link_csv = data_dir(city) / "link.csv"
    if link_csv.is_file():
        _overlay_capacities(net, link_csv)
    meta = _assign_frank_wolfe(
        scenario_dir,
        net,
        max_iterations=int(max_iterations or _MAX_ITERATIONS),
        gap_tolerance=float(_GAP_TOLERANCE if gap_tolerance is None else gap_tolerance),
        track_path_flows=False,
    )
    meta["backend"] = "tap"
    meta["city"] = city
    return _write_assign_meta(scenario_dir, meta)


def assign_scenario(
    scenario_dir: Path,
    *,
    max_iterations: int | None = None,
    gap_tolerance: float | None = None,
) -> dict:
    """Assign a packaged traffic scenario with its matching TNTP network."""
    scenario_dir = Path(scenario_dir)
    return _assign_traffic(
        scenario_dir, max_iterations=max_iterations, gap_tolerance=gap_tolerance
    )
