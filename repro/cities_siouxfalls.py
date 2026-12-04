"""Materialize packaged TNTP Sioux Falls sources into the city CSV schema."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import project_root

_TNTP_DIR = Path("dataset") / "tntp" / "SiouxFalls"
_DEFAULT_OUT = Path("cities") / "SiouxFalls"

_META = re.compile(r"^\s*<")
_ORIGIN = re.compile(r"^\s*Origin\s+(\d+)\s*$", re.I)
_PAIR = re.compile(
    r"(\d+)\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*;"
)


def _tntp_dir() -> Path:
    root = project_root()
    path = root / _TNTP_DIR
    if not path.is_dir():
        raise FileNotFoundError(f"TNTP Sioux Falls directory not found: {path}")
    return path


def _strip_semi(line: str) -> str:
    return line.split(";")[0].strip()


def _is_header_row(line: str) -> bool:
    stripped = line.lstrip()
    return not stripped or stripped.startswith("~") or stripped.startswith("<")


def parse_tntp_net(path: Path) -> pd.DataFrame:
    """Parse a TNTP net file (metadata, ``~`` header, whitespace fields)."""
    rows: list[dict[str, float]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if _META.match(line):
                continue
            if _is_header_row(line):
                continue
            body = _strip_semi(line)
            if not body:
                continue
            parts = body.split()
            if len(parts) < 5:
                continue
            try:
                init = int(float(parts[0]))
                term = int(float(parts[1]))
                capacity = float(parts[2])
                length = float(parts[3])
                fft = float(parts[4])
            except ValueError:
                continue
            speed = 0.0
            if len(parts) >= 8:
                try:
                    speed = float(parts[7])
                except ValueError:
                    speed = 0.0
            if speed > 0.0:
                free_speed = speed
            elif fft > 0.0:
                free_speed = length / fft
            else:
                free_speed = 0.0
            rows.append(
                {
                    "from_node_id": init,
                    "to_node_id": term,
                    "capacity": capacity,
                    "length": length,
                    "free_flow_time": fft,
                    "free_speed": free_speed,
                }
            )
    if not rows:
        raise ValueError(f"no links parsed from {path}")
    return pd.DataFrame(rows)


def parse_tntp_trips(path: Path) -> pd.DataFrame:
    """Parse Origin / dest:flow; trip tables."""
    rows: list[dict[str, float]] = []
    origin: int | None = None
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or _META.match(line):
                continue
            hit = _ORIGIN.match(line)
            if hit:
                origin = int(hit.group(1))
                continue
            if origin is None:
                continue
            for dest_s, vol_s in _PAIR.findall(line):
                rows.append(
                    {
                        "o_zone_id": origin,
                        "d_zone_id": int(dest_s),
                        "volume": float(vol_s),
                    }
                )
    if not rows:
        raise ValueError(f"no OD pairs parsed from {path}")
    return pd.DataFrame(rows)


def parse_tntp_flow(path: Path) -> pd.DataFrame:
    """Parse TNTP flow file: from / to / volume (cost ignored)."""
    rows: list[dict[str, float]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            body = _strip_semi(raw)
            if not body:
                continue
            parts = body.split()
            if len(parts) < 3:
                continue
            try:
                frm = int(float(parts[0]))
                to = int(float(parts[1]))
                flow = float(parts[2])
            except ValueError:
                continue
            rows.append({"from_node_id": frm, "to_node_id": to, "flow": flow})
    if not rows:
        raise ValueError(f"no flows parsed from {path}")
    return pd.DataFrame(rows)


def parse_tntp_nodes(path: Path) -> pd.DataFrame:
    """Parse TNTP node file: Node / X / Y."""
    rows: list[dict[str, float]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            body = _strip_semi(raw)
            if not body:
                continue
            parts = body.split()
            if len(parts) < 3:
                continue
            if parts[0].lower() in {"node", "n"}:
                continue
            try:
                node_id = int(float(parts[0]))
                x = float(parts[1])
                y = float(parts[2])
            except ValueError:
                continue
            rows.append({"node_id": node_id, "x_coord": x, "y_coord": y})
    if not rows:
        raise ValueError(f"no nodes parsed from {path}")
    return pd.DataFrame(rows)


def _assign_speed_classes(links: pd.DataFrame) -> pd.Series:
    """Three classes by free-speed tertiles; capacity fallback if speed is flat."""
    speed = pd.to_numeric(links["free_speed"], errors="coerce").to_numpy(dtype=float)
    rank = speed
    if np.unique(speed[~np.isnan(speed)]).size < 3:
        rank = pd.to_numeric(links["capacity"], errors="coerce").to_numpy(dtype=float)
    finite = rank[np.isfinite(rank)]
    if finite.size == 0:
        return pd.Series(["speed_mid"] * len(links), index=links.index)
    q_lo, q_hi = np.quantile(finite, [1.0 / 3.0, 2.0 / 3.0])
    labels = np.full(len(links), "speed_mid", dtype=object)
    labels[rank <= q_lo] = "speed_lo"
    labels[rank > q_hi] = "speed_hi"
    return pd.Series(labels, index=links.index)


def _linestring(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"LINESTRING ({x0} {y0}, {x1} {y1})"


def materialize_sioux_falls(out_dir: Path) -> dict:
    """Write Sioux Falls CSVs into ``out_dir`` and return per-file row counts."""
    src = _tntp_dir()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net = parse_tntp_net(src / "SiouxFalls_net.tntp")
    trips = parse_tntp_trips(src / "SiouxFalls_trips.tntp")
    flows = parse_tntp_flow(src / "SiouxFalls_flow.tntp")
    nodes = parse_tntp_nodes(src / "SiouxFalls_node.tntp")

    xy = nodes.set_index("node_id")
    net = net.copy()
    net["link_type_name"] = _assign_speed_classes(net)
    type_code = {"speed_lo": 3, "speed_mid": 2, "speed_hi": 1}
    geom = []
    for row in net.itertuples(index=False):
        frm, to = int(row.from_node_id), int(row.to_node_id)
        if frm in xy.index and to in xy.index:
            geom.append(
                _linestring(
                    float(xy.loc[frm, "x_coord"]),
                    float(xy.loc[frm, "y_coord"]),
                    float(xy.loc[to, "x_coord"]),
                    float(xy.loc[to, "y_coord"]),
                )
            )
        else:
            geom.append("")
    link = pd.DataFrame(
        {
            "link_id": np.arange(len(net), dtype=int),
            "name": [
                f"{int(a)}-{int(b)}"
                for a, b in zip(net["from_node_id"], net["to_node_id"])
            ],
            "osm_way_id": "",
            "from_node_id": net["from_node_id"].astype(int),
            "to_node_id": net["to_node_id"].astype(int),
            "directed": 1,
            "geometry": geom,
            "dir_flag": 1,
            "length": net["length"],
            "link_type_name": net["link_type_name"],
            "link_type": net["link_type_name"].map(type_code).fillna(0).astype(int),
            "free_speed": net["free_speed"],
            "lanes": 1,
            "capacity": net["capacity"],
            "allowed_uses": "auto",
        }
    )

    flow_lookup = {
        (int(r.from_node_id), int(r.to_node_id)): float(r.flow)
        for r in flows.itertuples(index=False)
    }
    sensor_rows = []
    for i, row in enumerate(link.itertuples(index=False)):
        key = (int(row.from_node_id), int(row.to_node_id))
        sensor_rows.append(
            {
                "sensor_id": i,
                "from_node_id": key[0],
                "to_node_id": key[1],
                "count": flow_lookup.get(key, 0.0),
                "scenario_index": 0,
                "activate": 1,
                "demand_period": "AM",
            }
        )
    sensors = pd.DataFrame(sensor_rows)

    demand = trips.copy()
    demand["o_zone_id"] = demand["o_zone_id"].astype(int)
    demand["d_zone_id"] = demand["d_zone_id"].astype(int)
    demand["volume"] = pd.to_numeric(demand["volume"], errors="coerce").fillna(0.0)

    zone_ids = set(int(z) for z in demand["o_zone_id"]) | set(
        int(z) for z in demand["d_zone_id"]
    )
    node_rows = []
    for row in nodes.itertuples(index=False):
        nid = int(row.node_id)
        x, y = float(row.x_coord), float(row.y_coord)
        node_rows.append(
            {
                "name": "",
                "node_id": nid,
                "osm_node_id": "",
                "ctrl_type": "",
                "x_coord": x,
                "y_coord": y,
                "is_boundary": "",
                "activity_type": "",
                "poi_id": "",
                "notes": "",
                "geometry": f"POINT ({x} {y})",
                "zone_id": nid if nid in zone_ids else "",
            }
        )
    node = pd.DataFrame(node_rows)

    zone_rows = []
    for zid in sorted(zone_ids):
        if zid not in xy.index:
            continue
        x, y = float(xy.loc[zid, "x_coord"]), float(xy.loc[zid, "y_coord"])
        zone_rows.append(
            {
                "BGFIPS": str(zid),
                "zone_id": zid,
                "geometry": f"POINT ({x} {y})",
            }
        )
    zones = pd.DataFrame(zone_rows)

    reference = flows[["from_node_id", "to_node_id", "flow"]].copy()

    written: dict[str, int] = {}

    def _write(frame: pd.DataFrame, name: str) -> None:
        dest = out_dir / name
        frame.to_csv(dest, index=False, encoding="utf-8")
        written[name] = int(len(frame))

    _write(link, "link.csv")
    _write(sensors, "sensor_data.csv")
    _write(demand, "demand.csv")
    _write(node, "node.csv")
    _write(zones, "zone_id.csv")
    _write(reference, "reference_flows.csv")

    class_counts = link["link_type_name"].value_counts().to_dict()
    print("Sioux Falls materialized ->", out_dir)
    for name, n in written.items():
        print(f"  {name}: {n} rows")
    print(f"  link_type_name: {class_counts}")
    print(
        f"  demand volume={float(demand['volume'].sum()):.1f} "
        f"nonzero_pairs={int((demand['volume'] > 0).sum())}"
    )
    return written


def default_out_dir() -> Path:
    return project_root() / _DEFAULT_OUT


def main() -> None:
    materialize_sioux_falls(default_out_dir())


if __name__ == "__main__":
    main()
