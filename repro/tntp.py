"""TNTP parsing and static user equilibrium by Frank–Wolfe."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize_scalar


def read_tntp_text(path):
    return path.read_text(encoding="utf-8").splitlines()


def parse_metadata(lines):
    metadata = {}
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith("<END OF METADATA>"):
            return metadata, index + 1
        if stripped.startswith("<") and ">" in stripped:
            key, _, rest = stripped[1:].partition(">")
            metadata[key.strip().upper()] = rest.strip()
    raise ValueError("TNTP file is missing <END OF METADATA>")


def _tokens(line):
    stripped = line.strip()
    if not stripped or stripped.startswith("~"):
        return []
    if stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    return stripped.split()


def parse_net(path):
    lines = read_tntp_text(path)
    metadata, start = parse_metadata(lines)
    links = []
    for line in lines[start:]:
        tokens = _tokens(line)
        if len(tokens) < 10:
            continue
        links.append(
            {
                "init": int(float(tokens[0])),
                "term": int(float(tokens[1])),
                "capacity": float(tokens[2]),
                "length": float(tokens[3]),
                "free_flow_time": float(tokens[4]),
                "b": float(tokens[5]),
                "power": float(tokens[6]),
                "speed": float(tokens[7]),
                "toll": float(tokens[8]),
                "link_type": int(float(tokens[9])),
            }
        )
    if not links:
        raise ValueError(f"no links parsed from {path}")
    return {
        "zones": int(float(metadata["NUMBER OF ZONES"])),
        "nodes": int(float(metadata["NUMBER OF NODES"])),
        "first_thru": int(float(metadata.get("FIRST THRU NODE", "1"))),
        "n_links": int(float(metadata["NUMBER OF LINKS"])),
        "links": links,
    }


def bpr_times(links, volumes):
    times = np.empty(len(links), dtype=float)
    for index, link in enumerate(links):
        ratio = volumes[index] / max(link["capacity"], 1e-12)
        times[index] = link["free_flow_time"] * (
            1.0 + link["b"] * ratio ** link["power"]
        )
    return times


def beckmann(links, volumes):
    value = 0.0
    for link, volume in zip(links, volumes):
        fft = link["free_flow_time"]
        power = link["power"]
        capacity = max(link["capacity"], 1e-12)
        value += fft * volume
        if link["b"] > 0 and power > 0:
            value += (
                fft
                * link["b"]
                * (volume ** (power + 1.0))
                / ((power + 1.0) * (capacity ** power))
            )
    return float(value)


def _adjacency(net):
    outgoing = defaultdict(list)
    for index, link in enumerate(net["links"]):
        outgoing[link["init"]].append((link["term"], index))
    return outgoing


def shortest_paths(net, times, origins):
    outgoing = _adjacency(net)
    first_thru = net["first_thru"]
    trees = {}
    for origin in origins:
        distance = {origin: 0.0}
        previous = {}
        heap = [(0.0, origin)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > distance.get(node, math.inf):
                continue
            for head, link_index in outgoing.get(node, ()):
                candidate = cost + times[link_index]
                if candidate + 1e-15 < distance.get(head, math.inf):
                    distance[head] = candidate
                    previous[head] = (node, link_index)
                    if head >= first_thru:
                        heapq.heappush(heap, (candidate, head))
        trees[origin] = (distance, previous)
    return trees


def reconstruct_path(previous, origin, dest):
    if dest == origin:
        return tuple(), tuple()
    nodes = [dest]
    links = []
    current = dest
    seen = set()
    while current != origin:
        if current in seen or current not in previous:
            return None
        seen.add(current)
        pred, link_index = previous[current]
        links.append(link_index)
        nodes.append(pred)
        current = pred
    nodes.reverse()
    links.reverse()
    return tuple(nodes), tuple(links)


def all_or_nothing(net, demand, times, return_paths=True):
    origins = sorted({origin for origin, _ in demand})
    trees = shortest_paths(net, times, origins)
    volumes = np.zeros(len(net["links"]), dtype=float)
    paths = {}
    shortest_cost = 0.0
    missing = 0
    for (origin, dest), trips in demand.items():
        distance, previous = trees[origin]
        reconstructed = reconstruct_path(previous, origin, dest)
        if reconstructed is None:
            missing += 1
            continue
        nodes, links = reconstructed
        if return_paths:
            paths[(origin, dest)] = (nodes, links)
        shortest_cost += trips * float(distance.get(dest, math.inf))
        for link_index in links:
            volumes[link_index] += trips
    if missing:
        raise ValueError(f"{missing} OD pairs have no path under current times")
    return volumes, paths, float(shortest_cost)


def frank_wolfe(
    net,
    demand,
    max_iterations=2000,
    gap_tolerance=1e-5,
    track_path_flows=True,
):
    links = net["links"]
    volumes = np.zeros(len(links), dtype=float)
    path_flows = defaultdict(float) if track_path_flows else None
    times = bpr_times(links, volumes)
    history = []
    for iteration in range(1, max_iterations + 1):
        aon_volumes, aon_paths, shortest_cost = all_or_nothing(
            net, demand, times, return_paths=track_path_flows
        )
        tstt = float(np.dot(volumes, times))
        gap = 0.0 if tstt <= 0 else (tstt - shortest_cost) / tstt
        n_paths = len(path_flows) if path_flows is not None else 0
        objective = beckmann(links, volumes)
        history.append(
            {
                "iteration": iteration,
                "relative_gap": float(gap),
                "tstt": tstt,
                "sptt": shortest_cost,
                "objective": objective,
                "unique_paths": n_paths,
            }
        )
        if iteration > 1 and gap <= gap_tolerance:
            break

        def line_objective(step):
            trial = (1.0 - step) * volumes + step * aon_volumes
            return beckmann(links, trial)

        step = 1.0 if iteration == 1 else float(
            minimize_scalar(
                line_objective,
                bounds=(0.0, 1.0),
                method="bounded",
                options={"xatol": 1e-12},
            ).x
        )
        keep = 1.0 - step
        if path_flows is not None:
            if keep != 1.0:
                for key in list(path_flows):
                    path_flows[key] *= keep
                    if path_flows[key] <= 1e-15:
                        del path_flows[key]
            for pair, (nodes, link_ids) in aon_paths.items():
                path_flows[(pair, nodes, link_ids)] += step * demand[pair]
        volumes = keep * volumes + step * aon_volumes
        times = bpr_times(links, volumes)

    times = bpr_times(links, volumes)
    _, _, shortest_cost = all_or_nothing(
        net, demand, times, return_paths=False
    )
    tstt = float(np.dot(volumes, times))
    n_paths = len(path_flows) if path_flows is not None else 0
    return {
        "volumes": volumes,
        "times": times,
        "path_flows": dict(path_flows) if path_flows is not None else {},
        "objective": beckmann(links, volumes),
        "relative_gap": 0.0 if tstt <= 0 else (tstt - shortest_cost) / tstt,
        "tstt": tstt,
        "sptt": shortest_cost,
        "iterations": history[-1]["iteration"] if history else 0,
        "history": history[-8:],
        "unique_paths": n_paths,
    }


