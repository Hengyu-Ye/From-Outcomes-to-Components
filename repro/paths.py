"""Locations within the standalone reproduction package."""

from __future__ import annotations

import json
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def data_dir(city: str) -> Path:
    root = project_root() / "cities"
    for candidate in root.iterdir():
        if candidate.is_dir() and candidate.name.casefold() == city.casefold():
            if (candidate / "demand.csv").is_file():
                return candidate
    raise FileNotFoundError(f"No packaged city data for {city!r} in {root}")


def runs_root() -> Path:
    path = project_root() / "runs"
    path.mkdir(exist_ok=True)
    return path


def scenario_dir(city: str, fault_class: str, seed: int) -> Path:
    return runs_root() / f"{city.lower()}_{fault_class}_s{seed}"


def reference_dir(scenario: Path) -> Path:
    scenario = Path(scenario)
    manifest = scenario / "reference_manifest.json"
    if manifest.is_file():
        record = json.loads(manifest.read_text(encoding="utf-8"))
        ref = Path(record["directory"])
        if not ref.is_absolute():
            ref = (scenario / ref).resolve()
    else:
        meta = json.loads((scenario / "meta.json").read_text(encoding="utf-8"))
        ref = data_dir(str(meta["city"]))
    return ref
