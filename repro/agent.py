"""One-action diagnosis with read-only diagnostic tool turns."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .instances import AliasMap, expand_origin_action
from .llm import LiveLLM
from .prompts import FIXED_ACTION_SUFFIX
from .schemas import validate_attribution
from .tools import TOOL_CATALOGUE, run_tool


def _validate_action(scenario: Path, payload: dict, aliases: AliasMap | None) -> dict:
    if "target_origins" in payload:
        if aliases is None or payload.get("target_od_pairs"):
            raise ValueError("Origin selection requires aliases and no explicit OD pairs")
        decoded = validate_attribution(expand_origin_action(scenario, payload)).to_dict()
    else:
        normalized = validate_attribution(payload).to_dict()
        decoded = aliases.decode_action(normalized) if aliases else normalized
    zones = set(pd.read_csv(scenario / "zone_id.csv").zone_id.astype(int))
    sensors = set(pd.read_csv(scenario / "sensor_data.csv").sensor_id.astype(int))
    pairs_available = set(zip(pd.read_csv(scenario / "demand.csv").o_zone_id.astype(int),
                              pd.read_csv(scenario / "demand.csv").d_zone_id.astype(int)))
    if not set(decoded.get("target_zones") or []) <= zones:
        raise ValueError("Attribution names an unknown zone")
    if not set(decoded.get("target_sensor_ids") or []) <= sensors:
        raise ValueError("Attribution names an unknown sensor")
    if not {tuple(pair) for pair in decoded.get("target_od_pairs") or []} <= pairs_available:
        raise ValueError("Attribution names an unknown OD pair")
    return decoded


def run_agent(
    scenario: Path,
    client,
    max_tool_calls: int = 25,
    *,
    system_suffix: str = "",
    extra_context: dict | None = None,
    max_elapsed_seconds: float | None = None,
    fixed_state: dict | None = None,
) -> dict:
    scenario = Path(scenario)
    aliases = AliasMap.load(scenario) if (scenario / "aliases.json").is_file() else None
    if fixed_state is not None and FIXED_ACTION_SUFFIX not in system_suffix:
        system_suffix = FIXED_ACTION_SUFFIX + ("\n" + system_suffix if system_suffix else "")
    observations: list[dict] = []
    turns: list[dict] = []
    n_tools = 0
    deadline = None
    if max_elapsed_seconds is not None:
        import time
        deadline = time.monotonic() + float(max_elapsed_seconds)
    for _ in range(max_tool_calls + 4):
        if deadline is not None:
            import time
            if time.monotonic() >= deadline:
                raise TimeoutError("Episode deadline elapsed")
        state = {
            "scenario_meta": {"city": "Network Q" if aliases else json.loads((scenario / "meta.json").read_text(encoding="utf-8"))["city"]},
            "observations": observations,
            "tool_calls_made": n_tools,
            "max_tool_calls": max_tool_calls,
            "must_attribute": n_tools >= max_tool_calls,
            "tool_catalogue": TOOL_CATALOGUE,
        }
        visible_state = (dict(fixed_state) if fixed_state is not None else
                         aliases.encode(state) if aliases else state)
        # The extra context is supplied in model-visible form by the caller.
        if extra_context and fixed_state is None:
            visible_state["extra_context"] = extra_context
        decision = (client.decide(visible_state, system_suffix=system_suffix,
                                  interactive=fixed_state is None)
                    if isinstance(client, LiveLLM) else client.decide(visible_state))
        if not isinstance(decision, dict):
            raise ValueError("Model decision must be one JSON object")
        turn = {"state": visible_state, "decision": decision}
        turns.append(turn)
        if fixed_state is not None and decision.get("action") != "attribute":
            raise ValueError("Fixed evidence requires one attribution action")
        if decision.get("action") == "call_tool" and n_tools < max_tool_calls:
            name = str(decision.get("tool") or "")
            params = decision.get("params") or {}
            physical_params = {}
            if not isinstance(params, dict) or "scenario_dir" in params:
                result = {"error": "Invalid tool parameters"}
            else:
                try:
                    physical_params = dict(params)
                    if aliases:
                        for key, value in params.items():
                            if key in {"zone_id", "origin", "destination"}:
                                physical_params[key] = aliases.scalar(value, "node", reverse=True)
                            elif key == "sensor_id":
                                physical_params[key] = aliases.scalar(value, "sensor", reverse=True)
                    result = run_tool(scenario, name, physical_params)
                except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                    result = {"error": str(exc)}
            visible_result = aliases.encode(result) if aliases else result
            observations.append({"tool": name, "params": physical_params if isinstance(params, dict) else {}, "result": result})
            turn["observation"] = {"tool": name, "params": params, "result": visible_result}
            n_tools += 1
            continue
        if decision.get("action") == "attribute":
            try:
                attribution = _validate_action(scenario, decision.get("attribution") or {}, aliases)
            except (ValueError, TypeError) as exc:
                if fixed_state is not None:
                    raise
                observation = {"tool": "_action_format", "params": {}, "result": {"error": str(exc)}}
                observations.append(observation)
                turn["observation"] = observation
                continue
            (scenario / "attribution.json").write_text(json.dumps(attribution, indent=2) + "\n", encoding="utf-8")
            (scenario / "transcript.json").write_text(json.dumps({"turns": turns,
                "n_tool_calls": n_tools, "attribution": attribution}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return attribution
        observation = {"tool": "_action_format", "params": {},
                       "result": {"error": "Use one call_tool or attribute action"}}
        observations.append(observation)
        turn["observation"] = observation
    (scenario / "transcript.json").write_text(json.dumps({"turns": turns,
        "n_tool_calls": n_tools, "incomplete": True}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    raise RuntimeError("Model did not return a valid attribution within the turn limit")
