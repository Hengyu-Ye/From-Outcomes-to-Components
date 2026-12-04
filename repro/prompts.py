"""Fixed paper diagnosis prompt and compact model-visible state."""

from __future__ import annotations

import json
from typing import Any

_BASE_PROMPT = """You are a traffic-calibration diagnostician performing differential diagnosis on a planted-or-absent data fault. Reply with ONE JSON object matching the action schema -- no prose, no markdown.
Actions:
  {"action": "call_tool", "tool": "<name>", "params": {}}
  {"action": "attribute", "attribution": {<Attribution fields>}}
Attribution fields: fault_class, intervention_type, intervention_magnitude, confidence, rationale, target_zones, target_sensor_ids, target_od_pairs, road_class.
Fault classes (use exactly):
  - demand_deficit: A localized footprint of OD entries is too low. Look for simulation under-predicting observed counts around the affected origins; name the OD pairs and use scale_od with a factor above 1.
  - demand_surplus: A localized footprint of OD entries is too high. Look for simulation over-predicting observed counts around the affected origins; name the OD pairs and use scale_od with a factor below 1.
  - sensor_bias: One or more sensors' observed counts are systematically scaled. The affected scope may be a whole road class, a subset of one class, or an isolated sensor. Only sim-vs-observed residuals identify it -- data profiles cannot. Name the sensors to exclude with downweight_sensors; its magnitude field is ignored.
  - capacity_cut: Supply-side lane or capacity drop on a few high-flow links. Demand profiles stay healthy; identify via residuals plus v/c (congestion_scan).
  - none: No planted fault. Healthy baselines can contain high-v/c links or small residuals; use none when no listed fault is supported.
Intervention types (use exactly): scale_od, downweight_sensors, restore_capacity, escalate, none
intervention_magnitude is the factor multiplied onto the named rows of the CURRENT demand or link table. Sensor exclusion ignores this field. The harness does not look up a hidden true table. Infer the factor from the observed residuals. For scaling actions, supply a finite number in [0.2, 8.0]. For none, escalate, and downweight_sensors, use 1.0; missing/null magnitudes on these non-scale actions are normalized to 1.0. confidence is a finite number in [0, 1]; low/medium/high are accepted as representation aliases for 0.25/0.5/0.75, not calibrated probabilities. For scale_od, set target_od_pairs to the affected [origin, dest] pairs (e.g. [[10,16],[10,11]]). target_zones is descriptive only; it does not select OD rows. A healthy equilibrium may be congested; use none rather than treating congestion as a planted fault.
Tool catalogue (name (tier, cost, discriminates): description):
{tool_catalogue}
Protocol:
- Start with tier-0 profiles (demand_profile, sensor_profile). Escalate to a higher-tier tool only when the current evidence cannot separate your top remaining hypotheses.
- Tool parameters are documented in the catalogue; do NOT pass a `scenario_dir` parameter — the harness injects it.
- You have at most {max_tool_calls} tool calls; the state shows `tool_calls_made` and `max_tool_calls`. When `must_attribute` is true, you must emit action=attribute immediately.
- if the scenario has a re-assigned reference_flows.csv, residual_geh_by_class residuals are from that assignment under the scenario demand/network; otherwise they may be a pre-existing reference.
- Mild baseline anomalies exist even in healthy data. `none` is a legitimate answer -- do not force a fault when residuals are ordinary.
- When you emit action=attribute, rationale MUST cite specific metric values from the observations (not generic impressions), including why you chose that intervention_magnitude.
- Each observation result is represented as {summary, flags, result_preview}. summary, flags, and result_preview are complete; result_preview omits filesystem provenance.
When you are confident, emit action=attribute. Otherwise call the next useful diagnostic tool from the catalogue."""

FIXED_ACTION_SUFFIX = (
    "The diagnostic panel is complete. Return action=attribute only; do not call a tool. "
    "Use the public node and sensor aliases shown in the panel for all target identifiers. "
    "For this request, return exactly one textual JSON object containing exactly one "
    "top-level action. Do not append another action, an empty object, prose, or markdown. "
    "The request ends after that object.\n"
    "Before emitting the final action, independently check that every submitted field "
    "is supported by the available evidence and that the action is internally consistent. "
    "Do not assume unavailable values."
)

OD_SUFFIX = (
    "For scale_od, inside the attribution object set the target_od_pairs key "
    "to the affected [origin, dest] pairs (e.g. [[10,16],[10,11]]). "
    "The target_zones key is descriptive only; it does not select OD rows."
)

ORIGIN_SUFFIX = (
    "For scale_od in this condition, inside the attribution object set the "
    "target_origins key to an array of affected integer origin identifiers and "
    "set the target_od_pairs key to [] or omit it. The executor expands each "
    "selected origin to every positive-demand OD row in visible_demand_table; "
    "select origins only, never destinations. The target_zones key remains descriptive metadata."
)


def _render_catalogue(entries: list) -> str:
    if not entries:
        return "(no tools registered)"
    lines = []
    for entry in entries:
        if isinstance(entry, str):
            lines.append(entry)
            continue
        name = entry.get("name", "?")
        tier = entry.get("tier", "?")
        cost = entry.get("cost", "?")
        disc = entry.get("discriminates") or []
        disc_text = ",".join(str(item) for item in disc) if isinstance(disc, (list, tuple)) and disc else "-"
        description = str(entry.get("description") or "").replace("\n", " ").strip()
        lines.append(f"{name} ({tier}, {cost}, {disc_text}): {description}")
    return "\n".join(lines)


def build_system_prompt(tool_catalogue: list, *, max_tool_calls: int | None = None) -> str:
    return (_BASE_PROMPT.replace("{tool_catalogue}", _render_catalogue(tool_catalogue))
            .replace("{max_tool_calls}", str(max_tool_calls) if max_tool_calls is not None else "the limit shown in state"))


def _compact_result(result: Any, max_result_chars: int | None) -> Any:
    if result is None:
        return None
    if isinstance(result, dict) and set(result) == {"summary", "flags", "result_preview"}:
        return result
    if isinstance(result, dict):
        summary = result.get("summary")
        flags = result.get("flags")
        rest = {key: value for key, value in result.items()
                if key not in ("summary", "flags", "provenance")}
    else:
        summary, flags, rest = "", [], result
    preview = json.dumps(rest, ensure_ascii=False, default=str)
    if max_result_chars is not None and len(preview) > max_result_chars:
        preview = preview[:max_result_chars] + "…"
    return {"summary": "" if summary is None else summary,
            "flags": [] if flags is None else flags,
            "result_preview": preview}


def compact_state(state: dict, max_result_chars: int | None = None) -> dict:
    out = dict(state)
    out["observations"] = [
        {**item, "result": _compact_result(item.get("result"), max_result_chars)}
        if isinstance(item, dict) else item
        for item in state.get("observations") or []
    ]
    if state.get("must_attribute"):
        out["tool_catalogue"] = [entry.get("name", "") if isinstance(entry, dict) else entry
                                 for entry in state.get("tool_catalogue") or []]
        out["wrap_up_reason"] = (str(state.get("wrap_up_reason") or "") +
                                 " Emit action=attribute as compact JSON now. Keep rationale and any candidate prose to <=40 words each.")
    return out
