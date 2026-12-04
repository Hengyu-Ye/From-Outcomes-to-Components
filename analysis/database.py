"""Generate and evaluate the database repair study.

Generation is opt-in and uses the configured provider API.  Preparation,
component execution, and summaries are local.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from repro.database import (
    FAULTS, conditional_update_fit, connect, dump_json, evaluate_action,
    evaluate_heterogeneous_action, heterogeneous_case_state, report, visible_state,
)

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "data" / "database_states.json"
ARCHIVED_ACTIONS = ROOT / "data" / "database_actions.json"
HETEROGENEOUS_ACTIONS = ROOT / "data" / "actions" / "multiround_database.json"
HETEROGENEOUS_DESIGN = ROOT / "data" / "studies" / "database_heterogeneous.json"
CONDITIONAL_ARCHIVE = ROOT / "data" / "actions" / "database_conditional.json"
MODELS = ("moonshotai/kimi-k3", "deepseek-flash", "z-ai/glm-5.3")
CONDITIONS = ("direct", "time_grouped")

SYSTEM_PROMPT = """You repair a numerical inconsistency in an anonymous relational reporting table. A healthy reference reporting workload and the current database disagree. The user supplies aggregate relative errors but never supplies the planted row predicate or the correct inverse update. Table, field, category, and case names are opaque aliases; infer the repair only from the supplied evidence.

Return exactly one JSON object with exactly these top-level fields: target, update, rationale.

target must be {"clauses": [CLAUSE]} or {"clauses": [CLAUSE, CLAUSE]}. Clauses are ORed; fields inside a clause are ANDed. Every CLAUSE must contain exactly mode_code, handling_code, flag_code, state_code, period_codes. Each value is a JSON list. Use [] for an unconstrained dimension. At least one list in each clause must be nonempty. Use only values supplied in predicate_dimensions.

update must contain exactly column, operator, value. column is amount_value or adjustment_rate. operator is multiply or add. value is the factor or signed increment applied to the CURRENT value. Infer an update that reverses the discrepancy. Multipliers must be in [0.2,5.0], additive updates in [-0.2,0.2].

The executor applies the update once to every row selected by the predicate. Aggregate evidence can identify a conjunction even when its marginal groups also show residuals. Choose the complete affected support while avoiding unaffected rows. Return no markdown and no additional fields."""


def prepare() -> dict:
    con = connect()
    try:
        states = {fault["name"]: {condition: visible_state(con, fault, condition)
                                  for condition in CONDITIONS} for fault in FAULTS}
    finally:
        con.close()
    return {"conditions": list(CONDITIONS), "states": states}


def messages(state: dict) -> list[dict]:
    # The empty observations field matches the original compact model payload.
    content = {"database_repair_state": state, "tool_catalogue": [], "observations": []}
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(content, ensure_ascii=False)}]


def run_model(model: str, rounds: int, out: Path) -> None:
    from repro.llm import generate_json
    from repro.database import validate_action

    if model not in MODELS:
        raise ValueError(f"Choose a model from {MODELS}")
    states = json.loads(STATES.read_text(encoding="utf-8"))["states"]
    for generation in range(1, rounds + 1):
        for fault in FAULTS:
            for condition in CONDITIONS:
                destination = out / f"generation_{generation}" / model.replace("/", "_") / f"{fault['name']}_{condition}.json"
                if destination.exists():
                    validate_action(json.loads(destination.read_text(encoding="utf-8"))["action"])
                    continue
                settings = {"max_tokens": 49152, "timeout": 1800}
                if model == "z-ai/glm-5.3":
                    settings["reasoning_effort"] = "low"
                elif model == "deepseek-flash":
                    settings["thinking"] = {"type": "disabled"}
                response = generate_json(model, messages(states[fault["name"]][condition]), **settings)
                action = validate_action(response)
                dump_json(destination, {"fault": fault["name"], "condition": condition,
                                        "model": model, "generation": generation, "action": action})
                print(destination, flush=True)


def load_generated(directory: Path) -> list[dict]:
    rows = []
    for path in sorted(directory.rglob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if {"fault", "condition", "model", "generation", "action"} <= row.keys():
            rows.append(row)
    return rows


def score_actions(rows: list[dict]) -> list[dict]:
    faults = {fault["name"]: fault for fault in FAULTS}
    con = connect()
    try:
        scored = []
        for index, row in enumerate(rows, 1):
            if row["fault"] not in faults or row["condition"] not in CONDITIONS:
                raise ValueError(f"Unknown fault or condition in action {index}")
            metrics = evaluate_action(con, faults[row["fault"]], row["action"])
            scored.append({**row, "metrics": metrics})
            print(f"Scored {index}/{len(rows)}", flush=True)
    finally:
        con.close()
    return scored


def _harm_resampling_range(rows: list[dict], threshold: float = 0.01) -> dict:
    """Exact empirical bootstrap distribution within fixed design cells."""
    cells = {}
    for row in rows:
        components = row["metrics"]["components"]
        event = components["01"]["recovery"] - components["00"]["recovery"] < -threshold
        key = (row["fault"], row["condition"], row["model"])
        cells.setdefault(key, []).append(int(event))
    probabilities = [1.0]
    for events in cells.values():
        n, p = len(events), sum(events) / len(events)
        cell = [math.comb(n, k) * p ** k * (1 - p) ** (n - k)
                for k in range(n + 1)]
        combined = [0.0] * (len(probabilities) + n)
        for previous, weight in enumerate(probabilities):
            for count, probability in enumerate(cell):
                combined[previous + count] += weight * probability
        probabilities = combined

    def quantile(level: float) -> float:
        cumulative = 0.0
        for count, probability in enumerate(probabilities):
            cumulative += probability
            if cumulative >= level:
                return count / len(rows)
        return 1.0

    events = sum(sum(values) for values in cells.values())
    result = {"actions": len(rows), "events": events, "fixed_cells": len(cells),
              "empirical_percentile_range_95": [quantile(0.025), quantile(0.975)]}
    if not events:
        # AM-GM bounds P(no events) by (1 - mean_probability)**n even
        # when independent Bernoulli probabilities differ across fixed cells.
        result["zero_event_one_sided_95_upper_bound"] = -math.expm1(math.log(0.05) / len(rows))
    return result


def summarize(rows: list[dict]) -> dict:
    result = {}
    for model in sorted({row["model"] for row in rows}):
        sample = [row for row in rows if row["model"] == model]
        harmed, excess, inaccurate, target_help = 0, 0, 0, 0
        for row in sample:
            m = row["metrics"]
            r = {key: m["components"][key]["recovery"] for key in ("00", "01", "10", "11")}
            harmed += r["01"] - r["00"] < -0.01
            excess += m["target_precision"] < 1 - 1e-9
            inaccurate += m["target_f1"] < 1 - 1e-9
            target_help += r["10"] - r["00"] > 0.01
        result[model] = {"actions": len(sample), "inaccurate_targets": inaccurate,
                         "excess_targets": excess, "target_replacement_helped": target_help,
                         "update_replacement_harmed": harmed,
                         "mean_recovery": sum(row["metrics"]["components"]["00"]["recovery"]
                                              for row in sample) / len(sample)}
    result["total_actions"] = len(rows)
    result["update_replacement_harmed"] = sum(
        row["metrics"]["components"]["01"]["recovery"] -
        row["metrics"]["components"]["00"]["recovery"] < -0.01 for row in rows)
    if not rows:
        return result
    result["harm_generation_resampling"] = {
        "threshold": 0.01,
        "method": "Exact 2.5% and 97.5% quantiles of independent within-cell empirical generation resampling",
        "scope": "Fixed fault-evidence-model grid; percentile ranges describe empirical resampling, not confidence bounds",
        "zero_event_bound_assumption": "Independent Bernoulli generations with stable cell-specific probabilities; bounds their mean event probability over the tested grid, allowing unequal probabilities",
        "overall": _harm_resampling_range(rows),
        "by_model": {model: _harm_resampling_range([row for row in rows if row["model"] == model])
                     for model in sorted({row["model"] for row in rows})},
    }
    result["direct_effect_thresholds"] = []
    for threshold in (0.0, 0.01, 0.05):
        target_help, update_harm = 0, 0
        for row in rows:
            metrics = row["metrics"]
            rates = metrics["components"]
            target_help += (metrics["target_f1"] < 1 - 1e-9 and
                            rates["10"]["recovery"] - rates["00"]["recovery"] > threshold)
            update_harm += rates["01"]["recovery"] - rates["00"]["recovery"] < -threshold
        result["direct_effect_thresholds"].append({
            "strict_threshold": threshold,
            "target_replacement_helped_inaccurate": target_help,
            "update_replacement_harmed": update_harm})
    evidence_pairs = {}
    for row in rows:
        key = (row["fault"], row["model"], row["generation"])
        evidence_pairs.setdefault(key, {})[row["condition"]] = row["metrics"]["target_f1"]
    differences = [pair["time_grouped"] - pair["direct"]
                   for pair in evidence_pairs.values() if all(c in pair for c in CONDITIONS)]
    result["paired_evidence_target_f1"] = {
        "pairs": len(differences), "contrast": "time_grouped minus direct",
        "lower_same_higher": [sum(value < -1e-9 for value in differences),
                              sum(abs(value) <= 1e-9 for value in differences),
                              sum(value > 1e-9 for value in differences)]}
    return result


def score_heterogeneous(source: Path, design: Path, out: Path) -> dict:
    """Re-execute the saved database actions on the bundled anonymous table."""
    slots = json.loads(source.read_text(encoding="utf-8"))["slots"]
    cases = {case["case"]: case for case in
             json.loads(design.read_text(encoding="utf-8"))["cases"]}
    if len(slots) != 192 or len(cases) != 8:
        raise ValueError("Expected eight conditions and 192 saved actions")
    con = connect()
    try:
        healthy = report(con)
        states = {key: heterogeneous_case_state(con, case, healthy)
                  for key, case in cases.items()}
        scored = []
        max_j_difference = 0.0
        max_r_difference = 0.0
        for index, slot in enumerate(slots, 1):
            case = cases[slot["case"]]
            result = evaluate_heterogeneous_action(
                con, case, slot["action"], healthy, states[slot["case"]])
            for label, actual in result["cells"].items():
                saved = slot["cells"][label]
                max_j_difference = max(max_j_difference,
                                       abs(actual["J_before"] - saved["J_before"]),
                                       abs(actual["J_after"] - saved["J_after"]))
                max_r_difference = max(max_r_difference,
                                       abs(actual["R"] - saved["R"]))
            scored.append({"slot": slot["slot"], "case": slot["case"],
                           "model": slot["model"], "round": slot["round"],
                           "cells": result["cells"]})
            print(f"heterogeneous: {index}/{len(slots)}", flush=True)
    finally:
        con.close()
    contrasts = [row["cells"]["10"]["R"] - row["cells"]["01"]["R"]
                 for row in scored]
    by_round = [
        statistics.fmean(row["cells"]["10"]["R"] - row["cells"]["01"]["R"]
                         for row in scored if row["round"] == round_number)
        for round_number in range(1, 9)
    ]
    if any(sum(row["round"] == round_number for row in scored) != 24
           for round_number in range(1, 9)):
        raise ValueError("Each generation round must contain 24 model-condition actions")
    mean_contrast = statistics.fmean(contrasts)
    half_width = 2.364624251 * statistics.stdev(by_round) / len(by_round) ** 0.5
    tolerance = 1e-8
    summary = {"actions": len(scored),
               "mean_R10_minus_R01": mean_contrast,
               "median_R10_minus_R01": statistics.median(contrasts),
               "positive_tie_negative": [
                   sum(value > tolerance for value in contrasts),
                   sum(abs(value) <= tolerance for value in contrasts),
                   sum(value < -tolerance for value in contrasts)],
               "eight_round_means": by_round,
               "conditional_95pct_interval_across_round_means": [
                   mean_contrast - half_width, mean_contrast + half_width],
               "max_absolute_archived_J_difference": max_j_difference,
               "max_absolute_archived_R_difference": max_r_difference}
    document = {"actions": scored, "summary": summary}
    dump_json(out, document)
    return summary


def score_conditional(source: Path, archive: Path, out: Path) -> dict:
    """Re-execute the fixed-target update fits for the saved database actions."""
    actions = json.loads(source.read_text(encoding="utf-8"))["actions"]
    saved = json.loads(archive.read_text(encoding="utf-8"))["rows"]
    if len(actions) != 108 or len(saved) != 108:
        raise ValueError("Expected 108 actions and archived conditional fits")
    fault_by_name = {fault["name"]: fault for fault in FAULTS}
    saved_by_key = {
        (row["case"], row["condition"], row["model"], row["round"]): row
        for row in saved
    }
    con = connect()
    try:
        healthy = report(con)
        cache = {}
        results = []
        max_j_difference = 0.0
        max_r_difference = 0.0
        for index, row in enumerate(actions, 1):
            fault = fault_by_name[row["fault"]]
            case = f"PX{list(FAULTS).index(fault) + 1}"
            saved_condition = "projected" if row["condition"] == "time_grouped" else "direct"
            key = (case, saved_condition, row["model"].replace("moonshotai/", ""),
                   row["generation"])
            if key not in saved_by_key:
                raise ValueError(f"No archived conditional result for {key}")
            archived = saved_by_key[key]
            fit = conditional_update_fit(con, fault, row["action"], healthy, cache)
            comparison = {"reference_on_model_target": "reference_on_model_target",
                          "proposed_on_reference_target": "proposed_on_reference_target",
                          "reference": "oracle"}
            for label in ("original", "same_column_operator_best", "all_four_best",
                          *comparison):
                saved_label = comparison.get(label, label)
                max_j_difference = max(max_j_difference,
                                       abs(fit[label]["J"] - archived[saved_label]["J"]))
                max_r_difference = max(max_r_difference,
                                       abs(fit[label]["R"] - archived[saved_label]["R"]))
            results.append({"case": case, "condition": row["condition"],
                            "model": row["model"], "generation": row["generation"],
                            **{label: {"J": fit[label]["J"], "R": fit[label]["R"]}
                               for label in ("original", "same_column_operator_best",
                                             "all_four_best", *comparison)}})
            print(f"conditional: {index}/{len(actions)}", flush=True)
    finally:
        con.close()
    labels = ("original", "same_column_operator_best", "all_four_best",
              "reference_on_model_target")
    means = {label: sum(row[label]["R"] for row in results) / len(results)
             for label in labels}
    medians = {label: statistics.median(row[label]["R"] for row in results)
               for label in labels}
    harmed = [row for row in results if
              row["reference_on_model_target"]["R"] - row["original"]["R"] < -0.01]
    harmed_means = {label: sum(row[label]["R"] for row in harmed) / len(harmed)
                    for label in labels}
    harmed_medians = {label: statistics.median(row[label]["R"] for row in harmed)
                      for label in labels}
    summary = {"actions": len(results), "mean_recovery": means,
               "median_recovery": medians,
               "reference_replacement_harmed": len(harmed),
               "harmed_mean_recovery": harmed_means,
               "harmed_median_recovery": harmed_medians,
               "max_absolute_archived_J_difference": max_j_difference,
               "max_absolute_archived_R_difference": max_r_difference}
    dump_json(out, {"actions": results, "summary": summary})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Rebuild the 12 model-visible evidence states locally")
    run = sub.add_parser("run", help="Request fresh model actions (uses provider API)")
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--rounds", type=int, default=3)
    run.add_argument("--out", type=Path, default=ROOT / "runs" / "database")
    score = sub.add_parser("score", help="Execute four component actions locally")
    score.add_argument("--actions", type=Path, default=ARCHIVED_ACTIONS)
    score.add_argument("--out", type=Path, default=ROOT / "runs" / "database_scored.json")
    heterogeneous = sub.add_parser(
        "heterogeneous", help="Re-execute 192 saved heterogeneous database repairs locally")
    heterogeneous.add_argument("--actions", type=Path, default=HETEROGENEOUS_ACTIONS)
    heterogeneous.add_argument("--design", type=Path, default=HETEROGENEOUS_DESIGN)
    heterogeneous.add_argument("--out", type=Path,
                               default=ROOT / "runs" / "database_heterogeneous_scored.json")
    conditional = sub.add_parser(
        "conditional", help="Re-execute fixed-target database update fits locally")
    conditional.add_argument("--actions", type=Path, default=ARCHIVED_ACTIONS)
    conditional.add_argument("--archive", type=Path, default=CONDITIONAL_ARCHIVE)
    conditional.add_argument("--out", type=Path,
                             default=ROOT / "runs" / "database_conditional_scored.json")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
        dump_json(STATES, result)
        print(f"Prepared {len(result['states']) * len(CONDITIONS)} evidence states: {STATES}")
    elif args.command == "run":
        if args.rounds < 1:
            parser.error("--rounds must be positive")
        run_model(args.model, args.rounds, args.out)
    elif args.command == "heterogeneous":
        print(json.dumps(score_heterogeneous(args.actions, args.design, args.out), indent=2))
    elif args.command == "conditional":
        print(json.dumps(score_conditional(args.actions, args.archive, args.out), indent=2))
    else:
        rows = (load_generated(args.actions) if args.actions.is_dir() else
                json.loads(args.actions.read_text(encoding="utf-8"))["actions"])
        scored = score_actions(rows)
        dump_json(args.out, {"actions": scored, "summary": summarize(scored)})
        print(json.dumps(summarize(scored), indent=2))


if __name__ == "__main__":
    main()
