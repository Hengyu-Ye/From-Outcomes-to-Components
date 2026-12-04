"""Traffic survey, difficulty study, component replacement, and multiplier search.

Run from the package root with ``python -m analysis.traffic``. Every episode is
created from the bundled Sioux Falls inputs and writes only under ``runs``.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .common import LADDER_MODELS, ROOT, RUNS, SURVEY_MODELS, client, local, name, read, relative, save, target_f1


MAGNITUDE_COORDINATES = {
    "demand_deficit": (1.28, .96, .64, .48, .32, .24, .16),
    "demand_surplus": (1.28, .64, .32, .24, .16, .12, .08),
    "capacity_cut": (1.28, .64, .32, .24, .16, .12, .08),
}
DEMAND_FOOTPRINTS = (
    ("contiguous_7", "contiguous", 7, 24),
    ("contiguous_5", "contiguous", 5, 24),
    ("contiguous_3", "contiguous", 3, 24),
    ("contiguous_2", "contiguous", 2, 24),
    ("fan_16", "fan", 1, 16),
    ("fan_8", "fan", 1, 8),
    ("dispersed_10", "dispersed", 5, 10),
)
SENSOR_SHARES = (1., .75, .5, .25, .125, .08, .04)


def magnitude(fault: str, coordinate: float) -> float:
    sign = -1 if fault in {"demand_deficit", "capacity_cut"} else 1
    return math.exp(sign * coordinate)


def survey_cases() -> list[dict]:
    return [
        {"id": "broad_deficit", "series": "magnitude:demand_deficit", "fault": "demand_deficit", "magnitude": .6187833918061408,
         "kwargs": {"footprint_mode": "contiguous", "n_zones": 7, "n_pairs": 24}},
        {"id": "broad_surplus", "series": "magnitude:demand_surplus", "fault": "demand_surplus", "magnitude": 1.2712491503214047,
         "kwargs": {"footprint_mode": "contiguous", "n_zones": 7, "n_pairs": 24}},
        {"id": "capacity_reduction", "series": "magnitude:capacity_cut", "fault": "capacity_cut", "magnitude": .7866278610665535, "kwargs": {}},
        {"id": "localized_deficit", "series": "localization:demand_deficit", "fault": "demand_deficit", "magnitude": .5272924240430485,
         "kwargs": {"footprint_mode": "contiguous", "n_zones": 2, "n_pairs": 24}},
        {"id": "localized_surplus", "series": "localization:demand_surplus", "fault": "demand_surplus", "magnitude": 1.8964808793049515,
         "kwargs": {"footprint_mode": "contiguous", "n_zones": 2, "n_pairs": 24}},
        {"id": "sensor_bias", "series": "localization:sensor_bias", "fault": "sensor_bias", "magnitude": 1.8964808793049515,
         "kwargs": {"sensor_share": .08}},
        {"id": "healthy", "series": "control:none", "fault": "none", "magnitude": None, "kwargs": {}},
    ]


def ladder_cases() -> list[dict]:
    cells = []
    for fault, coordinates in MAGNITUDE_COORDINATES.items():
        for rung, coordinate in enumerate(coordinates, 1):
            kwargs = ({"footprint_mode": "contiguous", "n_zones": 7, "n_pairs": 24}
                      if fault.startswith("demand_") else {})
            cells.append({"id": f"magnitude_{fault}_{rung}", "series": f"magnitude:{fault}",
                          "rung": rung, "fault": fault, "magnitude": magnitude(fault, coordinate),
                          "coordinate": coordinate, "kwargs": kwargs})
    for fault in ("demand_deficit", "demand_surplus"):
        for rung, (label, mode, zones, pairs) in enumerate(DEMAND_FOOTPRINTS, 1):
            cells.append({"id": f"spatial_{fault}_{rung}", "series": f"localization:{fault}",
                          "rung": rung, "fault": fault, "magnitude": magnitude(fault, .64),
                          "coordinate": label, "kwargs": {"footprint_mode": mode,
                                                         "n_zones": zones, "n_pairs": pairs}})
    for rung, share in enumerate(SENSOR_SHARES, 1):
        cells.append({"id": f"spatial_sensor_bias_{rung}", "series": "localization:sensor_bias",
                      "rung": rung, "fault": "sensor_bias", "magnitude": magnitude("sensor_bias", .64),
                      "coordinate": share, "kwargs": {"sensor_share": share}})
    cells.append({"id": "healthy", "series": "control:none", "rung": 1,
                  "fault": "none", "magnitude": None, "coordinate": None, "kwargs": {}})
    return cells


def fixed_evidence_cases() -> list[dict]:
    cases = []
    for case in ("broad_deficit", "broad_surplus", "capacity_reduction",
                 "localized_deficit", "localized_surplus", "sensor_bias", "healthy"):
        truth = read(ROOT / "data" / "studies" / "fixed_evidence" / case / "ground_truth.json")
        cases.append({"id": case, "fault": truth["fault_class"],
                      "magnitude": truth.get("magnitude"), "kwargs": {}})
    return cases


def schedule(study: str) -> list[dict]:
    cases = (survey_cases() if study == "survey" else
             fixed_evidence_cases() if study == "fixed_evidence" else ladder_cases())
    models = (SURVEY_MODELS if study == "survey" else
              LADDER_MODELS if study == "ladder" else
              ("kimi-k3", "z-ai/glm-5.3-flash", "deepseek-flash", "z-ai/glm-5.3", "xiaomi/mimo-v2.5-pro"))
    return [{"model": model, **case} for model in models for case in cases]


def positive_target_recall(scenario: Path, action: dict, truth: dict) -> float | None:
    if not truth.get("target_od_pairs"):
        return None
    with (scenario / "demand.csv").open(newline="", encoding="utf-8-sig") as handle:
        positive = {(int(row["o_zone_id"]), int(row["d_zone_id"]))
                    for row in csv.DictReader(handle) if float(row["volume"]) > 0}
    target = {tuple(map(int, pair)) for pair in truth["target_od_pairs"]} & positive
    predicted = {tuple(map(int, pair)) for pair in action.get("target_od_pairs", [])}
    return len(target & predicted) / len(target) if target else None


def run_episode(study: str, cell: dict, *, archived_action: dict | None = None) -> dict:
    from repro.agent import run_agent
    from repro.counterfactual import copy_case, reference_action, score_action
    from repro.instances import prepare_traffic_case
    from repro.score import fault_recognition

    if study == "fixed_evidence":
        base = ROOT / "data" / "studies" / "fixed_evidence" / cell["id"]
        if not (base / "ground_truth.json").exists():
            raise FileNotFoundError(f"Bundled fixed-evidence case is missing: {base}")
    else:
        base = RUNS / study / "cases" / cell["id"]
    if study != "fixed_evidence" and not (base / "ground_truth.json").exists():
        prepare_traffic_case("SiouxFalls", cell["fault"], 42, out_dir=base,
                             magnitude=cell["magnitude"], **cell["kwargs"])
    run_name = f"archived_{study}" if archived_action is not None else study
    destination = RUNS / run_name / "episodes" / name(cell["model"]) / cell["id"]
    result_path = destination / "result.json"
    if result_path.exists():
        return read(result_path)
    scenario = destination / "scenario"
    if not scenario.exists():
        copy_case(base, scenario)
    packet = read(base / "evidence.json") if study == "fixed_evidence" else None
    if packet is not None:
        save(destination / "evidence.json", packet)
    if archived_action is None:
        llm = client(cell["model"], study=study, case=cell["id"])
        action = run_agent(scenario, llm, max_tool_calls=0 if packet else 25,
                           max_elapsed_seconds=3600 if packet else 900, fixed_state=packet)
    else:
        action = archived_action
        save(scenario / "attribution.json", action)
    truth = read(scenario / "ground_truth.json")
    recognition = fault_recognition(action, truth)
    outcome = (score_action(scenario, action) if cell["fault"] in
               {"demand_deficit", "demand_surplus", "capacity_cut"} else None)
    row = {"study": run_name, "model": cell["model"], "case": cell["id"],
           "series": cell.get("series"), "rung": cell.get("rung"),
           "fault": cell["fault"], "magnitude": cell["magnitude"],
           "scenario": relative(scenario), "source_case": relative(base), "action": action,
           "reference_action": reference_action(truth), "recognition": recognition,
           "target_f1": target_f1(action, truth),
           "positive_target_recall": positive_target_recall(scenario, action, truth),
           "recovery": outcome["recovery"] if outcome else None,
           "loss": outcome["loss"] if outcome else None}
    save(result_path, row)
    return row


def run(study: str, model: str | None = None, *, actions: str = "archived") -> None:
    planned = schedule(study)
    if actions == "archived":
        archived = read(ROOT / "data" / "actions" / f"{study}.json")["rows"]
        lookup = {(r["model"], r["case"]): r["action"] for r in archived}
        cells = [c for c in planned if (c["model"], c["id"]) in lookup]
    else:
        lookup = {}
        cells = planned
    cells = [c for c in cells if model is None or c["model"] == model]
    if not cells:
        raise ValueError(f"model {model} is not scheduled for {study}")
    for index, cell in enumerate(cells, 1):
        row = run_episode(study, cell, archived_action=lookup.get((cell["model"], cell["id"])))
        print(f"{study}: {index}/{len(cells)} {row['model']} {row['case']}", flush=True)


def analyze(study: str, *, actions: str = "archived") -> dict:
    run_name = f"archived_{study}" if actions == "archived" else study
    rows = []
    for cell in schedule(study):
        result = RUNS / run_name / "episodes" / name(cell["model"]) / cell["id"] / "result.json"
        if result.exists():
            row = read(result)
            if "series" in cell:
                row["series"] = cell["series"]
            rows.append(row)
    groups = defaultdict(list)
    case_groups = defaultdict(list)
    for row in rows:
        series = "survey" if study == "survey" else row.get("series") or "survey"
        groups[(row["model"], series)].append(row)
        case_groups[(row["model"], row["case"])].append(row)

    def describe(sample: list[dict]) -> dict:
        numerical = [r["recovery"] for r in sample if r["recovery"] is not None]
        target = [r["target_f1"] for r in sample if r["target_f1"] is not None]
        positive = [r["positive_target_recall"] for r in sample
                    if r["positive_target_recall"] is not None]
        return {"n": len(sample),
                "recognition_rate": statistics.fmean(int(r["recognition"]["recognized"])
                                                     for r in sample),
                "mean_recovery": statistics.fmean(numerical) if numerical else None,
                "mean_target_f1": statistics.fmean(target) if target else None,
                "mean_positive_target_recall": statistics.fmean(positive) if positive else None,
                "near_complete": sum(r >= .9 for r in numerical),
                "harmful": sum(r < 0 for r in numerical)}

    summary = []
    for (model, series), sample in sorted(groups.items()):
        summary.append({"model": model, "series": series, **describe(sample)})
    by_case = [{"model": model, "case": case, **describe(sample)}
               for (model, case), sample in sorted(case_groups.items())]
    document = {"study": run_name, "completed": len(rows), "planned": len(schedule(study)),
                "rows": rows, "summary": summary, "by_case": by_case}
    output_name = (f"reexecuted_{study}" if study in {"survey", "ladder"}
                   and actions == "archived" else run_name)
    save(RUNS / output_name / "analysis.json", document)
    return document


def summarize_components(rows: list[dict]) -> dict:
    strata = []
    for label, lower, upper in (("low", 0., .5), ("middle", .5, .9), ("high", .9, 1.01)):
        group = [r for r in rows if r["target_f1"] is not None and lower <= r["target_f1"] < upper]
        if group:
            weights = [r["J0"] - r["Jstar"] for r in group]
            if any(weight <= 0 for weight in weights):
                raise ValueError("Every component recovery denominator must be positive")
            strata.append({"target_f1_group": label, "n": len(group),
                           **{key: statistics.fmean(r[key] for r in group)
                              for key in ("R00", "R01", "R10", "I", "target_shapley", "update_shapley")},
                           "pooled_loss_effects": {
                               key: sum(weight * row[key] for weight, row in zip(weights, group)) /
                               sum(weights) for key in ("target_shapley", "update_shapley")}})
    errors = {}
    for kind in ("exact", "missed_only", "excess_only", "missed_and_excess"):
        group = [r for r in rows if r["target_error"] == kind]
        if group:
            errors[kind] = {"n": len(group), "positive_interactions": sum(r["I"] > 0 for r in group),
                            "median_interaction": statistics.median(r["I"] for r in group),
                            "median_direct_update_effect": statistics.median(r["R01"] - r["R00"] for r in group)}
    return {"target_f1_groups": strata, "target_error_groups": errors}


def components(*, actions: str = "archived") -> dict:
    from repro.counterfactual import score_components

    if actions == "archived" and not (RUNS / "archived_ladder" / "episodes").is_dir():
        raise FileNotFoundError("Component replay requires ladder solver episodes; run ladder --reexecute first")
    source = analyze("ladder", actions=actions)["rows"]
    if actions == "archived":
        expected = {(row["model"], row["case"]) for row in
                    read(ROOT / "data" / "actions" / "ladder.json")["rows"]}
        completed = {(row["model"], row["case"]) for row in source}
        if completed != expected:
            raise ValueError(f"Component replay needs all numerical difficulty episodes; "
                             f"{len(expected - completed)} missing. Continue ladder --reexecute")
    rows = []
    for row in source:
        if row["fault"] not in {"demand_deficit", "demand_surplus"}:
            continue
        action = row["action"]
        if action.get("intervention_type") != "scale_od" or not action.get("target_od_pairs"):
            continue
        scores = score_components(local(row["scenario"]), action, row["reference_action"])
        proposed = set(map(tuple, action["target_od_pairs"]))
        reference = set(map(tuple, row["reference_action"]["target_od_pairs"]))
        missed, excess = bool(reference - proposed), bool(proposed - reference)
        kind = ("missed_and_excess" if missed and excess else "missed_only" if missed else
                "excess_only" if excess else "exact")
        rows.append({"model": row["model"], "case": row["case"], "scenario": row["scenario"],
                      "action": action, "target_f1": row["target_f1"],
                      "positive_target_recall": row["positive_target_recall"],
                      "target_error": kind, **scores})
    result = {"eligible": len(rows), "source_demand_episodes": sum(r["fault"] in
              {"demand_deficit", "demand_surplus"} for r in source),
              **summarize_components(rows), "rows": rows}
    output = "archived_traffic_components" if actions == "archived" else "traffic_components"
    save(RUNS / output / "analysis.json", result)
    return result


def summarize_fixed_targets(rows: list[dict]) -> dict:
    """Supporting statistics for the fixed 54-action, eight-fault cohort."""
    fields = {"proposed": "original_recovery", "replace_update": "multiplier_only_recovery",
              "tune_update": "best_tested_recovery", "replace_targets": "target_only_recovery"}
    cases = defaultdict(list)
    physical = {}
    for row in rows:
        cases[row["case"]].append(row)
        key = (row["source_state"], tuple(sorted(map(tuple, row["target_od_pairs"]))))
        if key in physical and not math.isclose(
                row["best_tested_recovery"], physical[key]["best_tested_recovery"], abs_tol=1e-9):
            raise ValueError("Conflicting search outcomes for one physical state and target set")
        physical.setdefault(key, row)  # Figure 3 uses the first archived action per combination.
    weights = [row["J0"] - row["Jreference"] for row in rows]
    if any(weight <= 0 for weight in weights):
        raise ValueError("Every recovery denominator must be positive")
    differences = [row["target_only_recovery"] - row["best_tested_recovery"] for row in rows]
    names = sorted(cases)
    cluster_sums = {name: sum(row["target_only_recovery"] - row["best_tested_recovery"]
                              for row in cases[name]) for name in names}
    rng = random.Random(20261104)
    draws = []
    for _ in range(100_000):
        selected = rng.choices(names, k=len(names))
        draws.append(sum(cluster_sums[name] for name in selected) /
                     sum(len(cases[name]) for name in selected))
    draws.sort()
    bins = {}
    for label, lo, hi in (("[0,0.25)", 0, .25), ("[0.25,0.5)", .25, .5)):
        errors = [row["signed_log_error"] for row in rows if lo <= row["target_f1"] < hi]
        if errors:
            quantiles = statistics.quantiles(errors, n=100, method="inclusive")
            bins[label] = {"n": len(errors), "mean": statistics.fmean(errors),
                           "quantiles": dict(zip(("Q10", "Q25", "Q50", "Q75", "Q90"),
                                                 (quantiles[i - 1] for i in (10, 25, 50, 75, 90))))}
    absolute_errors = [abs(row["signed_log_error"]) for row in rows]
    return {
        "action_weighted_median": {name: statistics.median(row[field] for row in rows)
                                   for name, field in fields.items()},
        "pooled_loss_recovery": {name: sum(weight * row[field] for weight, row in zip(weights, rows)) /
                                 sum(weights) for name, field in fields.items()},
        "equal_fault_mean": {name: statistics.fmean(statistics.fmean(row[field] for row in group)
                                                   for group in cases.values())
                             for name, field in fields.items()},
        "unique_state_target_mean_search": statistics.fmean(
            row["best_tested_recovery"] for row in physical.values()),
        "physical_curve_rows": list(physical.values()),
        "physical_curve_before_search": "First archived action for each physical state and target set",
        "paired_target_minus_search": {
            "mean": statistics.fmean(differences),
            "positive_tie_negative": [sum(value > 0 for value in differences),
                                      sum(value == 0 for value in differences),
                                      sum(value < 0 for value in differences)],
            "fault_cluster_percentile_95": [draws[2500], draws[97500]],
            "fault_cases": len(cases), "resamples": len(draws), "seed": 20261104,
            "interpretation": "Descriptive fault-cluster resampling of the eight designed cases, not a population confidence interval",
            "leave_one_fault_out_mean": {
                name: statistics.fmean(row["target_only_recovery"] - row["best_tested_recovery"]
                                       for row in rows if row["case"] != name) for name in names}},
        "signed_log_error_by_target_f1": bins,
        "absolute_log_error": {"mean": statistics.fmean(absolute_errors),
                               "median": statistics.median(absolute_errors)},
        "multipliers_closer_than_no_change": sum(
            abs(row["signed_log_error"]) < abs(math.log(row["reference_multiplier"])) for row in rows),
    }


def search_fixed_targets(*, actions: str = "archived", reexecute: bool = False) -> dict:
    """Search 25 log grid points and three local refinements per unique state and targets."""
    from repro.counterfactual import execute_action, reference_action
    from repro.score import recovery

    if actions == "archived":
        path = ROOT / "data" / "actions" / "fixed_target_search.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing fixed-target search archive: {path}")
        archive = read(path)
        if len(archive["actions"]) != 54:
            raise ValueError("Expected all 54 archived actions")
        output_rows = []
        solved = {}
        for item in archive["actions"]:
            points = item["grid"] + item["refinement"]
            if len(item["grid"]) != 25 or len(item["refinement"]) != 3:
                raise ValueError("Expected 25 grid and 3 refinement points")
            best = max(point["recovery"] for point in points)
            if reexecute:
                target_key = tuple(sorted(tuple(pair) for pair in item["action"]["target_od_pairs"]))
                key = (item["source_state"], target_key)
                if key not in solved:
                    scenario = ROOT / "data" / "studies" / "fixed_target_search" / item["source_state"]
                    truth = read(scenario / "ground_truth.json")
                    j0 = execute_action(scenario, {"intervention_type": "none"},
                                        max_iterations=200000)["loss"]
                    jref = execute_action(scenario, reference_action(truth),
                                          max_iterations=200000)["loss"]
                    measured = []
                    for point in points:
                        candidate = {**item["action"], "intervention_magnitude": point["multiplier"]}
                        j = execute_action(scenario, candidate, max_iterations=200000)["loss"]
                        measured.append(recovery(j0, j, jref))
                    solved[key] = measured
                measured = solved[key]
                best = max(measured)
            truth = read(ROOT / "data" / "studies" / "fixed_target_search" /
                         item["source_state"] / "ground_truth.json")
            reference_multiplier = 1 / float(truth["magnitude"])
            proposed_multiplier = float(item["action"]["intervention_magnitude"])
            output_rows.append({"model": item["model"], "case": item["case"],
                                "source_state": item["source_state"],
                                "target_od_pairs": item["action"]["target_od_pairs"],
                                "target_f1": target_f1(item["action"], truth),
                                "proposed_multiplier": proposed_multiplier,
                                "reference_multiplier": reference_multiplier,
                                "signed_log_error": math.log(proposed_multiplier / reference_multiplier),
                                "J0": item["J0"], "Jreference": item["Jreference"],
                                "original_recovery": item["original_recovery"],
                                "multiplier_only_recovery": item["multiplier_only_recovery"],
                                "best_tested_recovery": best,
                                "target_only_recovery": item["target_only_recovery"],
                                "both_reference_recovery": 1.0})
        means = {name: statistics.fmean(row[field] for row in output_rows) for name, field in
                 (("proposed", "original_recovery"),
                  ("replace_update", "multiplier_only_recovery"),
                  ("tune_update", "best_tested_recovery"),
                  ("replace_targets", "target_only_recovery"))}
        document = {"actions": len(output_rows),
                    "unique_state_target_sets": archive["physical_state_target_sets"],
                    "points_per_curve": archive["points_per_curve"],
                    "action_rows": output_rows, "action_weighted_mean": means,
                    **summarize_fixed_targets(output_rows),
                    "scoring": "search-point simulator reexecution with archived component controls" if reexecute else "archived point re-selection"}
        folder = "reexecuted_fixed_target_search" if reexecute else "archived_fixed_target_search"
        save(RUNS / folder / "analysis.json", document)
        return document

    selected = []
    for study in ("fixed_evidence", "feedback"):
        study = f"archived_{study}" if actions == "archived" else study
        path = RUNS / study / "analysis.json"
        if path.exists():
            selected.extend(read(path).get("rows", []))
    selected = [r for r in selected if r.get("fault") in
                {"demand_deficit", "demand_surplus"} and
                r.get("action", {}).get("intervention_type") == "scale_od" and
                r.get("action", {}).get("target_od_pairs")]
    groups = defaultdict(list)
    for row in selected:
        targets = tuple(sorted({tuple(map(int, x)) for x in row["action"]["target_od_pairs"]}))
        groups[(row["source_case"], targets)].append(row)
    results = []
    baseline = {}
    grid = [math.exp(math.log(.2) + i * (math.log(8.) - math.log(.2)) / 24)
            for i in range(25)]
    for (source, _), group_actions in groups.items():
        original = group_actions[0]["action"]
        scenario = local(source)
        if source not in baseline:
            reference = reference_action(read(scenario / "ground_truth.json"))
            j0 = execute_action(scenario, {"intervention_type": "none"},
                                max_iterations=200000)["loss"]
            j_star = execute_action(scenario, reference, max_iterations=200000)["loss"]
            baseline[source] = (j0, j_star, reference)
        j0, j_star, reference = baseline[source]

        def rate(action: dict) -> float:
            loss = execute_action(scenario, action, max_iterations=200000)["loss"]
            return recovery(j0, loss, j_star)

        values = []
        for factor in grid:
            candidate = {**original, "intervention_magnitude": factor}
            values.append((factor, rate(candidate)))
        best = max(range(len(values)), key=lambda i: values[i][1])
        low = grid[max(0, best - 1)]
        high = grid[min(24, best + 1)]
        refinements = [math.exp(math.log(low) + j * (math.log(high) - math.log(low)) / 4)
                       for j in (1, 2, 3)]
        for factor in refinements:
            candidate = {**original, "intervention_magnitude": factor}
            values.append((factor, rate(candidate)))
        optimum = max(values, key=lambda x: x[1])
        proposed = [rate(item["action"]) for item in group_actions]
        inverse_on_proposed = {**original, "intervention_magnitude":
                               reference["intervention_magnitude"]}
        replaced_update = rate(inverse_on_proposed)
        replaced_targets = [rate({**item["action"],
                            "target_od_pairs": reference["target_od_pairs"]})
                            for item in group_actions]
        results.append({"source_case": source, "targets": original["target_od_pairs"],
                        "action_count": len(group_actions), "tested": values,
                        "best_multiplier": optimum[0], "best_recovery": optimum[1],
                        "proposed_recovery": proposed,
                        "reference_update_on_proposed_targets": replaced_update,
                        "proposed_updates_on_reference_targets": replaced_targets})
    action_values = {
        "proposed": [value for row in results for value in row["proposed_recovery"]],
        "replace_update": [row["reference_update_on_proposed_targets"]
                           for row in results for _ in row["proposed_recovery"]],
        "tune_update": [row["best_recovery"]
                        for row in results for _ in row["proposed_recovery"]],
        "replace_targets": [value for row in results
                            for value in row["proposed_updates_on_reference_targets"]],
    }
    document = {
        "actions": len(selected), "unique_state_target_sets": len(results), "rows": results,
        "action_weighted_mean": {key: statistics.fmean(values) if values else None
                                 for key, values in action_values.items()},
        "target_set_weighted_mean": {
            "first_proposed": statistics.fmean(row["proposed_recovery"][0] for row in results)
                              if results else None,
            "tune_update": statistics.fmean(row["best_recovery"] for row in results)
                           if results else None,
        },
    }
    output = "archived_fixed_target_search" if actions == "archived" else "fixed_target_search"
    save(RUNS / output / "analysis.json", document)
    return document


def archived_episode_scores(study: str) -> dict:
    """Aggregate recorded recognition and outcome scores without a new assignment."""
    if study not in {"survey", "ladder"}:
        raise ValueError(study)
    expected = 77 if study == "survey" else 215
    source = ROOT / "data" / "actions" / f"{study}_outcomes.json"
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = read(source)["rows"]
    keys = ({(row["model"], row["series"]) for row in rows} if study == "survey" else
            {(row["model"], row["series"], row["rung"]) for row in rows})
    if len(rows) != expected or len(keys) != expected:
        raise ValueError(f"Incomplete {study} outcome archive")
    if study == "survey":
        numeric = sum(row["score"]["raw_outcome_recovery"] is not None for row in rows)
        recognized = sum(row["score"]["causal_action_gate"] == 1 for row in rows)
    else:
        numeric = sum(row["recovery"] is not None for row in rows)
        recognized = sum(row["recognition"] == 1 for row in rows)
    summary = {"episodes": len(rows), "numeric_episodes": numeric,
               "recognized": recognized}
    document = {"study": study, "scoring": "archived episode scores",
                "completed": len(rows), "planned": len(rows), "rows": rows,
                "summary": summary}
    save(RUNS / f"archived_{study}" / "analysis.json", document)
    return document


def multiround() -> dict:
    """Re-score saved link-flow vectors for the two-city component study."""
    from repro.score import loss_from_saved_flows, recovery

    result = {}
    for city in ("sioux", "anaheim"):
        archive = read(ROOT / "data" / "actions" / f"multiround_{city}.json")
        rows = []
        for slot in archive["slots"]:
            case = archive["cases"][slot["case"]]
            losses = {}
            for panel in ("A", "B"):
                losses[panel] = {cell: loss_from_saved_flows(
                    archive["flows"][flow_id], case["sensors"], archive["panels"][panel])
                    for cell, flow_id in slot["flow_ids"].items()}
            b = losses["B"]
            if b["J0"] == b["Jref"]:
                raise ValueError(f"Zero recovery denominator in {slot['slot']}: {b}")
            rates = {cell: recovery(b["J0"], b[cell], b["Jref"])
                     for cell in ("R00", "R01", "R10")}
            rates["R11"] = recovery(b["J0"], b["Jref"], b["Jref"])
            rows.append({"slot": slot["slot"], "case": slot["case"],
                         "model": slot["slot"].split("-")[-2],
                         "round": int(slot["slot"].split("-")[-1][1:]),
                         "R": rates, "losses": losses,
                         "D": rates["R10"] - rates["R01"]})
        values = [row["D"] for row in rows]
        means = [statistics.fmean(row["D"] for row in rows if row["round"] == r)
                 for r in range(1, 9)]
        assert len(rows) == 192 and all(sum(row["round"] == r for row in rows) == 24
                                        for r in range(1, 9))
        half = 2.364624251 * statistics.stdev(means) / math.sqrt(8)
        result[city] = {"n": len(rows), "mean_D": statistics.fmean(values),
                        "median_D": statistics.median(values),
                        "positive_tie_negative": [sum(v > 1e-8 for v in values),
                                                  sum(abs(v) <= 1e-8 for v in values),
                                                  sum(v < -1e-8 for v in values)],
                        "round_mean_CI95": [statistics.fmean(means) - half,
                                            statistics.fmean(means) + half],
                        "round_means": means, "rows": rows}
    save(RUNS / "multiround_traffic" / "analysis.json", result)
    return result


def multiround_solve(city: str, slot_id: str) -> dict:
    """Re-execute one saved action from frozen inputs with the bundled solver."""
    from repro.counterfactual import execute_action
    from repro.score import loss_from_saved_flows

    if city not in {"sioux", "anaheim"}:
        raise ValueError("Choose sioux or anaheim")
    archive = read(ROOT / "data" / "actions" / f"multiround_{city}.json")
    matches = [row for row in archive["slots"] if row["slot"] == slot_id]
    if len(matches) != 1:
        raise ValueError(f"Missing or repeated slot: {slot_id}")
    row = matches[0]
    case = ROOT / "data" / "studies" / "traffic_multiround" / city / row["case"]
    if not case.is_dir():
        raise FileNotFoundError(case)
    result = execute_action(case, row["action"], max_iterations=100000,
                            sensor_ids=archive["panels"]["B"])
    with Path(result["flows"]).open(encoding="utf-8", newline="") as handle:
        import csv
        flow_rows = [[int(item["from_node_id"]), int(item["to_node_id"]), float(item["flow"])]
                     for item in csv.DictReader(handle)]
    expected = loss_from_saved_flows(
        archive["flows"][row["flow_ids"]["R00"]],
        archive["cases"][row["case"]]["sensors"], archive["panels"]["B"])
    observed = loss_from_saved_flows(
        flow_rows, archive["cases"][row["case"]]["sensors"], archive["panels"]["B"])
    document = {"city": city, "slot": slot_id, "archived_B_loss": expected,
                "reexecuted_B_loss": observed, "absolute_difference": abs(observed - expected),
                "converged": result["converged"], "iterations": result["iterations"]}
    save(RUNS / "multiround_solve" / f"{slot_id}.json", document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("survey", "fixed_evidence", "ladder",
                                               "analyze", "components", "target_search",
                                               "multiround", "multiround_solve"))
    parser.add_argument("--study", choices=("survey", "fixed_evidence", "ladder"))
    parser.add_argument("--model")
    parser.add_argument("--city", choices=("sioux", "anaheim"))
    parser.add_argument("--slot")
    parser.add_argument("--actions", choices=("live", "archived"), default="archived")
    parser.add_argument("--reexecute", action="store_true",
                        help="Re-execute archived survey or fixed-target search with the bundled solver")
    args = parser.parse_args()
    if args.operation in {"survey", "fixed_evidence", "ladder"}:
        if args.operation in {"survey", "ladder"} and args.actions == "archived" and not args.reexecute:
            print(archived_episode_scores(args.operation)["completed"])
        else:
            run(args.operation, args.model, actions=args.actions)
    elif args.operation == "analyze":
        if not args.study:
            parser.error("analyze requires --study")
        if args.study in {"survey", "ladder"} and args.actions == "archived" and not args.reexecute:
            print(archived_episode_scores(args.study)["completed"])
        else:
            print(analyze(args.study, actions=args.actions)["completed"])
    elif args.operation == "components":
        print(components(actions=args.actions)["eligible"])
    elif args.operation == "multiround":
        print({city: row["mean_D"] for city, row in multiround().items()})
    elif args.operation == "multiround_solve":
        if not args.city or not args.slot:
            parser.error("multiround_solve requires --city and --slot")
        print(multiround_solve(args.city, args.slot))
    else:
        print(search_fixed_targets(actions=args.actions, reexecute=args.reexecute)["unique_state_target_sets"])


if __name__ == "__main__":
    main()
