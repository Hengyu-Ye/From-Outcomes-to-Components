"""Second-chance, scalar, and localized execution-feedback revisions.

Every revision sees the same unchanged initial scenario. A revised action is
executed independently, never applied after the preceding action.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from .common import ROOT, RUNS, client, local, name, pair_f1, read, relative, save

MODELS = ("kimi-k3", "z-ai/glm-5.3-flash", "deepseek-flash")
CASES = ("surplus_two_origins", "surplus_five_origins",
         "deficit_two_origins", "deficit_three_origins")
BRANCHES = ("second_chance", "scalar", "localized")
OUTPUT = RUNS / "feedback"


def source(case: str) -> Path:
    path = ROOT / "data" / "studies" / "demand_repairs" / case
    if not (path / "ground_truth.json").exists():
        raise FileNotFoundError(f"Bundled feedback case is missing: {path}")
    return path


def cell_folder(model: str, case: str, actions: str = "live") -> Path:
    root = RUNS / "archived_feedback" if actions == "archived" else OUTPUT
    return root / name(model) / case


def archived_action(model: str, case: str, branch: str) -> dict | None:
    rows = read(ROOT / "data" / "actions" / "feedback.json")["rows"]
    return next((r["action"] for r in rows if (r["model"], r["case"], r["branch"]) ==
                 (model, case, branch)), None)


def initial(model: str, case: str, actions: str = "live") -> dict:
    from repro.agent import run_agent
    from repro.counterfactual import copy_case, score_action

    folder = cell_folder(model, case, actions)
    result = folder / "initial.json"
    if result.exists():
        return read(result)
    scenario = folder / "initial_scenario"
    case_source = source(case)
    if not scenario.exists():
        copy_case(case_source, scenario)
    packet = read(case_source / "evidence.json")
    if actions == "archived":
        action = archived_action(model, case, "initial")
        if action is None:
            raise ValueError(f"No archived initial action for {model} {case}")
        save(scenario / "attribution.json", action)
    else:
        action = run_agent(scenario, client(model, study="feedback"), max_tool_calls=0,
                           max_elapsed_seconds=3600,
                           fixed_state=packet,
                           system_suffix="Return one final repair action using the supplied diagnostic evidence.")
    outcome = score_action(scenario, action)
    row = {"model": model, "case": case, "fault": read(scenario / "ground_truth.json")["fault_class"],
           "scenario": relative(scenario), "source_case": relative(case_source),
           "action": action, "before_loss": outcome["J0"],
           "after_loss": outcome["loss"], "recovery": outcome["recovery"],
           "executed_scenario": relative(Path(outcome["scenario"]))}
    save(result, row)
    return row


def revision_context(initial_row: dict, branch: str) -> dict:
    if branch == "second_chance":
        return {"available_information": "original evidence only",
                "instruction": "Reconsider your initial action once."}
    before = float(initial_row["before_loss"])
    after = float(initial_row["after_loss"])
    context = {"available_information": "one executed action",
               "execution_observation": {"objective": "fixed-panel mean squared GEH",
                                         "direction": "lower is better", "before": before,
                                         "after": after, "decreased": after < before}}
    if branch == "localized":
        from repro.instances import AliasMap
        from repro.tools import run_tool

        executed = local(initial_row["executed_scenario"])
        alias = AliasMap.load(local(initial_row["source_case"]))
        context["post_action_demand_sensor_consistency"] = alias.encode_observation(
            "demand_sensor_consistency", run_tool(executed, "demand_sensor_consistency", {}))
        context["post_action_residual_links"] = alias.encode_observation(
            "link_residual_scan", run_tool(executed, "link_residual_scan", {"top_n": 20}))
    return context


def revise(model: str, case: str, branch: str, actions: str = "live") -> dict:
    from repro.agent import run_agent
    from repro.counterfactual import copy_case, score_action
    from repro.instances import AliasMap

    prior = initial(model, case, actions)
    folder = cell_folder(model, case, actions) / branch
    result = folder / "result.json"
    if result.exists():
        return read(result)
    scenario = folder / "scenario"
    case_source = source(case)
    if not scenario.exists():
        copy_case(case_source, scenario)
    if actions == "archived":
        action = archived_action(model, case, branch)
        if action is None:
            raise ValueError(f"No archived {branch} action for {model} {case}")
        save(scenario / "attribution.json", action)
    else:
        packet = read(case_source / "evidence.json")
        context = revision_context(prior, branch)
        alias = AliasMap.load(case_source)
        packet = {**packet, "initial_action": alias.encode_action(prior["action"]),
                  "revision_context": context}
        action = run_agent(
            scenario, client(model, study="feedback"), max_tool_calls=0,
            max_elapsed_seconds=3600,
            fixed_state=packet,
            system_suffix=("Reconsider the initial action exactly once. You may retain or revise it. "
                           "Use only the supplied evidence. Return one final attribution. "
                           "Each candidate will run from the unchanged initial state."),
        )
    outcome = score_action(scenario, action)
    row = {"model": model, "case": case, "fault": prior["fault"],
           "branch": branch, "scenario": relative(scenario),
           "source_case": relative(case_source), "action": action,
           "recovery": outcome["recovery"], "loss": outcome["loss"],
           "initial_recovery": prior["recovery"]}
    save(result, row)
    return row


def run(model: str | None = None, actions: str = "archived") -> None:
    for chosen_model in MODELS:
        if model is not None and chosen_model != model:
            continue
        for case in CASES:
            initial(chosen_model, case, actions)
            for branch in BRANCHES:
                if actions == "live" or archived_action(chosen_model, case, branch) is not None:
                    revise(chosen_model, case, branch, actions)
            print(f"feedback {chosen_model} {case}", flush=True)


def analyze(actions: str = "archived") -> dict:
    rows = []
    for model in MODELS:
        for case in CASES:
            initial_path = cell_folder(model, case, actions) / "initial.json"
            if not initial_path.exists():
                continue
            prior = read(initial_path)
            truth = read(local(prior["source_case"]) / "ground_truth.json")
            rows.append({**prior, "branch": "initial", "target_f1": pair_f1(prior["action"], truth)})
            for branch in BRANCHES:
                path = cell_folder(model, case, actions) / branch / "result.json"
                if not path.exists():
                    continue
                row = read(path)
                rows.append({**row, "target_f1": pair_f1(row["action"], truth),
                             "same_targets": {tuple(pair) for pair in row["action"].get("target_od_pairs", [])} ==
                             {tuple(pair) for pair in prior["action"].get("target_od_pairs", [])}})
    summary = []
    for branch in ("initial", *BRANCHES):
        sample = [row for row in rows if row["branch"] == branch]
        summary.append({"branch": branch, "n": len(sample),
                        "mean_recovery": statistics.fmean(row["recovery"] for row in sample) if sample else None,
                        "mean_target_f1": statistics.fmean(row["target_f1"] for row in sample) if sample else None,
                        "same_initial_targets": (sum(row["same_targets"] for row in sample)
                                                 if branch != "initial" else None),
                        "improved": (sum(row["recovery"] > row["initial_recovery"] + 1e-12
                                         for row in sample) if branch != "initial" else None)})
    result = {"model_fault_cells": sum(row["branch"] == "initial" for row in rows),
              "planned_model_fault_cells": len(MODELS) * len(CASES), "rows": rows, "summary": summary}
    output = RUNS / "archived_feedback" if actions == "archived" else OUTPUT
    save(output / "analysis.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "analyze"))
    parser.add_argument("--model")
    parser.add_argument("--actions", choices=("live", "archived"), default="archived")
    args = parser.parse_args()
    if args.operation == "run":
        run(args.model, args.actions)
    else:
        print(analyze(args.actions)["model_fault_cells"])


if __name__ == "__main__":
    main()
