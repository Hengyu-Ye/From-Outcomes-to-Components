"""Two-city OD-list candidate construction and A-to-B execution preview.

Archived replay uses the saved actions and complete assignment flow vectors.
It makes no provider request or traffic assignment call.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import math
import random
import statistics
from functools import lru_cache
from pathlib import Path

from .common import ROOT, RUNS, read, save
from repro.score import loss_from_saved_flows, recovery

CITIES = ("sioux", "anaheim")
METHODS = ("original", "cross", "midpoint", "scalar")
OUTPUT = RUNS / "preview"
T95_DF3 = 3.182446305
SCALAR_FACTORS = (1 / math.sqrt(2), math.sqrt(2))


@lru_cache(maxsize=2)
def source(city: str) -> tuple[dict, dict]:
    if city not in CITIES:
        raise ValueError(f"Unknown city {city}")
    traffic = read(ROOT / "data" / "actions" / f"multiround_{city}.json")
    pairs = read(ROOT / "data" / "actions" / f"preview_{city}.json")["pairs"]
    if len(pairs) != 96 or len({pair["pair_id"] for pair in pairs}) != 96:
        raise ValueError(f"Incomplete OD-list archive for {city}")
    return traffic, {pair["pair_id"]: pair for pair in pairs}


def schedule(city: str | None = None) -> list[dict]:
    cells = []
    for city_name in (city,) if city else CITIES:
        _, pairs = source(city_name)
        for pair_id, pair in sorted(pairs.items()):
            cells.append({"city": city_name, "pair_id": pair_id,
                          "condition": pair["condition"], "model": pair["model"],
                          "rounds": pair["rounds"]})
    return cells


def proposal(cell: dict) -> dict:
    _, pairs = source(cell["city"])
    pair = pairs[cell["pair_id"]]
    row = {**cell, "actions": pair["actions"]}
    save(OUTPUT / cell["city"] / "proposals" / f"{cell['pair_id']}.json", row)
    return row


def propose(city: str | None = None) -> None:
    for cell in schedule(city):
        proposal(cell)


def candidates(cell: dict) -> tuple[dict, dict]:
    _, pairs = source(cell["city"])
    pair = pairs[cell["pair_id"]]
    first, second = pair["actions"]["original_1"], pair["actions"]["original_2"]
    a, _, _ = _losses(cell, "A", validate_recorded=False)
    anchor = first if a["original_1"] <= a["original_2"] else second
    midpoint = math.sqrt(float(first["intervention_magnitude"]) *
                         float(second["intervention_magnitude"]))
    built = {
        "original_1": copy.deepcopy(first), "original_2": copy.deepcopy(second),
        "cross_12": {**copy.deepcopy(first), "intervention_magnitude": second["intervention_magnitude"]},
        "cross_21": {**copy.deepcopy(second), "intervention_magnitude": first["intervention_magnitude"]},
        "midpoint_1": {**copy.deepcopy(first), "intervention_magnitude": midpoint},
        "midpoint_2": {**copy.deepcopy(second), "intervention_magnitude": midpoint},
        "scalar_lower": {**copy.deepcopy(anchor), "intervention_magnitude":
                         max(.2, min(8., anchor["intervention_magnitude"] * SCALAR_FACTORS[0]))},
        "scalar_upper": {**copy.deepcopy(anchor), "intervention_magnitude":
                         max(.2, min(8., anchor["intervention_magnitude"] * SCALAR_FACTORS[1]))},
    }
    sets = {"original": ["original_1", "original_2"],
            "cross": ["original_1", "original_2", "cross_12", "cross_21"],
            "midpoint": ["original_1", "original_2", "midpoint_1", "midpoint_2"],
            "scalar": ["original_1", "original_2", "scalar_lower", "scalar_upper"]}
    if built != pair["actions"] or any(sets[m] != pair["methods"][m]["candidate_labels"]
                                        for m in METHODS):
        raise ValueError(f"Archived candidates do not follow fixed construction: {cell['pair_id']}")
    base_path = ROOT / "data" / "studies" / "traffic_multiround" / cell["city"] / pair["case"] / "demand.csv"
    with base_path.open(encoding="utf-8", newline="") as handle:
        base = list(csv.DictReader(handle))
    for label, action in built.items():
        materialized = list(csv.DictReader(io.StringIO(pair["candidate_demand_csv"][label])))
        if len(materialized) != len(base):
            raise ValueError(f"Candidate input has wrong OD row count: {cell['pair_id']} {label}")
        targets = {tuple(map(int, p)) for p in action["target_od_pairs"]}
        factor = float(action["intervention_magnitude"])
        for before, after in zip(base, materialized):
            key = (int(before["o_zone_id"]), int(before["d_zone_id"]))
            expected = float(before["volume"]) * (factor if key in targets else 1.)
            if key != (int(after["o_zone_id"]), int(after["d_zone_id"])) or not math.isclose(
                    expected, float(after["volume"]), rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError(f"Candidate OD input differs from action: {cell['pair_id']} {label}")
    return built, sets


def _losses(cell: dict, panel: str, *, validate_recorded: bool = True) -> tuple[dict[str, float], float, float]:
    traffic, pairs = source(cell["city"])
    pair = pairs[cell["pair_id"]]
    sensors = traffic["cases"][pair["case"]]["sensors"]
    ids = traffic["panels"][panel]
    values = {label: loss_from_saved_flows(flow, sensors, ids)
              for label, flow in pair["candidate_flows"].items()}
    controls = {key: loss_from_saved_flows(
        traffic["flows"][flow_id], sensors, ids)
        for key, flow_id in pair["control_flow_ids"].items()}
    if validate_recorded:
        for label, value in values.items():
            recorded = pair["candidate_recorded_J"][label][panel]
            if not math.isclose(value, recorded, rel_tol=1e-8, abs_tol=1e-8):
                raise ValueError(f"Flow/recorded-loss disagreement: {cell['pair_id']} {label} {panel}")
    return values, controls["J0"], controls["Jref"]


def select(cell: dict) -> dict:
    proposal_path = OUTPUT / cell["city"] / "proposals" / f"{cell['pair_id']}.json"
    if not proposal_path.is_file():
        raise FileNotFoundError(f"Run preview propose first: {proposal_path}")
    _, sets = candidates(cell)
    losses, j0, jref = _losses(cell, "A")
    chosen = {method: min(labels, key=lambda label: losses[label])
              for method, labels in sets.items()}
    row = {**cell, "candidate_sets": sets, "candidate_A_losses": losses,
           "A_controls": {"J0": j0, "Jref": jref}, "chosen": chosen}
    save(OUTPUT / cell["city"] / "choices" / f"{cell['pair_id']}.json", row)
    return row


def select_all(city: str | None = None) -> None:
    for cell in schedule(city):
        select(cell)


def evaluate(cell: dict) -> dict:
    choice_path = OUTPUT / cell["city"] / "choices" / f"{cell['pair_id']}.json"
    if not choice_path.is_file():
        raise FileNotFoundError(f"Run preview select first: {choice_path}")
    selection = read(choice_path)
    losses, j0, jref = _losses(cell, "B")
    rates = {method: recovery(j0, losses[label], jref)
             for method, label in selection["chosen"].items()}
    row = {**cell, "chosen": selection["chosen"], "candidate_B_losses": losses,
           "B_controls": {"J0": j0, "Jref": jref}, "recovery": rates}
    save(OUTPUT / cell["city"] / "evaluations" / f"{cell['pair_id']}.json", row)
    return row


def evaluate_all(city: str | None = None) -> None:
    for cell in schedule(city):
        evaluate(cell)


def _quantile(ordered: list[float], p: float) -> float:
    position = (len(ordered) - 1) * p
    lower, upper = math.floor(position), math.ceil(position)
    return (ordered[lower] if lower == upper else
            ordered[lower] * (upper - position) + ordered[upper] * (position - lower))


def _paired_interval(city: str, rows: list[dict], pairs: dict,
                     left: str, right: str) -> dict:
    differences = [row["recovery"][left] - row["recovery"][right] for row in rows]
    round_means = [statistics.fmean(row["recovery"][left] - row["recovery"][right]
                                    for row in rows if row["rounds"] == [start, start + 1])
                   for start in (1, 3, 5, 7)]
    mean = statistics.fmean(differences)
    half = T95_DF3 * statistics.stdev(round_means) / 2
    support_totals = {}
    for row, gain in zip(rows, differences):
        case = pairs[row["pair_id"]]["case"]
        support = case.rsplit("_", 1)[0] if city == "anaheim" else case
        total, n = support_totals.get(support, (0., 0))
        support_totals[support] = (total + gain, n + 1)
    supports = sorted(support_totals)
    rng = random.Random(20261106)
    draws = []
    for _ in range(10000):
        sample = [rng.choice(supports) for _ in supports]
        draws.append(sum(support_totals[s][0] for s in sample) /
                     sum(support_totals[s][1] for s in sample))
    draws.sort()
    return {"mean": mean, "positive_tie_negative": [sum(v > 1e-8 for v in differences),
                                                    sum(abs(v) <= 1e-8 for v in differences),
                                                    sum(v < -1e-8 for v in differences)],
            "four_pair_round_means": round_means,
            "pair_round_CI95": [statistics.fmean(round_means) - half,
                                statistics.fmean(round_means) + half],
            "physical_support_blocks": len(supports),
            "support_block_resample_percentile_95_sensitivity":
                [_quantile(draws, .025), _quantile(draws, .975)]}


@lru_cache(maxsize=16)
def _positive_demand_pairs(city: str, case: str) -> set[tuple[int, int]]:
    path = ROOT / "data" / "studies" / "traffic_multiround" / city / case / "demand.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return {(int(row["o_zone_id"]), int(row["d_zone_id"]))
                for row in csv.DictReader(handle) if float(row["volume"]) > 0}


def _mechanism(city: str, rows: list[dict], pairs: dict) -> dict:
    same_targets = cross_beats_both = selected_cross = cross_adds_input = 0
    for row in rows:
        pair = pairs[row["pair_id"]]
        first, second = pair["actions"]["original_1"], pair["actions"]["original_2"]
        positive = _positive_demand_pairs(city, pair["case"])
        first_support = {tuple(p) for p in first["target_od_pairs"]} & positive
        second_support = {tuple(p) for p in second["target_od_pairs"]} & positive
        same_targets += first_support == second_support
        scores = {label: recovery(row["B_controls"]["J0"], loss,
                                  row["B_controls"]["Jref"])
                  for label, loss in row["candidate_B_losses"].items()}
        cross_beats_both += max(scores["cross_12"], scores["cross_21"]) > (
            max(scores["original_1"], scores["original_2"]) + 1e-8)
        selected_cross += row["chosen"]["cross"] in {"cross_12", "cross_21"}
        demands = pair["candidate_demand_csv"]
        cross_adds_input += len({demands[label] for label in pair["methods"]["cross"]["candidate_labels"]}) > len(
            {demands[label] for label in pair["methods"]["original"]["candidate_labels"]})
    return {"same_positive_demand_targets": same_targets,
            "cross_candidate_beats_both_originals_on_B": cross_beats_both,
            "A_selects_cross_candidate": selected_cross,
            "cross_adds_distinct_physical_input": cross_adds_input}


@lru_cache(maxsize=16)
def _affected_support(city: str, case: str) -> frozenset[tuple[int, int]]:
    path = ROOT / "data" / "studies" / "traffic_multiround" / city / case
    truth = read(path / "ground_truth.json")
    support = frozenset(tuple(map(int, pair)) for pair in truth["target_od_pairs"])
    affected = support & _positive_demand_pairs(city, case)
    if not affected:
        raise ValueError(f"Empty physical affected-OD support: {city} {case}")
    return affected


def _pair_difference(rows: list[dict], left: str, right: str) -> dict:
    values = [row["recovery"][left] - row["recovery"][right] for row in rows]
    return {"n": len(values), "mean": statistics.fmean(values),
            "positive_zero_negative": [sum(v > 1e-8 for v in values),
                                       sum(abs(v) <= 1e-8 for v in values),
                                       sum(v < -1e-8 for v in values)]}


def _condition_sensitivity(city: str, rows: list[dict], pairs: dict) -> dict:
    support_for = {}
    for pair in pairs.values():
        condition = pair["condition"]
        support = _affected_support(city, pair["case"])
        if condition in support_for and support_for[condition] != support:
            raise ValueError(f"Inconsistent physical support for {city} {condition}")
        support_for[condition] = support
    supports = sorted(set(support_for.values()), key=lambda s: (len(s), sorted(s)))
    support_ids = {support: f"support_{index + 1}" for index, support in enumerate(supports)}
    conditions = sorted(support_for)
    condition_rows = {}
    for condition in conditions:
        sample = [row for row in rows if row["condition"] == condition]
        condition_rows[condition] = {
            "n": len(sample), "support_group": support_ids[support_for[condition]],
            "cross_minus_original": _pair_difference(sample, "cross", "original"),
            "cross_minus_midpoint": _pair_difference(sample, "cross", "midpoint"),
            "leave_condition_out": {
                "cross_minus_original": _pair_difference(
                    [row for row in rows if row["condition"] != condition], "cross", "original"),
                "cross_minus_midpoint": _pair_difference(
                    [row for row in rows if row["condition"] != condition], "cross", "midpoint")}}
    support_rows = {}
    for support in supports:
        labels = [condition for condition in conditions if support_for[condition] == support]
        group = [row for row in rows if row["condition"] in labels]
        rest = [row for row in rows if row["condition"] not in labels]
        support_rows[support_ids[support]] = {
            "conditions": labels, "affected_positive_demand_OD_pairs": len(support),
            "n": len(group),
            "cross_minus_original": _pair_difference(group, "cross", "original"),
            "cross_minus_midpoint": _pair_difference(group, "cross", "midpoint"),
            "leave_support_out": {
                "cross_minus_original": _pair_difference(rest, "cross", "original"),
                "cross_minus_midpoint": _pair_difference(rest, "cross", "midpoint")}}
    by_model_condition = {}
    for model in sorted({row["model"] for row in rows}):
        for condition in conditions:
            sample = [row for row in rows if row["model"] == model and row["condition"] == condition]
            by_model_condition[f"{model}:{condition}"] = {
                "cross_minus_original": _pair_difference(sample, "cross", "original"),
                "cross_minus_midpoint": _pair_difference(sample, "cross", "midpoint")}
    return {"condition_unit": "12 proposal pairs per condition",
            "support_unit": "actual affected positive-demand OD set; both Anaheim intensities share one support",
            "overall": {"cross_minus_original": _pair_difference(rows, "cross", "original"),
                        "cross_minus_midpoint": _pair_difference(rows, "cross", "midpoint")},
            "conditions": condition_rows, "support_groups": support_rows,
            "model_by_condition": by_model_condition}


def _no_change_sensitivity(city: str, rows: list[dict], choices: dict) -> dict:
    records = []
    for row in rows:
        choice = choices[row["pair_id"]]
        if choice["chosen"] != row["chosen"]:
            raise ValueError(f"Selection/evaluation mismatch: {row['pair_id']}")
        a_losses = choice["candidate_A_losses"]
        selected = {}
        rates = {}
        for method in METHODS:
            labels = [*choice["candidate_sets"][method], "no_change"]
            selected[method] = min(labels, key=lambda label: (
                choice["A_controls"]["J0"] if label == "no_change" else a_losses[label]))
            rates[method] = (0. if selected[method] == "no_change" else recovery(
                row["B_controls"]["J0"],
                row["candidate_B_losses"][selected[method]],
                row["B_controls"]["Jref"]))
        records.append({"pair_id": row["pair_id"], "chosen": selected, "recovery": rates})
    methods = {}
    for method in METHODS:
        values = [record["recovery"][method] for record in records]
        methods[method] = {"n": len(values), "mean": statistics.fmean(values),
                           "median": statistics.median(values),
                           "selected_no_change": sum(record["chosen"][method] == "no_change"
                                                     for record in records),
                           "B_positive_zero_negative": [sum(v > 1e-8 for v in values),
                                                        sum(abs(v) <= 1e-8 for v in values),
                                                        sum(v < -1e-8 for v in values)]}
    return {"selection": "Add no-change with A loss J0 to each candidate set; keep originals first on exact ties",
            "evaluation": "No-change has B recovery zero; all other B losses are archived vector scores",
            "methods": methods,
            "cross_minus_original": _pair_difference(records, "cross", "original"),
            "cross_minus_midpoint": _pair_difference(records, "cross", "midpoint")}


def analyze(city: str | None = None) -> dict:
    result = {}
    for city_name in (city,) if city else CITIES:
        rows = []
        for cell in schedule(city_name):
            path = OUTPUT / city_name / "evaluations" / f"{cell['pair_id']}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Incomplete preview replay: {path}")
            rows.append(read(path))
        methods = {}
        _, pairs = source(city_name)
        choices = {}
        for row in rows:
            choice_path = OUTPUT / city_name / "choices" / f"{row['pair_id']}.json"
            if not choice_path.is_file():
                raise FileNotFoundError(f"Incomplete preview selection: {choice_path}")
            choices[row["pair_id"]] = read(choice_path)
        for method in METHODS:
            values = [row["recovery"][method] for row in rows]
            distinct = [len({pairs[row["pair_id"]]["candidate_demand_csv"][label]
                             for label in pairs[row["pair_id"]]["methods"][method]["candidate_labels"]})
                        for row in rows]
            if any(count != pairs[row["pair_id"]]["methods"][method]["recorded_distinct_physical_inputs"]
                   for row, count in zip(rows, distinct)):
                raise ValueError(f"Distinct physical input count disagrees for {city_name} {method}")
            methods[method] = {"mean": statistics.fmean(values),
                               "median": statistics.median(values),
                               "positive": sum(v > 1e-8 for v in values),
                               "B_positive_zero_negative": [sum(v > 1e-8 for v in values),
                                                            sum(abs(v) <= 1e-8 for v in values),
                                                            sum(v < -1e-8 for v in values)],
                               "nominal_slots": 2 if method == "original" else 4,
                               "mean_distinct_physical_inputs": statistics.fmean(distinct)}
        result[city_name] = {"pairs": len(rows), "methods": methods,
                             "mechanism": _mechanism(city_name, rows, pairs),
                             "condition_sensitivity": _condition_sensitivity(city_name, rows, pairs),
                             "no_change_sensitivity": _no_change_sensitivity(city_name, rows, choices),
                             "cross_minus_original": _paired_interval(city_name, rows, pairs, "cross", "original"),
                             "midpoint_minus_original": _paired_interval(city_name, rows, pairs, "midpoint", "original"),
                             "scalar_minus_original": _paired_interval(city_name, rows, pairs, "scalar", "original")}
    save(OUTPUT / "analysis.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("propose", "select", "evaluate", "analyze"))
    parser.add_argument("--city", choices=CITIES)
    args = parser.parse_args()
    if args.operation == "propose":
        propose(args.city)
    elif args.operation == "select":
        select_all(args.city)
    elif args.operation == "evaluate":
        evaluate_all(args.city)
    else:
        print({city: item["methods"]["cross"]["mean"]
               for city, item in analyze(args.city).items()})


if __name__ == "__main__":
    main()
