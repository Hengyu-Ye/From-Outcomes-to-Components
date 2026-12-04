"""Anonymous TPC-H derived database repair task and component evaluation.

The distributed Parquet file is the perturbed healthy state.  Each execution
plants one fault, applies one repair, and rolls the transaction back.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb

DATA = Path(__file__).resolve().parents[1] / "data" / "transactions.parquet"
DIMENSIONS = {
    "mode_code": tuple(f"M{i:02d}" for i in range(1, 8)),
    "handling_code": tuple(f"H{i:02d}" for i in range(1, 5)),
    "flag_code": tuple(f"F{i:02d}" for i in range(1, 4)),
    "state_code": tuple(f"S{i:02d}" for i in range(1, 3)),
    "period_codes": tuple(f"P{i:02d}" for i in range(1, 8)),
}
COLUMNS = {"amount_value", "adjustment_rate"}
METRICS = ("amount", "adjustment", "adjusted_amount")
GROUPS = {
    "global": (),
    "mode_code": ("mode_code",),
    "handling_code": ("handling_code",),
    "flag_code": ("flag_code",),
    "state_code": ("state_code",),
    "period_code": ("period_code",),
    "mode_period": ("mode_code", "period_code"),
    "handling_flag": ("handling_code", "flag_code"),
    "mode_flag": ("mode_code", "flag_code"),
    "mode_state": ("mode_code", "state_code"),
    "mode_handling_period": ("mode_code", "handling_code", "period_code"),
}
EVIDENCE_GROUPS = {
    "global": (),
    "mode_code": ("mode_code",),
    "handling_code": ("handling_code",),
    "flag_code": ("flag_code",),
    "state_code": ("state_code",),
    "period_code": ("period_code",),
    "mode_period": ("mode_code", "period_code"),
    "handling_period": ("handling_code", "period_code"),
    "flag_period": ("flag_code", "period_code"),
}


def _clause(**constraints: str) -> dict[str, list[str]]:
    return {key: [constraints[key]] if key in constraints else [] for key in DIMENSIONS}


FAULTS = (
    {"name": "amount_increase_mode_flag", "target": _clause(mode_code="M01", flag_code="F03"),
     "plant": {"column": "amount_value", "operator": "multiply", "value": 1.27}},
    {"name": "rate_increase_mode_flag", "target": _clause(mode_code="M04", flag_code="F01"),
     "plant": {"column": "adjustment_rate", "operator": "add", "value": 0.023}},
    {"name": "amount_decrease_handling_flag", "target": _clause(handling_code="H03", flag_code="F02"),
     "plant": {"column": "amount_value", "operator": "multiply", "value": 0.79}},
    {"name": "rate_decrease_handling_flag", "target": _clause(handling_code="H04", flag_code="F03"),
     "plant": {"column": "adjustment_rate", "operator": "add", "value": -0.018}},
    {"name": "amount_increase_mode_handling", "target": _clause(mode_code="M06", handling_code="H02"),
     "plant": {"column": "amount_value", "operator": "multiply", "value": 1.34}},
    {"name": "rate_increase_mode_handling", "target": _clause(mode_code="M03", handling_code="H01"),
     "plant": {"column": "adjustment_rate", "operator": "add", "value": 0.017}},
)


def connect(data: Path = DATA) -> duckdb.DuckDBPyConnection:
    if not data.is_file():
        raise FileNotFoundError(f"Database input missing: {data}")
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE records AS SELECT * FROM read_parquet(?)", [str(data)])
    return con


def reference_update(plant: dict) -> dict:
    value = 1 / plant["value"] if plant["operator"] == "multiply" else -plant["value"]
    return {**plant, "value": value}


def validate_action(action: dict) -> dict:
    if not isinstance(action, dict) or set(action) != {"target", "update", "rationale"}:
        raise ValueError("Action needs exactly target, update, rationale")
    if not isinstance(action["rationale"], str) or not action["rationale"].strip():
        raise ValueError("rationale must be nonempty text")
    target = action["target"]
    if not isinstance(target, dict) or set(target) != {"clauses"}:
        raise ValueError("target needs clauses")
    clauses = target["clauses"]
    if not isinstance(clauses, list) or not 1 <= len(clauses) <= 2:
        raise ValueError("Use one or two OR clauses")
    for clause in clauses:
        if not isinstance(clause, dict) or set(clause) != set(DIMENSIONS):
            raise ValueError("Each clause needs all five predicate dimensions")
        if not any(clause.values()):
            raise ValueError("A clause must constrain at least one dimension")
        for key, allowed in DIMENSIONS.items():
            values = clause[key]
            if not isinstance(values, list) or len(values) != len(set(map(str, values))):
                raise ValueError(f"Invalid {key} list")
            if any(type(value) is not str or value not in allowed for value in values):
                raise ValueError(f"Invalid {key} value")
    update = action["update"]
    if not isinstance(update, dict) or set(update) != {"column", "operator", "value"}:
        raise ValueError("update needs column, operator, value")
    if update["column"] not in COLUMNS or update["operator"] not in ("multiply", "add"):
        raise ValueError("Invalid update field or operator")
    value = update["value"]
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Update value must be finite")
    if update["operator"] == "multiply" and not 0.2 <= value <= 5:
        raise ValueError("Multiplier must be in [0.2, 5]")
    if update["operator"] == "add" and not -0.2 <= value <= 0.2:
        raise ValueError("Additive update must be in [-0.2, 0.2]")
    return action


def predicate_sql(target: dict) -> tuple[str, list[str]]:
    parts, params = [], []
    for clause in target["clauses"]:
        terms = []
        for key, values in clause.items():
            if values:
                column = "period_code" if key == "period_codes" else key
                terms.append(f"{column} IN ({','.join('?' for _ in values)})")
                params.extend(values)
        if not terms:
            raise ValueError("Unconstrained clause")
        parts.append("(" + " AND ".join(terms) + ")")
    return " OR ".join(parts), params


def target_rows(con: duckdb.DuckDBPyConnection, target: dict) -> set[int]:
    where, params = predicate_sql(target)
    return {int(row[0]) for row in con.execute(f"SELECT row_id FROM records WHERE {where}", params).fetchall()}


def apply_update(con: duckdb.DuckDBPyConnection, target: dict, update: dict) -> None:
    where, params = predicate_sql(target)
    symbol = "*" if update["operator"] == "multiply" else "+"
    if update["column"] not in COLUMNS:
        raise ValueError("Invalid update column")
    con.execute(f"UPDATE records SET {update['column']} = {update['column']} {symbol} ? WHERE {where}",
                [float(update["value"]), *params])


def _query(view: str, dims: tuple[str, ...]) -> str:
    key = " || '|' || ".join(dims) if dims else "'ALL'"
    grouping = " GROUP BY 1 ORDER BY 1" if dims else ""
    return (f"SELECT {key} AS group_key, count(*) AS n, sum(amount_value) AS amount, "
            "sum(adjustment_rate) AS adjustment, "
            "sum(amount_value * (1 - adjustment_rate)) AS adjusted_amount "
            f"FROM records{grouping}")


def report(con: duckdb.DuckDBPyConnection, groups: dict = GROUPS) -> dict:
    return {view: [{"key": str(key), "n": int(n), "amount": float(amount),
                    "adjustment": float(adjustment), "adjusted_amount": float(adjusted)}
                   for key, n, amount, adjustment, adjusted in con.execute(_query(view, dims)).fetchall()]
            for view, dims in groups.items()}


def report_loss(current: dict, healthy: dict) -> float:
    terms = []
    for view in healthy:
        current_rows = {row["key"]: row for row in current[view]}
        healthy_rows = {row["key"]: row for row in healthy[view]}
        for key, expected in healthy_rows.items():
            for metric in METRICS:
                terms.append(((current_rows[key][metric] - expected[metric]) /
                              (abs(expected[metric]) + 1e-12)) ** 2)
    return sum(terms) / len(terms)


def evidence_groups(fault: dict, condition: str) -> dict:
    if condition not in ("direct", "time_grouped"):
        raise ValueError("condition must be direct or time_grouped")
    groups = dict(EVIDENCE_GROUPS)
    if condition == "direct":
        constrained = tuple("period_code" if key == "period_codes" else key
                            for key, values in fault["target"].items() if values)
        removed = {"mode_code": "mode_period", "handling_code": "handling_period",
                   "flag_code": "flag_period"}[constrained[-1]]
        groups.pop(removed)
        label = {("mode_code", "flag_code"): "mode_flag",
                 ("handling_code", "flag_code"): "handling_flag",
                 ("mode_code", "handling_code"): "mode_handling"}[constrained]
        groups[label] = constrained
    return groups


def _residuals(current: dict, healthy: dict) -> dict:
    rows = []
    total = healthy["global"][0]["n"]
    for view in healthy:
        found = {row["key"]: row for row in current[view]}
        for expected in healthy[view]:
            actual = found[expected["key"]]
            item = {"view": view, "group": expected["key"],
                    "group_share": round(expected["n"] / total, 6)}
            errors = []
            for public, metric in (("extendedprice", "amount"), ("discount", "adjustment"),
                                   ("revenue", "adjusted_amount")):
                error = (actual[metric] - expected[metric]) / (abs(expected[metric]) + 1e-12)
                item[f"{public}_relative_error"] = round(error, 6)
                errors.append(abs(error))
            if max(errors) > 1e-10:
                rows.append((max(errors), item))
    rows.sort(key=lambda pair: (-pair[0], pair[1]["view"], pair[1]["group"]))
    return {"global": [item for _, item in rows if item["view"] == "global"][:1],
            "largest_group_residuals": [item for _, item in rows if item["view"] != "global"][:35]}


EVIDENCE_DEFINITIONS = {
    "relative_error": "(current aggregate - healthy reference aggregate) / abs(healthy reference aggregate); positive means current exceeds reference",
    "extendedprice_relative_error": "relative error of SUM(amount_value)",
    "discount_relative_error": "relative error of SUM(adjustment_rate)",
    "revenue_relative_error": "relative error of SUM(amount_value * (1 - adjustment_rate))",
    "group_share": "fraction of all table rows in this aggregate group",
    "panel": "global residual plus up to 35 groups with largest absolute residual; omitted groups may have smaller nonzero residuals",
    "storage": "updates retain ten decimal places; additive changes are in raw field units",
}


def visible_state(con: duckdb.DuckDBPyConnection, fault: dict, condition: str) -> dict:
    groups = evidence_groups(fault, condition)
    healthy = report(con, groups)
    con.execute("BEGIN TRANSACTION")
    try:
        apply_update(con, {"clauses": [fault["target"]]}, fault["plant"])
        current = report(con, groups)
    finally:
        con.execute("ROLLBACK")
    case_number = next(index for index, item in enumerate(FAULTS, 1)
                       if item["name"] == fault["name"])
    suffix = "a" if condition == "direct" else "b"
    return {"case_id": f"case_{case_number:02d}_{suffix}",
            "database": "anonymous relational reporting database",
            "table": "records",
            "editable_columns": {"amount_value": "a nonnegative monetary amount",
                                 "adjustment_rate": "a fractional numerical adjustment"},
            "predicate_dimensions": {key: list(values) for key, values in DIMENSIONS.items()},
            "aggregate_residuals": _residuals(current, healthy),
            "evidence_definitions": EVIDENCE_DEFINITIONS}


def evaluate_action(con: duckdb.DuckDBPyConnection, fault: dict, action: dict) -> dict:
    validate_action(action)
    reference_target = {"clauses": [fault["target"]]}
    selected = target_rows(con, action["target"])
    affected = target_rows(con, reference_target)
    tp = len(selected & affected)
    precision = tp / len(selected) if selected else 0.0
    recall = tp / len(affected) if affected else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    healthy = report(con)
    scores = {}
    candidates = {
        "00": (action["target"], action["update"]),
        "01": (action["target"], reference_update(fault["plant"])),
        "10": (reference_target, action["update"]),
        "11": (reference_target, reference_update(fault["plant"])),
    }
    for name, (target, update) in candidates.items():
        con.execute("BEGIN TRANSACTION")
        try:
            apply_update(con, reference_target, fault["plant"])
            before = report_loss(report(con), healthy)
            apply_update(con, target, update)
            after = report_loss(report(con), healthy)
        finally:
            con.execute("ROLLBACK")
        scores[name] = {"loss": after, "recovery": (before - after) / before}
    r = {name: score["recovery"] for name, score in scores.items()}
    return {"target_precision": precision, "target_recall": recall, "target_f1": f1,
            "selected_rows": len(selected), "reference_rows": len(affected),
            "before_loss": before, "components": scores,
            "interaction": r["11"] - r["10"] - r["01"] + r["00"],
            "target_allocation": ((r["10"] - r["00"]) + (r["11"] - r["01"])) / 2,
            "update_allocation": ((r["01"] - r["00"]) + (r["11"] - r["10"])) / 2}


def _replay_loss(con: duckdb.DuckDBPyConnection, healthy: dict, plant, target=None, update=None) -> float:
    """Score a repair from the same clean state; leave no mutation behind."""
    con.execute("BEGIN TRANSACTION")
    try:
        plant()
        if target is not None:
            apply_update(con, target, update)
        return report_loss(report(con), healthy)
    finally:
        con.execute("ROLLBACK")


def _heterogeneous_plant(con: duckdb.DuckDBPyConnection, case: dict) -> None:
    if case["column"] not in COLUMNS:
        raise ValueError("Invalid heterogeneous fault column")
    where, params = predicate_sql(case["target"])
    con.execute(
        f"UPDATE records SET {case['column']} = {case['column']} * "
        f"CASE WHEN line_parity = 0 THEN ? ELSE ? END WHERE {where}",
        [case["factor_even"], case["factor_odd"], *params],
    )


def heterogeneous_reference(con: duckdb.DuckDBPyConnection, case: dict) -> dict:
    """One same-column multiplier minimizing row-level restoration error."""
    if case["column"] not in COLUMNS:
        raise ValueError("Invalid heterogeneous fault column")
    where, params = predicate_sql(case["target"])
    column = case["column"]
    even, odd = case["factor_even"], case["factor_odd"]
    numerator, denominator = con.execute(
        f"SELECT SUM(POWER({column}, 2) * "
        f"CASE WHEN line_parity = 0 THEN ? ELSE ? END), "
        f"SUM(POWER({column}, 2) * "
        f"CASE WHEN line_parity = 0 THEN ? ELSE ? END) "
        f"FROM records WHERE {where}",
        [even, odd, even * even, odd * odd, *params],
    ).fetchone()
    if not denominator or denominator <= 0:
        raise ValueError("Empty or zero-valued heterogeneous support")
    return {"column": column, "operator": "multiply", "value": float(numerator / denominator)}


def heterogeneous_case_state(con: duckdb.DuckDBPyConnection, case: dict, healthy: dict) -> dict:
    plant = lambda: _heterogeneous_plant(con, case)
    reference = heterogeneous_reference(con, case)
    before = _replay_loss(con, healthy, plant)
    jref = _replay_loss(con, healthy, plant, case["target"], reference)
    if not before > jref:
        raise ValueError("Reference must improve the planted state")
    return {"before_loss": before, "reference_loss": jref, "reference_update": reference}


def evaluate_heterogeneous_action(
    con: duckdb.DuckDBPyConnection, case: dict, action: dict, healthy: dict, state: dict
) -> dict:
    """Execute all four cells locally on the heterogeneous database fault."""
    validate_action(action)
    plant = lambda: _heterogeneous_plant(con, case)
    candidates = {
        "00": (action["target"], action["update"]),
        "01": (action["target"], state["reference_update"]),
        "10": (case["target"], action["update"]),
        "11": (case["target"], state["reference_update"]),
    }
    before, reference = state["before_loss"], state["reference_loss"]
    denominator = max(1e-12, 1e-6 * before, before - reference)
    cells = {}
    for label, (target, update) in candidates.items():
        after = _replay_loss(con, healthy, plant, target, update)
        cells[label] = {"J_before": before, "J_after": after,
                        "R": (before - after) / denominator}
    return {"cells": cells, "reference_update": state["reference_update"],
            "reference_loss": reference}


def _report_vector(current: dict, healthy: dict) -> list[float]:
    values = []
    for view, expected_rows in healthy.items():
        found = {row["key"]: row for row in current[view]}
        for expected in expected_rows:
            actual = found[expected["key"]]
            for metric in METRICS:
                values.append((actual[metric] - expected[metric]) /
                              (abs(expected[metric]) + 1e-12))
    return values


def conditional_update_fit(
    con: duckdb.DuckDBPyConnection, fault: dict, action: dict, healthy: dict,
    cache: dict | None = None
) -> dict:
    """Fit fixed-target numerical updates using the same aggregate report loss."""
    validate_action(action)
    if cache is None:
        cache = {}
    target, proposed = action["target"], action["update"]
    plant_target = {"clauses": [fault["target"]]}
    plant = lambda: apply_update(con, plant_target, fault["plant"])
    case_key = fault["name"]
    if ("fault", case_key) not in cache:
        con.execute("BEGIN TRANSACTION")
        try:
            plant()
            faulty_report = report(con)
        finally:
            con.execute("ROLLBACK")
        cache["fault", case_key] = (
            report_loss(faulty_report, healthy),
            _report_vector(faulty_report, healthy),
        )
    before, residual = cache["fault", case_key]
    target_key = (case_key, json.dumps(target, sort_keys=True))
    if ("fit", target_key) not in cache:
        options = []
        selected = len(target_rows(con, target))
        for column in sorted(COLUMNS):
            for operator in ("multiply", "add"):
                low, high, neutral, probe = (
                    (0.2, 5.0, 1.0, 2.0) if operator == "multiply"
                    else (-0.2, 0.2, 0.0, 0.1)
                )
                update = {"column": column, "operator": operator, "value": probe}
                con.execute("BEGIN TRANSACTION")
                try:
                    plant()
                    apply_update(con, target, update)
                    probe_report = report(con)
                finally:
                    con.execute("ROLLBACK")
                slopes = [(p - r) / (probe - neutral) for p, r in
                          zip(_report_vector(probe_report, healthy), residual)]
                curvature = sum(s * s for s in slopes) / len(slopes)
                cross = sum(r * s for r, s in zip(residual, slopes)) / len(slopes)
                value = neutral if selected == 0 or curvature <= 1e-24 else max(
                    low, min(high, neutral - cross / curvature))
                fitted = {"column": column, "operator": operator, "value": value}
                loss = _replay_loss(con, healthy, plant, target, fitted)
                options.append({"update": fitted, "J": loss,
                                "R": (before - loss) / before})
        cache["fit", target_key] = options
    options = cache["fit", target_key]
    original_loss = _replay_loss(con, healthy, plant, target, proposed)
    original = {"update": proposed, "J": original_loss,
                "R": (before - original_loss) / before}
    same = [o for o in options if o["update"]["column"] == proposed["column"]
            and o["update"]["operator"] == proposed["operator"]]
    same_best = min([original, *same], key=lambda item: item["J"])
    all_best = min([original, *options], key=lambda item: item["J"])
    ref_update = reference_update(fault["plant"])
    if ("reference_on_target", target_key) not in cache:
        cache["reference_on_target", target_key] = _replay_loss(
            con, healthy, plant, target, ref_update)
    j01 = cache["reference_on_target", target_key]
    update_key = (case_key, json.dumps(proposed, sort_keys=True))
    if ("proposed_on_reference", update_key) not in cache:
        cache["proposed_on_reference", update_key] = _replay_loss(
            con, healthy, plant, plant_target, proposed)
    j10 = cache["proposed_on_reference", update_key]
    if ("reference_on_reference", case_key) not in cache:
        cache["reference_on_reference", case_key] = _replay_loss(
            con, healthy, plant, plant_target, ref_update)
    j11 = cache["reference_on_reference", case_key]
    return {"baseline_J": before, "original": original,
            "same_column_operator_best": same_best, "all_four_best": all_best,
            "reference_on_model_target": {"J": j01, "R": (before - j01) / before},
            "proposed_on_reference_target": {"J": j10, "R": (before - j10) / before},
            "reference": {"J": j11, "R": (before - j11) / before},
            "options": options}


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
