"""Check locally computed headline results against paper-rounded values."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    path = ROOT / "runs" / name
    if not path.is_file():
        raise FileNotFoundError(f"Run the corresponding offline replay first: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def close(label: str, observed: float, reported: float, tolerance: float) -> None:
    if not math.isfinite(observed) or abs(observed - reported) > tolerance:
        raise AssertionError(f"{label}: computed {observed}, paper-rounded {reported}")


def main() -> None:
    survey = load("archived_survey/analysis.json")["summary"]
    assert survey["episodes"] == 77 and survey["numeric_episodes"] == 55
    ladder = load("archived_ladder/analysis.json")["summary"]
    assert ladder["episodes"] == 215 and ladder["numeric_episodes"] == 175

    traffic = load("multiround_traffic/analysis.json")
    for city, expected in (("sioux", (.539, .487, [161, 0, 31])),
                           ("anaheim", (-8.793, .581, [167, 1, 24]))):
        row = traffic[city]
        assert row["n"] == 192 and row["positive_tie_negative"] == expected[2]
        close(f"{city} mean D", row["mean_D"], expected[0], .00051)
        close(f"{city} median D", row["median_D"], expected[1], .00051)

    preview = load("preview/analysis.json")
    for city, means, counts, interval, support, extra, signs, no_change_counts, no_change_means in (
        ("sioux", (.044, .133, .100, .158), [35, 56, 5], (-.034, .211), (.021, .202), 75,
         ((72, 0, 24), (80, 0, 16), (76, 0, 20), (70, 0, 26)), (3, 3, 3, 3),
         (.243861, .275195, .270967, .281397)),
        ("anaheim", (.537, .537, .538, .551), [7, 85, 4], (-.0002, .0014), (.00016, .00110), 38,
         ((95, 0, 1), (96, 0, 0), (96, 0, 0), (95, 0, 1)), (1, 0, 1, 1),
         (.537005, .537397, .537662, .551187)),
    ):
        row = preview[city]
        assert row["pairs"] == 96
        for name, expected, signed, no_op_count, no_op_mean in zip(
                ("original", "cross", "midpoint", "scalar"), means, signs,
                no_change_counts, no_change_means):
            close(f"{city} {name}", row["methods"][name]["mean"], expected, .00051)
            assert row["methods"][name]["B_positive_zero_negative"] == list(signed)
            sensitivity = row["no_change_sensitivity"]["methods"][name]
            assert sensitivity["selected_no_change"] == no_op_count
            assert sum(sensitivity["B_positive_zero_negative"]) == 96
            close(f"{city} {name} with no-change", sensitivity["mean"], no_op_mean, .00000051)
        diff = row["cross_minus_original"]
        assert diff["positive_tie_negative"] == counts
        assert row["mechanism"]["cross_adds_distinct_physical_input"] == extra
        condition = row["condition_sensitivity"]
        assert len(condition["conditions"]) == 8
        assert len(condition["support_groups"]) == (8 if city == "sioux" else 4)
        assert all(item["n"] == 12 for item in condition["conditions"].values())
        assert all(item["n"] == (12 if city == "sioux" else 24)
                   for item in condition["support_groups"].values())
        cells = condition["model_by_condition"]
        assert len(cells) == 24
        for comparison in ("cross_minus_original", "cross_minus_midpoint"):
            assert all(item[comparison]["n"] == 4 for item in cells.values())
            totals = [sum(item[comparison]["positive_zero_negative"][i]
                          for item in cells.values()) for i in range(3)]
            assert totals == condition["overall"][comparison]["positive_zero_negative"]
        for value, expected in zip(diff["pair_round_CI95"], interval):
            close(f"{city} pair-round CI", value, expected, .00051)
        for value, expected in zip(diff["support_block_resample_percentile_95_sensitivity"], support):
            close(f"{city} support CI", value, expected, .00051 if city == "sioux" else .000006)

    search = load("archived_fixed_target_search/analysis.json")
    assert search["actions"] == 54 and search["unique_state_target_sets"] == 27
    close("search best-of-28", search["action_weighted_mean"]["tune_update"], .437, .00051)
    close("reference targets", search["action_weighted_mean"]["replace_targets"], .794, .00051)
    paired = search["paired_target_minus_search"]
    assert paired["positive_tie_negative"] == [43, 0, 11] and paired["fault_cases"] == 8
    for observed, expected in zip(paired["fault_cluster_percentile_95"], (.097, .612)):
        close("sparse-target paired range", observed, expected, .00051)
    for weighting, expected in (("pooled_loss_recovery", (.801, .362)),
                                ("equal_fault_mean", (.773, .373))):
        for label, value in zip(("replace_targets", "tune_update"), expected):
            close(f"{weighting} {label}", search[weighting][label], value, .00051)
    close("unique state-target search", search["unique_state_target_mean_search"], .429, .00051)
    strata = search["signed_log_error_by_target_f1"]
    assert [strata[band]["n"] for band in ("[0,0.25)", "[0.25,0.5)")] == [47, 7]
    assert search["multipliers_closer_than_no_change"] == 54

    database = load("database_scored.json")["summary"]
    assert database["total_actions"] == 108 and database["update_replacement_harmed"] == 17
    harm = database["harm_generation_resampling"]["by_model"]
    for model, count, expected in (("deepseek-flash", 15, (12 / 36, 18 / 36)),
                                   ("moonshotai/kimi-k3", 2, (0, 4 / 36)),
                                   ("z-ai/glm-5.3", 0, (0, 0))):
        row = harm[model]
        assert row["actions"] == 36 and row["events"] == count
        for observed, value in zip(row["empirical_percentile_range_95"], expected):
            close(f"{model} empirical harm range", observed, value, 1e-12)
    close("zero-event upper bound", harm["z-ai/glm-5.3"]["zero_event_one_sided_95_upper_bound"],
          1 - .05 ** (1 / 36), 1e-12)
    thresholds = database["direct_effect_thresholds"]
    assert [row["target_replacement_helped_inaccurate"] for row in thresholds] == [29, 27, 22]
    assert [row["update_replacement_harmed"] for row in thresholds] == [17, 17, 16]
    evidence = database["paired_evidence_target_f1"]
    assert evidence["pairs"] == 54 and evidence["lower_same_higher"] == [19, 31, 4]

    hetero = load("database_heterogeneous_scored.json")["summary"]
    assert hetero["actions"] == 192 and hetero["positive_tie_negative"] == [72, 0, 120]
    close("database mean D", hetero["mean_R10_minus_R01"], -4.671, .00051)
    conditional = load("database_conditional_scored.json")["summary"]
    assert conditional["actions"] == 108 and conditional["reference_replacement_harmed"] == 17
    for name, expected in (("original", -1.725), ("reference_on_model_target", .259),
                           ("same_column_operator_best", .897), ("all_four_best", .901)):
        close(f"database {name}", conditional["mean_recovery"][name], expected, .00051)
    print("Paper-rounded offline results and supporting statistical checks passed.")


if __name__ == "__main__":
    main()
