"""Render figures from locally produced experiment summaries.

For example: python -m analysis.plots database runs/database_scored.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BLUE = "#315b9a"
TEAL = "#169b8c"
ORANGE = "#df8032"
RED = "#bc4c51"
GREY = "#718096"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _model(name: str) -> str:
    return {"kimi-k3": "K3", "moonshotai/kimi-k3": "K3",
            "deepseek-flash": "DeepSeek", "z-ai/glm-5.3": "GLM-5.3",
            "z-ai/glm-5.3-flash": "GLM-Flash", "xiaomi/mimo-v2.5-pro": "MiMo"}.get(
                name, name.split("/")[-1].replace("gpt-", "GPT-").replace("claude-", "Claude-"))


def survey(data: dict, path: Path) -> None:
    models = (
        ("openai/gpt-6-astra", "Astra"), ("openai/gpt-5.6-sol", "Sol"),
        ("openai/gpt-5.6-terra", "Terra"), ("anthropic/claude-opus-4.8", "Opus"),
        ("anthropic/claude-sonnet-4.6", "Sonnet"), ("google/gemini-3.8-flash", "Gemini"),
        ("kimi-k3", "K3"), ("deepseek-flash", "DeepSeek-Flash"),
        ("z-ai/glm-5.3", "GLM-5.3"), ("z-ai/glm-5.3-flash", "GLM-Flash"),
        ("xiaomi/mimo-v2.5-pro", "MiMo-Pro"),
    )
    series = (
        "magnitude:demand_deficit", "magnitude:demand_surplus",
        "localization:demand_deficit", "localization:demand_surplus",
        "magnitude:capacity_cut", "localization:sensor_bias", "control:none",
    )
    lookup = {(row["model"], row["series"]): row for row in data["rows"]}
    expected = {(model, condition) for model, _ in models for condition in series}
    if set(lookup) != expected or len(data["rows"]) != len(expected):
        raise ValueError("survey figure requires one row for each of the 11 models and 7 conditions")

    def recognized(row: dict) -> bool:
        if "recognition" in row:
            return bool(row["recognition"]["recognized"])
        return row["score"].get("causal_action_gate") == 1

    def recovery(row: dict) -> float:
        value = row.get("recovery")
        if value is None and "score" in row:
            value = row["score"].get("raw_outcome_recovery")
        if value is None:
            raise ValueError("numeric survey condition lacks a recovery score")
        return float(value)

    ink = "#20292C"
    cmap = LinearSegmentedColormap.from_list("recovery", (
        (0, "#AF482D"), (.25, "#E5AF8C"), (.5, "#F4F7F7"),
        (.625, "#CEE4B5"), (.75, "#68B9AC"), (.875, "#368D9B"),
        (1, "#205A80")), N=1024)
    norm = TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1)
    fig = plt.figure(figsize=(6.5, 3.9), facecolor="white")
    left, bottom, width, height = .170, .252, .812, .526
    ax = fig.add_axes([left, bottom, width, height])
    starts = (0, 1.10, 2.38, 3.48, 4.76, 6.09, 6.85)
    widths = (1, 1, 1, 1, 1, .62, .62)
    xmax = 7.47
    ax.set(xlim=(0, xmax), ylim=(10.5, -.5))
    ax.set_xticks([])
    ax.set_yticks(range(len(models)), [label for _, label in models])
    ax.tick_params(axis="y", length=0, pad=9, labelsize=7.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j in range(5):
        ax.add_patch(Rectangle((starts[j], -.5), .26, 11,
                               facecolor="#F4F5F6", edgecolor="none", zorder=0))
    for i, (model, _) in enumerate(models):
        for j, condition in enumerate(series):
            row = lookup[model, condition]
            if j < 5:
                value = recovery(row)
                ax.add_patch(Rectangle((starts[j] + .34, i - .44), .66, .88,
                                       facecolor=cmap(norm(value)), edgecolor="none"))
                ax.text(starts[j] + .67, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=6.6, weight="bold", color="black")
                cx = starts[j] + .13
            else:
                cx = starts[j] + widths[j] / 2
            ax.scatter(cx, i, s=15, marker="o", linewidths=.7,
                       facecolors=ink if recognized(row) else "white",
                       edgecolors=ink, zorder=3)

    def fx(x: float) -> float:
        return left + width * x / xmax

    for first, last, label in ((0, 1, "Demand magnitude"),
                               (2, 3, "Demand spatial distribution"),
                               (4, 4, "Capacity"), (5, 6, "Recognition only")):
        x1, x2 = fx(starts[first]), fx(starts[last] + widths[last])
        fig.text((x1 + x2) / 2, .954, label, ha="center", va="center",
                 fontsize=7.8, weight="bold")
        fig.add_artist(Line2D([x1, x2], [.921, .921], transform=fig.transFigure,
                              color="#A5ADB2", linewidth=.55))
    labels = ("Deficit", "Surplus", "Deficit", "Surplus", "Reduction",
              "Sensor\nbias", "Healthy\ncontrol")
    for j, label in enumerate(labels):
        fig.text(fx(starts[j] + widths[j] / 2), .874, label,
                 ha="center", va="center", fontsize=7.5, linespacing=1.3)
        if j < 5:
            fig.text(fx(starts[j] + .13), .804, "Rec.", ha="center", fontsize=6.3)
            fig.text(fx(starts[j] + .67), .804, "Recovery", ha="center", fontsize=6.3)
    fig.text(left - .022, .804, "Model", ha="right", fontsize=7.8, weight="bold")
    sep = fx((starts[4] + widths[4] + starts[5]) / 2)
    fig.add_artist(Line2D([sep, sep], [bottom, .984], transform=fig.transFigure,
                          color="#C2C8CB", linewidth=.6))
    fig.text(left, .190, "Recovery rate", fontsize=7.8, weight="bold")
    cax = fig.add_axes([left, .139, .47, .024])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", ticks=(-1.5, -1, 0, .5, 1))
    cb.outline.set_visible(False)
    cb.solids.set_edgecolor("face")
    cb.ax.tick_params(length=2, pad=3, labelsize=6.8)
    fig.text(left, .061, "Negative: harm    0: no improvement    1: reference", fontsize=6.7)
    lx = .720
    fig.text(lx, .190, "Recognition (Rec.)", fontsize=7.8, weight="bold")
    for y, filled, label in ((.147, True, "Correct"), (.096, False, "Incorrect")):
        fig.add_artist(Line2D([lx + .008], [y], transform=fig.transFigure,
                              linestyle="none", marker="o", markersize=3.9,
                              markeredgewidth=.7, markeredgecolor=ink,
                              markerfacecolor=ink if filled else "white"))
        fig.text(lx + .032, y, label, va="center", fontsize=7.2)
    _save(fig, path)


def ladder(data: dict, path: Path) -> None:
    models = (("kimi-k3", "K3"), ("deepseek-flash", "DeepSeek-Flash"),
              ("z-ai/glm-5.3", "GLM-5.3"), ("z-ai/glm-5.3-flash", "GLM-Flash"),
              ("xiaomi/mimo-v2.5-pro", "MiMo-Pro"))
    series = (("magnitude:demand_deficit", "Demand deficit\nmagnitude", 7),
              ("magnitude:demand_surplus", "Demand surplus\nmagnitude", 7),
              ("magnitude:capacity_cut", "Capacity reduction\nmagnitude", 7),
              ("localization:demand_deficit", "Demand deficit\nspatial distribution", 7),
              ("localization:demand_surplus", "Demand surplus\nspatial distribution", 7),
              ("localization:sensor_bias", "Sensor bias\nspatial distribution", 7),
              ("control:none", "Healthy\ncontrol", 1))
    lookup = {(row["model"].removeprefix("moonshotai/"), row["series"], row["rung"]): row
              for row in data["rows"]}
    expected = {(model, condition, rung) for model, _ in models
                for condition, _, count in series for rung in range(1, count + 1)}
    if set(lookup) != expected or len(data["rows"]) != len(expected):
        raise ValueError("difficulty figure requires all 215 model-condition outcomes")

    ordered = [lookup[model, condition, rung]
               for model, _ in models for condition, _, count in series
               for rung in range(1, count + 1)]
    measures = []
    for field in ("recognition", "target_f1", "recovery"):
        entries = [row.get(field) for row in ordered]
        if field == "recognition":
            entries = [value["recognized"] if isinstance(value, dict) else value for value in entries]
        values = np.array([value if value is not None else np.nan
                           for value in entries], dtype=float).reshape(len(models), -1)
        measures.append(values)
    recognition, target_f1, recovery = measures
    if np.count_nonzero(np.isfinite(recovery)) != 175:
        raise ValueError("difficulty recovery must cover the 175 numeric episodes")

    from matplotlib.colors import ListedColormap, Normalize
    cmap_rec = ListedColormap(("#E7EBEF", "#0875B0"))
    cmap_target = plt.get_cmap("cividis")
    cmap_recovery = LinearSegmentedColormap.from_list("difficulty_recovery", (
        (0, "#D87B30"), (.6, "#FFFFFF"), (1, "#0875B0")))
    norms = (Normalize(0, 1), Normalize(0, 1), TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1))
    fig, axes = plt.subplots(3, 1, figsize=(13.3, 7.0), sharex=True)
    fig.subplots_adjust(left=.14, right=.91, bottom=.09, top=.79, hspace=.36)
    titles = ("(a) Recognition", "(b) Target F1", "(c) Recovery rate")
    for index, (ax, values, cmap, norm, title) in enumerate(
            zip(axes, measures, (cmap_rec, cmap_target, cmap_recovery), norms, titles)):
        ax.set_facecolor("#D9DDE1")
        art = ax.pcolormesh(np.arange(44) - .5, np.arange(6) - .5,
                            np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                            edgecolors="white", linewidth=.35)
        ax.set_ylim(4.5, -.5)
        ax.set_yticks(range(5), [label for _, label in models], fontsize=8)
        ax.tick_params(axis="both", length=0)
        ax.set_title(title, loc="left", weight="bold", fontsize=10, pad=6)
        for boundary in (6.5, 13.5, 20.5, 27.5, 34.5, 41.5):
            ax.axvline(boundary, color="white", lw=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if index == 0:
            for row, col in zip(*np.where(recognition == 0)):
                ax.plot(col, row, marker="x", markersize=3, color=GREY,
                        markeredgewidth=.7, linestyle="none")
        elif index == 2:
            for row, col in zip(*np.where(recovery < 0)):
                ax.text(col, row, "−", ha="center", va="center", fontsize=9,
                        color="white" if recovery[row, col] < -.6 else "black")
        cb = fig.colorbar(art, ax=ax, fraction=.017, pad=.008,
                          ticks=(0, 1) if index < 2 else (-1.5, 0, 1))
        cb.ax.tick_params(labelsize=7, length=2)
    starts = (0, 7, 14, 21, 28, 35, 42)
    for start, (_, label, count) in zip(starts, series):
        axes[0].text((start + (count - 1) / 2) / 43, 1.27, label,
                     transform=axes[0].transAxes, ha="center", va="bottom", fontsize=7.5)
    axes[2].set_xticks(range(43), list(range(1, 8)) * 6 + [""], fontsize=6.5)
    axes[2].set_xlabel("Condition (healthy control shown separately)", fontsize=8)
    for ax in axes[:2]:
        ax.tick_params(axis="x", labelbottom=False)
    _save(fig, path)


def components(data: dict, path: Path) -> None:
    rows = data["rows"]
    x = np.array([r["target_f1"] for r in rows], float)
    targets = np.array([r["target_shapley"] for r in rows], float)
    updates = np.array([r["update_shapley"] for r in rows], float)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    axes[0].scatter(x, targets, s=18, alpha=.65, color=BLUE)
    axes[1].scatter(x, updates, s=18, alpha=.65, color=ORANGE)
    for ax, title in zip(axes, ("Target allocation", "Update allocation")):
        ax.axhline(0, color=GREY, lw=.7)
        ax.set_xlim(-.03, 1.03)
        ax.set_xlabel("Target F1")
        ax.set_title(title)
    axes[0].set_ylabel("Marginal recovery contribution")
    fig.tight_layout()
    _save(fig, path)


def _target_search_panels(data: dict, path: Path) -> None:
    values = [[], [], [], [], []]
    rows = data.get("action_rows", data.get("rows", []))
    physical = {}
    for row in rows:
        if "original_recovery" in row:
            # One row per action; the search may share a physical curve across actions.
            values[0].append(row["original_recovery"])
            values[1].append(row["multiplier_only_recovery"])
            values[2].append(row["best_tested_recovery"])
            values[3].append(row["target_only_recovery"])
            values[4].append(row["both_reference_recovery"])
            key = (row["source_state"], tuple(sorted(map(tuple, row["target_od_pairs"]))))
            physical.setdefault(key, (row["original_recovery"], row["best_tested_recovery"]))
        else:
            # Full-solver output groups actions with identical state and targets.
            originals = row["proposed_recovery"]
            target_fixed = row["proposed_updates_on_reference_targets"]
            values[0].extend(originals)
            values[1].extend([row["reference_update_on_proposed_targets"]] * len(originals))
            values[2].extend([row["best_recovery"]] * len(originals))
            values[3].extend(target_fixed)
            values[4].extend([1.0] * len(originals))
            physical[len(physical)] = (originals[0], row["best_recovery"])
    if not values[0] or len({len(group) for group in values}) != 1:
        raise ValueError("target-search figure requires complete, action-aligned recovery values")
    if len(physical) != data.get("unique_state_target_sets", len(physical)):
        raise ValueError("target-search figure has inconsistent physical state-target coverage")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 3.2), layout="constrained")
    labels = ("Proposed\naction", "Replace\nupdate", "Fixed-\ntarget\nsearch",
              "Replace\ntargets", "Reference\naction")
    for index, (sample, color) in enumerate(zip(values, ("#72777D", "#D55E00", "#E69F00", "#0072B2", "#222222"))):
        jitter = np.random.default_rng(30 + index).uniform(-.17, .17, len(sample))
        left.scatter(index + jitter, sample, s=9, color=color, alpha=.75, linewidths=0)
        avg = np.mean(sample)
        left.plot([index - .27, index + .27], [avg, avg], color="#222222", lw=1.5)
        left.text(index, 1.02, f"{avg:.3f}", ha="center", va="bottom", fontsize=8,
                  weight="bold", transform=left.get_xaxis_transform())
    # Keep every action visible, including any future negative or above-reference values.
    low, high = min(0., min(map(min, values))), max(1., max(map(max, values)))
    span = high - low
    left.set(xlim=(-.55, 4.55), ylim=(low - .04 * span, high + .10 * span), ylabel="Recovery rate R")
    left.set_xticks(range(5), labels, fontsize=8)
    left.set_title("(a) Component comparisons", loc="left", weight="bold", pad=24)
    x, y = np.asarray(list(physical.values())).T
    right.scatter(x, y, color="#0072B2", s=19, edgecolor="white", linewidth=.4)
    lower, upper = min(0., x.min(), y.min()), max(1., x.max(), y.max())
    right.plot([lower, upper], [lower, upper], color=GREY, lw=.8, ls=":")
    right.axhline(.9, color="#D55E00", lw=.8, ls="--")
    right.text(.03, .92, "Near-complete recovery rate", color="#D55E00", fontsize=8)
    best = int(y.argmax())
    right.annotate(f"Maximum: {y[best]:.3f}", (x[best], y[best]), xytext=(12, 17),
                   textcoords="offset points", fontsize=8,
                   arrowprops={"arrowstyle": "-", "color": GREY, "lw": .7})
    span = upper - lower
    right.set(xlim=(lower - .02 * span, upper + .02 * span),
              ylim=(lower - .04 * span, upper + .10 * span),
              xlabel="Recovery rate before search", ylabel="Recovery rate after search")
    right.set_title("(b) Fixed-target search", loc="left", weight="bold", pad=24)
    for ax in (left, right):
        ax.grid(axis="y", color="#E5E7EB", lw=.5)
        ax.set_axisbelow(True)
    _save(fig, path)


def target_search(data: dict, path: Path) -> None:
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .6}):
        _target_search_panels(data, path)


def database(data: dict, path: Path) -> None:
    rows = data["actions"]
    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), gridspec_kw={"width_ratios": [1, 1.8]})
    harms = []
    for index, model in enumerate(models):
        sample = [r for r in rows if r["model"] == model]
        original = np.array([r["metrics"]["components"]["00"]["recovery"] for r in sample])
        replaced = np.array([r["metrics"]["components"]["01"]["recovery"] for r in sample])
        effect = replaced - original
        harmed = effect < -.01
        harms.append(int(harmed.sum()))
        jitter = np.linspace(-.18, .18, len(effect))
        axes[1].scatter(index + jitter[~harmed], effect[~harmed], color=BLUE, s=19, alpha=.72)
        axes[1].scatter(index + jitter[harmed], effect[harmed], color=RED, s=35, marker="x")
    axes[0].bar(np.arange(len(models)), harms, color=[BLUE, TEAL, ORANGE][:len(models)])
    axes[0].set_ylim(0, max(harms + [1]) * 1.2)
    for index, count in enumerate(harms):
        axes[0].text(index, count + .2, str(count), ha="center")
    axes[0].set_ylabel("Actions harmed by update replacement")
    axes[0].set_title("Harm frequency")
    axes[1].axhline(0, color=GREY, lw=.8)
    axes[1].axhline(-.01, color=RED, lw=.8, ls="--")
    axes[1].set_yscale("symlog", linthresh=.01)
    axes[1].set_ylabel("Change in recovery, R01 − R00")
    axes[1].set_title("Action-level effects")
    for ax in axes:
        ax.set_xticks(np.arange(len(models)), [_model(m) for m in models])
    fig.tight_layout()
    _save(fig, path)


def preview(data: dict, path: Path) -> None:
    methods = (("original", "Proposal selection", GREY),
               ("cross", "Component crossing", BLUE),
               ("midpoint", "Geometric midpoint", TEAL),
               ("scalar", "Scalar neighbors", ORANGE))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, (key, city) in zip(axes, (("sioux", "Sioux Falls"), ("anaheim", "Anaheim"))):
        result = data[key]
        samples = result["methods"]
        if any(method not in samples for method, _, _ in methods):
            raise ValueError(f"preview result is missing a method for {city}")
        x = np.arange(len(methods))
        means = [samples[method]["mean"] for method, _, _ in methods]
        ax.bar(x, means, color=[color for _, _, color in methods], width=.65)
        for index, (method, _, _) in enumerate(methods):
            ax.text(index, means[index] + .012, f"{means[index]:.3f}\n"
                    f"{samples[method]['positive']}/{result['pairs']} positive",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [label.replace(" ", "\n", 1) for _, label, _ in methods], fontsize=7.5)
        ax.set_ylim(0, .70)
        ax.set_title(city)
        ax.grid(axis="y", color="#E5E7EB", lw=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean recovery on evaluation panel")
    fig.suptitle("Execution preview of proposals and constructed candidates", fontsize=11)
    fig.tight_layout()
    _save(fig, path)


DRAW = {"survey": survey, "ladder": ladder, "components": components,
        "target_search": target_search, "database": database, "preview": preview}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=DRAW)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    output = args.out or Path("runs/figures") / f"{args.study}.png"
    DRAW[args.study](data, output)
    print(output)
    print(output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
