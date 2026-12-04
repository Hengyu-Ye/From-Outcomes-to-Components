"""Shared, package-local paths and model settings for experiment runners."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

SURVEY_MODELS = (
    "openai/gpt-6-astra", "openai/gpt-5.6-sol", "openai/gpt-5.6-terra",
    "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-4.6",
    "google/gemini-3.8-flash", "kimi-k3", "deepseek-flash",
    "z-ai/glm-5.3", "z-ai/glm-5.3-flash", "xiaomi/mimo-v2.5-pro",
)
LADDER_MODELS = ("moonshotai/kimi-k3", "deepseek-flash", "z-ai/glm-5.3",
                 "z-ai/glm-5.3-flash", "xiaomi/mimo-v2.5-pro")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def name(model: str) -> str:
    return model.replace("/", "_")


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def local(path: str) -> Path:
    return ROOT / path


def client(model: str, *, study: str, case: str = ""):
    from repro.llm import LiveLLM, resolve_api_key, resolve_base_url

    if os.environ.get("REPRO_ALLOW_API") != "1":
        raise RuntimeError("Model requests are disabled; set REPRO_ALLOW_API=1 for explicit new generation")

    key = resolve_api_key(model)
    if not key:
        raise RuntimeError(f"Set the API key for {model} before running a live episode")
    if study == "fixed_evidence":
        tokens = 8192 if model == "deepseek-flash" else 16384
        if model == "z-ai/glm-5.3" and case == "broad_surplus":
            tokens = 8192
        effort = ("low" if model == "z-ai/glm-5.3" and case == "broad_surplus"
                  else "high" if model in {"z-ai/glm-5.3", "z-ai/glm-5.3-flash"}
                  else None)
    elif study == "feedback":
        tokens = 16384
        effort = None
    else:
        tokens = 65536 if model == "deepseek-flash" and study in {"ladder", "preview"} else 49152
        effort = None if model == "xiaomi/mimo-v2.5-pro" else "high"
    return LiveLLM(
        model=model, api_key=key, base_url=resolve_base_url(model),
        timeout=3600, max_tokens=tokens, reasoning_effort=effort,
        thinking="disabled" if model == "deepseek-flash" and study == "fixed_evidence" else None,
    )


def pair_f1(proposed: dict, truth: dict) -> float:
    a = {tuple(map(int, pair)) for pair in proposed.get("target_od_pairs", [])}
    b = {tuple(map(int, pair)) for pair in truth.get("target_od_pairs", [])}
    return 2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0


def target_f1(proposed: dict, truth: dict) -> float:
    fault = truth.get("fault_class")
    if fault in {"capacity_cut", "sensor_bias"}:
        a = {int(value) for value in proposed.get("target_sensor_ids", [])}
        b = {int(value) for value in truth.get("target_sensor_ids", [])}
        return 2 * len(a & b) / (len(a) + len(b)) if a or b else 1.0
    return pair_f1(proposed, truth)
