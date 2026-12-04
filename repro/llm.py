"""Minimal OpenAI-compatible JSON client; credentials stay in environment."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


def resolve_api_key(model: str | None = None) -> str | None:
    name = str(model or "")
    variable = ("OPENROUTER_API_KEY" if "/" in name else
                "DEEPSEEK_API_KEY" if name.startswith("deepseek-") else
                "MOONSHOT_API_KEY" if name.startswith("kimi") else "LLM_API_KEY")
    return os.environ.get(variable) or None


def resolve_base_url(model: str | None = None) -> str:
    name = str(model or "")
    if "/" in name:
        return "https://openrouter.ai/api/v1"
    if name.startswith("deepseek-"):
        return "https://api.deepseek.com"
    if name.startswith("kimi"):
        return "https://api.moonshot.cn/v1"
    return os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def load_single_json(raw: str) -> dict:
    text = str(raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])

    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Model response must be one JSON object")
    return result


def load_first_action(raw: str) -> dict:
    """Interactive responses may include prose before the first action JSON."""
    decoder = json.JSONDecoder()
    text = str(raw or "")
    position = 0
    while position < len(text):
        opening = text.find("{", position)
        if opening < 0:
            break
        try:
            value, end = decoder.raw_decode(text, opening)
        except json.JSONDecodeError:
            position = opening + 1
            continue
        if isinstance(value, dict) and value.get("action") in {"call_tool", "attribute"}:
            return value
        position = max(end, opening + 1)
    raise ValueError("Model response contains no action JSON object")


def generate_json(
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 49152,
    timeout: float = 1800,
    reasoning_effort: str | None = None,
    thinking: str | dict | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    interactive: bool = False,
) -> dict:
    if os.environ.get("REPRO_ALLOW_API") != "1":
        raise RuntimeError("Model requests are disabled; set REPRO_ALLOW_API=1 for explicit new generation")
    key = api_key or resolve_api_key(model)
    if not key:
        provider = ("OPENROUTER_API_KEY" if "/" in model else
                    "DEEPSEEK_API_KEY" if model.startswith("deepseek-") else
                    "MOONSHOT_API_KEY" if model.startswith("kimi") else "LLM_API_KEY")
        raise ValueError(f"Set {provider} before making a model request")
    payload: dict[str, Any] = {"model": model, "messages": messages,
                               "max_tokens": int(max_tokens),
                               "response_format": {"type": "json_object"},
                               "stream": True, "stream_options": {"include_usage": True}}
    if "/" in model:
        if reasoning_effort is not None:
            payload["reasoning"] = {"effort": reasoning_effort}
        elif thinking == "enabled":
            payload["reasoning"] = {"effort": "high"}
        elif thinking == "disabled":
            payload["reasoning"] = {"effort": "none"}
    else:
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if thinking is not None:
            payload["thinking"] = {"type": thinking} if isinstance(thinking, str) else thinking
    url = (base_url or resolve_base_url(model)).rstrip("/") + "/chat/completions"
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Model endpoint returned HTTP {exc.code}") from exc
    if any(line.startswith("data:") for line in raw.splitlines()):
        fragments = []
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            piece = line[5:].strip()
            if piece == "[DONE]":
                break
            event = json.loads(piece)
            for choice in event.get("choices") or []:
                fragment = (choice.get("delta") or {}).get("content")
                if fragment:
                    fragments.append(fragment)
        content = "".join(fragments)
    else:
        envelope = json.loads(raw)
        choices = envelope.get("choices") or []
        if not choices:
            raise ValueError("Model endpoint returned no choice")
        content = (choices[0].get("message") or {}).get("content")
    if not content:
        raise ValueError("Model endpoint returned no JSON content")
    return load_first_action(content) if interactive else load_single_json(content)


class LiveLLM:
    mode = "live"

    def __init__(
        self, model: str, *, api_key: str | None = None, base_url: str | None = None,
        max_tokens: int = 49152, timeout: float = 1800,
        system_prompt: str | None = None, reasoning_effort: str | None = None,
        thinking: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.system_prompt = system_prompt
        self.reasoning_effort = reasoning_effort
        self.thinking = thinking

    def decide(self, state: dict, *, system_suffix: str = "", interactive: bool = True) -> dict:
        from .prompts import build_system_prompt, compact_state

        prompt = self.system_prompt or build_system_prompt(state.get("tool_catalogue") or [],
                                                           max_tool_calls=state.get("max_tool_calls"))
        if system_suffix:
            prompt += "\n\n" + system_suffix
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(compact_state(state), ensure_ascii=False)}]
        return generate_json(self.model, messages, max_tokens=self.max_tokens,
                             timeout=self.timeout, reasoning_effort=self.reasoning_effort,
                             thinking=self.thinking,
                             api_key=self.api_key, base_url=self.base_url,
                             interactive=interactive)
