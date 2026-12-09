"""Shared non-thinking chat boundary for offline scripts and OpenAI-compatible servers."""
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
from math import isfinite
import re
from time import perf_counter
from typing import Protocol

import httpx

from opssleuth.eval.scorer import ToolCallRecord
from opssleuth.schemas import ReportPayload
from opssleuth.tools.truncation import estimate_tokens
from opssleuth.training.prompt_formatter import ContextBudgetExceeded, PromptFormatter


@dataclass(frozen=True)
class LLMCallStats:
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_rmb: float
    thinking_leak_detected: bool


@dataclass(frozen=True)
class ChatTurnResult:
    assistant_message: dict
    stats: LLMCallStats


class ChatModelClient(Protocol):
    def generate(self, messages: list[dict], tools: list[dict]) -> ChatTurnResult: ...


@dataclass
class AgentRunOutput:
    case_id: str
    messages: list[dict]
    tool_calls: list[ToolCallRecord]
    report: ReportPayload | None
    prompt_tokens: int
    completion_tokens: int
    cost_rmb: float
    latency_ms: float
    thinking_leaks: int
    metadata: dict


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _prompt_budget(messages, tools):
    estimated = estimate_tokens(_json([messages, tools]))
    if estimated >= 5999:
        raise ContextBudgetExceeded("estimated chat prompt exceeds trajectory budget")
    return estimated


# Tolerate nesting and severed blocks without recording their contents in history.
_THINK = re.compile(r"<(/?)think\s*(?:>|$)", re.I)


def _assistant(raw):
    if raw.get("role") != "assistant":
        raise ValueError("expected assistant response")
    try:
        # Normalize the entire batch atomically: a malformed sibling may be a
        # truncated action, so even a valid prefix must not be executed.
        for call in raw.get("tool_calls") or []:
            function = call.get("function", call)
            if "arguments" not in function and "args" not in function:
                raise ValueError("missing tool arguments")
        msg = PromptFormatter._message(raw)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        # This completion was already purchased. Keep its visible text, leak
        # flag and metering, but never append malformed arguments to history.
        msg = {"role": "assistant", "content": raw.get("content") or ""}
    content = msg["content"]
    if not isinstance(content, str):
        raise ValueError("expected text assistant content")
    leaked = bool(raw.get("reasoning_content") or raw.get("reasoning"))
    pieces, pos, depth = [], 0, 0
    for match in _THINK.finditer(content):
        leaked = True
        if not depth:
            pieces.append(content[pos:match.start()])
        if match[1] and not depth:
            pieces.clear()  # A missing opener makes the preceding text unsafe.
        depth = max(0, depth - 1) if match[1] else depth + 1
        pos = match.end()
    if not depth:
        pieces.append(content[pos:])
    if leaked:
        msg["content"] = "".join(pieces).strip()
    msg.setdefault("tool_calls", [])
    return msg, leaked


def _wire_messages(messages):
    result = []
    for message in messages:
        msg = PromptFormatter._message(message)
        for call in msg.get("tool_calls", []):
            function = call["function"]
            # Qwen renders string arguments verbatim, but dicts via native tojson
            # (with spaces). These bytes must match training before API transport.
            function["arguments"] = json.dumps(function["arguments"], ensure_ascii=False, allow_nan=False)
        result.append(msg)
    return result


class OpenAICompatChatClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 price_per_1m_prompt_rmb: float = 0.0, price_per_1m_completion_rmb: float = 0.0,
                 temperature: float = 0.0, timeout_sec: float = 60.0,
                 transport: httpx.BaseTransport | None = None, seed: int | None = None):
        if not all(isfinite(n) and n >= 0 for n in (price_per_1m_prompt_rmb, price_per_1m_completion_rmb)):
            raise ValueError("token prices must be nonnegative and finite")
        self.seed = seed
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.price_per_1m_prompt_rmb = price_per_1m_prompt_rmb
        self.price_per_1m_completion_rmb = price_per_1m_completion_rmb
        self.temperature, self.timeout_sec, self.transport = temperature, timeout_sec, transport

    def generate(self, messages: list[dict], tools: list[dict]) -> ChatTurnResult:
        history = _wire_messages(messages)
        estimated = _prompt_budget(history, tools)
        body = {"model": self.model, "messages": history, "temperature": self.temperature,
                "max_tokens": min(1024, 5999 - estimated), "enable_thinking": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        if self.seed is not None:
            body["seed"] = self.seed
        if tools:
            body["tools"] = tools
        start = perf_counter()
        with httpx.Client(timeout=self.timeout_sec, transport=self.transport) as http:
            response = http.post(f"{self.base_url}/chat/completions", json=body,
                                 headers={"Authorization": f"Bearer {self.api_key}"})
            response.raise_for_status()
            data = response.json()
        latency = (perf_counter() - start) * 1000
        usage = data.get("usage")
        if not isinstance(usage, dict) or not all(type(usage.get(k)) is int and usage[k] >= 0
                                                   for k in ("prompt_tokens", "completion_tokens")):
            raise ValueError("provider response is missing valid token usage; cost unknown")
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        cost = (prompt*self.price_per_1m_prompt_rmb + completion*self.price_per_1m_completion_rmb) / 1e6
        msg, leaked = _assistant(data["choices"][0]["message"])
        return ChatTurnResult(msg, LLMCallStats(prompt, completion, latency, cost, leaked))


class ScriptedChatClient:
    """No provider or charges; token counts are deterministic offline estimates."""
    def __init__(self, script_fn: Callable[[list[dict], list[dict]], dict]):
        self.script_fn = script_fn

    def generate(self, messages: list[dict], tools: list[dict]) -> ChatTurnResult:
        prompt = _prompt_budget(messages, tools)
        raw = self.script_fn(deepcopy(messages), deepcopy(tools))
        msg, leaked = _assistant(raw)
        return ChatTurnResult(msg, LLMCallStats(prompt, estimate_tokens(_json(raw)), 0.0, 0.0, leaked))
