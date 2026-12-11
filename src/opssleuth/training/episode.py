"""Label-free action history and tool dispatch shared by serving and rollout replay."""
from copy import copy, deepcopy
from functools import lru_cache
from inspect import signature
import json
from typing import get_type_hints

from pydantic import TypeAdapter

from opssleuth.eval.scorer import ToolCallRecord
from opssleuth.schemas import ReportPayload, TimeWindow
from opssleuth.telemetry.windows import default_windows
from opssleuth.tools.core import TelemetryToolbox
from opssleuth.tools.truncation import estimate_tokens
from .prompt_formatter import PromptFormatter

SYSTEM = ("You are a read-only SRE. Inspect telemetry before diagnosing. Call IDs are tc1, tc2, etc. "
          "Use evidence_refs for actual observations. End with submit_report. "
          "When calls_remaining is 1, call submit_report immediately.")
TOOLS = frozenset({"get_topology", "detect_anomalies", "query_metrics", "search_logs",
                   "query_traces", "submit_report"})


def _call_header(identifier, remaining):
    header = {"tool_call_id": identifier, "calls_remaining": remaining}
    if remaining == 1:
        header["action_required"] = "FINAL_CALL_USE_submit_report_NOW"
    return header


# Replacing the header's braces with the comma and space of a larger JSON
# object costs the same. Specialist IDs are longer, but have no report reminder.
_HEADER_TOKENS = max(estimate_tokens(json.dumps(_call_header("tc8", 1))),
                     estimate_tokens(json.dumps(_call_header("tc_metric_8", 0))))


def _observed_services(name, args, reply):
    """Credit only visible, nonempty evidence. Never use echoed input labels or log prose."""
    if reply.get("status") != "ok":
        return set()
    if name == "detect_anomalies":
        return {item["service"] for item in reply["anomalies"]}
    if name == "query_metrics":
        svc = reply.get("service")
        if svc and reply.get("base_val") is not None and reply.get("target_val") is not None:
            return {svc}
    if name == "search_logs":
        # The hit was emitted by this scoped service; names embedded in its text aren't facts.
        content = reply.get("content", "")
        if content.removeprefix("<telemetry_data>").removesuffix("</telemetry_data>").strip():
            return {args["service"]}
    if name in {"query_traces", "get_topology"}:
        names = set(reply.get("services", []))
        for edge in reply["edges"]:
            if name == "get_topology" or any(edge.get(k) is not None
                                              for k in ("error_rate_delta", "p95_ms_delta")):
                names.update((edge["caller"], edge["callee"]))
        return names
    return set()


def _json_default(value):
    if isinstance(value, TimeWindow):
        return value.model_dump()
    raise TypeError("non-JSON argument")


TERMINATED = '{"status": "error", "code": "EPISODE_TERMINATED"}'


def episode_windows(store, case_id, base_w=None, targ_w=None):
    if (base_w is None) != (targ_w is None):
        raise ValueError("provide both windows or neither")
    if base_w is None:
        base_w, targ_w = default_windows(store.get_case(case_id).retention_window)
    base, target = (TimeWindow.model_validate(w) for w in (base_w, targ_w))
    for w in (base, target):
        store.check_window(case_id, w)
    return base.model_copy(), target.model_copy()


@lru_cache
def _adapters(name):
    hints = get_type_hints(getattr(TelemetryToolbox, name))
    return {key: TypeAdapter(hint) for key, hint in hints.items() if key != "return"}


def _as_json(value):
    return json.loads(json.dumps(value, default=_json_default, ensure_ascii=False, allow_nan=False))


class TelemetryEpisode:
    """Only read-only tools, observed windows, and policy-generated actions enter this state."""
    def __init__(self, toolbox, base, target, max_turns=8, invoke=None):
        if type(max_turns) is not int or not 1 <= max_turns <= 8:
            raise ValueError("require 1 to 8 turns")
        # Leave room for the JSON call metadata, including specialist-prefixed IDs.
        # Budget before pagination/log truncation so cursors and evidence stay accurate.
        self.toolbox = copy(toolbox)
        self.toolbox.max_tokens = min(toolbox.max_tokens, 350 - _HEADER_TOKENS)
        self.invoke, self.max_turns = invoke, max_turns
        self.baseline_window, self.target_window = base, target
        self.report, self.terminated, self.turns = None, False, 0
        self.tool_calls = []
        self.messages = [{"role": "user", "content": (
            f"Investigate baseline [{base.start_ts},{base.end_ts}) and target "
            f"[{target.start_ts},{target.end_ts}). Cite call IDs tc1, tc2, ... in order. "
            f"Tool call budget: {max_turns} total, including submit_report. "
            f"At most {max_turns - 1} investigative calls; reserve the final call for submit_report.")}]

    def _execute(self, identifier, name, action, malformed=False):
        recorded_args = action
        args = deepcopy(action)
        try:
            if name not in TOOLS or malformed:
                raise ValueError("invalid tool or arguments")
            if name in {"detect_anomalies", "query_metrics", "query_traces"}:
                for key in ("baseline_window", "target_window"):
                    args[key] = TimeWindow.model_validate(
                        getattr(self, key) if args.get(key) is None else args[key])
            if name == "search_logs":
                args["window"] = TimeWindow.model_validate(
                    self.target_window if args.get("window") is None else args["window"])
            tool = getattr(self.toolbox, name)
            call = signature(tool).bind(**args)
            call.apply_defaults()
            recorded_args = _as_json(call.arguments)
            # Validate before either transport: FastMCP otherwise accepts e.g. "8" as an int.
            for key, adapter in _adapters(name).items():
                adapter.validate_python(call.arguments[key], strict=True)
        except (TypeError, ValueError, KeyError):
            reply = {"status": "error", "code": "INVALID_TOOL_ARGUMENTS"}
        else:
            reply = self.invoke(name, recorded_args) if self.invoke is not None else tool(**args)
        if name == "submit_report" and reply["status"] == "accepted":
            self.report = ReportPayload.model_validate(action["payload"])
        status = reply["status"]
        status = status if status in {"ok", "unavailable"} else ("ok" if status == "accepted" else "error")
        self.tool_calls.append(ToolCallRecord(identifier, name, recorded_args, status,
                                             _observed_services(name, action, reply)))
        if name != "submit_report":
            reply = {**_call_header(identifier, self.max_turns - len(self.tool_calls)), **reply}
        if name == "submit_report" or len(self.tool_calls) >= self.max_turns:
            self.terminated = True
        return json.dumps(reply, ensure_ascii=False, allow_nan=False)

    def apply_turn(self, assistant, *, malformed=False):
        if self.terminated:
            raise ValueError("cannot append to a terminated episode")
        msg = PromptFormatter._message(assistant)
        if msg["role"] != "assistant":
            raise ValueError("expected assistant turn")
        calls = msg.get("tool_calls", [])
        for i, call in enumerate(calls, start=len(self.tool_calls)+1):
            call["id"] = f"tc{i}"
        self.messages.append(msg)
        self.turns += 1
        for call in calls:
            f, identifier = call["function"], call["id"]
            wire = (TERMINATED if self.terminated else
                    self._execute(identifier, f["name"], f["arguments"], malformed))
            self.messages.append({"role": "tool", "tool_call_id": identifier,
                                  "name": f["name"], "content": wire})
        if not calls or self.turns >= self.max_turns:
            self.terminated = True

    def call_tool(self, name: str, arguments: dict) -> str:
        """Legacy one-action rollout API; trainers receive the exact wire result."""
        if self.terminated:
            return TERMINATED
        try:
            action = _as_json(arguments)
            if not isinstance(action, dict):
                raise ValueError("invalid arguments object")
        except (ValueError, TypeError):
            action, malformed = {}, True
        else:
            malformed = False
        self.apply_turn({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": name, "arguments": action}}]}, malformed=malformed)
        return self.messages[-1]["content"]
