"""Independent, append-only episodes backed only by the precomputed telemetry toolbox."""
from copy import deepcopy
import json
from inspect import signature
import random

from pydantic import ValidationError

from opssleuth.eval.scorer import ToolCallRecord, score_trajectory
from opssleuth.schemas import CaseGroundTruth, ReportPayload, TimeWindow
from opssleuth.telemetry.anonymizer import ServiceAnonymizer
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.telemetry.windows import default_windows
from opssleuth.tools.core import TelemetryToolbox

TOOLS = frozenset({"get_topology", "detect_anomalies", "query_metrics", "search_logs",
                   "query_traces", "submit_report"})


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


class OpsSleuthRolloutEnv:
    def __init__(self, store: PrecomputedCaseStore, gt_map: dict[str, CaseGroundTruth],
                 anonymize_prob: float = 0.5, max_turns: int = 8):
        if not 0 <= anonymize_prob <= 1 or not 1 <= max_turns <= 8:
            raise ValueError("require probability in [0, 1] and 1 to 8 turns")
        self._store, self._labels = store, gt_map
        self.anonymize_prob, self.max_turns = anonymize_prob, max_turns
        self.terminated = True

    def reset(self, case_id: str, baseline_window: TimeWindow | None = None,
              target_window: TimeWindow | None = None, seed: int = 0):
        original = self._store.get_case(case_id)
        if (baseline_window is None) != (target_window is None):
            raise ValueError("provide both windows or neither")
        if baseline_window is None:
            baseline_window, target_window = default_windows(original.retention_window)
        base, target = (TimeWindow.model_validate(v) for v in (baseline_window, target_window))
        for window in (base, target):
            self._store.check_window(case_id, window)
        self.baseline_window, self.target_window = base.model_copy(), target.model_copy()
        self.effective_gt = self._labels[case_id].model_copy(deep=True)
        case = original
        if random.Random(seed).random() < self.anonymize_prob:
            case, mapping = ServiceAnonymizer.anonymize(original, seed)
            gt = self.effective_gt
            name = mapping.get(gt.root_cause_service, f"svc_{len(mapping)+1:02d}")
            self.effective_gt = gt.model_copy(update={"root_cause_service": name,
                                                       "fault_group": f"{gt.system}::{name}::{gt.fault_type}"})
        # Neither filenames, labels nor the anonymization mapping enter this store.
        self.toolbox = TelemetryToolbox(PrecomputedCaseStore({case_id: case}), case_id)
        self.report = None
        self._score = None
        self.terminated = False
        self.tool_calls = []
        self.env_token_mask = []
        self.messages = [{"role": "user", "content": (
            f"Investigate baseline [{base.start_ts},{base.end_ts}) and target "
            f"[{target.start_ts},{target.end_ts}). Cite call IDs tc1, tc2, ... in order. "
            "Use submit_report to finish.")}]

    def call_tool(self, name: str, arguments: dict) -> str:
        if self.terminated:
            return '{"status": "error", "code": "EPISODE_TERMINATED"}'
        call_id = f"tc{len(self.tool_calls)+1}"
        # Project to JSON once. Models and callers cannot subsequently mutate the recorded action.
        try:
            action = json.loads(json.dumps(arguments, default=_json_default, allow_nan=False))
            if not isinstance(action, dict):
                raise ValueError("invalid arguments object")
        except (ValueError, TypeError):
            action, malformed = {}, True
        else:
            malformed = False
        recorded_args = action
        args = deepcopy(action)
        try:
            if name not in TOOLS or malformed:
                raise ValueError("invalid tool or arguments")
            if name in {"detect_anomalies", "query_metrics", "query_traces"}:
                for key in ("baseline_window", "target_window"):
                    args[key] = TimeWindow.model_validate(args.get(key, getattr(self, key)))
            if name == "search_logs":
                args["window"] = TimeWindow.model_validate(args.get("window", self.target_window))
            tool = getattr(self.toolbox, name)
            call = signature(tool).bind(**args)
            call.apply_defaults()
            recorded_args = json.loads(json.dumps(call.arguments, default=_json_default, allow_nan=False))
            reply = tool(**args)
        except (ValidationError, TypeError, ValueError, KeyError):
            reply = {"status": "error", "code": "INVALID_TOOL_ARGUMENTS"}
        if name == "submit_report" and reply.get("status") == "accepted":
            self.report = ReportPayload.model_validate(action["payload"])
        status = reply["status"]
        if status not in {"ok", "unavailable"}:
            status = "ok" if status == "accepted" else "error"
        wire = json.dumps(reply, ensure_ascii=False, allow_nan=False)
        self.tool_calls.append(ToolCallRecord(call_id, name, recorded_args, status,
                                             _observed_services(name, action, reply)))
        self.messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": call_id,
             "function": {"name": name, "arguments": deepcopy(action)}}]},
            {"role": "tool", "tool_call_id": call_id, "name": name, "content": wire},
        ])
        self.env_token_mask = []  # materialized only against an explicit tokenizer
        if name == "submit_report" or len(self.tool_calls) >= self.max_turns:
            self.terminated = True
            self._score = self.compute_reward()
        return wire

    def compute_reward(self) -> float:
        if self._score is not None:
            return self._score
        return score_trajectory(self.report, self.tool_calls, self.effective_gt).total

    def last_turn_mask_role(self) -> int:
        return int(self.messages[-1]["role"] == "assistant")

    def token_trajectory(self, formatter, tokenizer) -> tuple[list[int], list[int]]:
        """Mark actual token ranges of these replayed actions; TRL masks sampled GPU IDs itself."""
        ids, mask = [], []
        def extend(rendered, role):
            if rendered[:len(ids)] != ids:
                raise ValueError("chat template rewrote an earlier token prefix")
            mask.extend([role] * (len(rendered) - len(ids)))
            ids.extend(rendered[len(ids):])

        for pos, message in enumerate(self.messages):
            if message["role"] == "assistant":
                # The assistant header is supplied by the environment, not sampled by the policy.
                extend(formatter.format_messages(self.messages[:pos], tokenizer,
                                                 add_generation_prompt=True), 0)
            rendered = formatter.format_messages(self.messages[:pos+1], tokenizer)
            assistant = message["role"] == "assistant"
            end = len(rendered)
            if assistant and getattr(tokenizer, "eos_token_id", None) is not None:
                # Qwen stops sampling at EOS. TRL supplies trailing template whitespace
                # in the next tool suffix; it must never count toward the policy loss.
                while end > len(ids) and not tokenizer.decode(rendered[end-1:end]).strip():
                    end -= 1
                if not end or rendered[end-1] != tokenizer.eos_token_id:
                    end = len(rendered)
            extend(rendered[:end], int(assistant))
            extend(rendered, 0)
        self.env_token_mask = mask.copy()
        return ids, mask
