"""Join labels only after an episode, then persist the evidence for offline inspection."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from opssleuth.agents.llm_client import AgentRunOutput
from opssleuth.eval.scorer import score_trajectory
from opssleuth.eval.stats import is_cascade_upstream_error
from opssleuth.schemas import CaseGroundTruth

FailureCategory = Literal["correct", "unvisited_root_cause", "truncated_or_buried",
                          "misjudged_in_context", "invalid_report_format"]


class EpisodeRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    experiment_id: str
    case_id: str
    seed: int
    system: str
    dataset: str
    fault_group: str
    predicted_service: str | None
    true_service: str
    status: str
    ac1: Literal[0, 1]
    ac3: Literal[0, 1]
    fault_type_hit: bool
    cascade_upstream_error: bool
    failure_category: FailureCategory
    reward: float
    tool_call_count: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    cost_rmb: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    thinking_leaks: int = Field(ge=0)
    tool_calls: list[dict]
    report: dict | None
    messages: list[dict]
    metadata: dict


def classify_failure(run: AgentRunOutput, gt: CaseGroundTruth, any_tool_truncated: bool) -> FailureCategory:
    if run.report is None:
        return "invalid_report_format"
    root = gt.root_cause_service
    if run.report.status == "diagnosed" and run.report.root_cause.service == root:
        return "correct"
    if any(c.status == "ok" and root in c.services_mentioned for c in run.tool_calls):
        return "misjudged_in_context"
    # An unsuccessful targeted query is an attempt, but never establishes an observation.
    if any_tool_truncated or any(c.args.get("service") == root for c in run.tool_calls):
        return "truncated_or_buried"
    return "unvisited_root_cause"


def build_episode_record(experiment_id: str, seed: int, run: AgentRunOutput, gt: CaseGroundTruth,
                         topology_edges: list[tuple[str, str]]) -> EpisodeRecord:
    if run.case_id != gt.case_id:
        raise ValueError("run and ground-truth case IDs differ")
    report = run.report
    diagnosed = report is not None and report.status == "diagnosed"
    pred = report.root_cause.service if diagnosed else None
    ranked = [pred, *(b.service for b in report.backup_candidates)] if diagnosed else []
    score = score_trajectory(report, run.tool_calls, gt)
    return EpisodeRecord(
        experiment_id=experiment_id, case_id=run.case_id, seed=seed, system=gt.system,
        dataset=gt.dataset, fault_group=gt.fault_group, predicted_service=pred,
        true_service=gt.root_cause_service, status=report.status if report else "invalid_report_format",
        ac1=int(score.service_hit), ac3=int(gt.root_cause_service in ranked[:3]), fault_type_hit=score.fault_hit,
        cascade_upstream_error=is_cascade_upstream_error(pred, gt.root_cause_service, topology_edges),
        failure_category=classify_failure(run, gt, run.metadata.get("any_truncated") is True),
        reward=score.total, tool_call_count=len(run.tool_calls), prompt_tokens=run.prompt_tokens,
        completion_tokens=run.completion_tokens, cost_rmb=run.cost_rmb, latency_ms=run.latency_ms,
        thinking_leaks=run.thinking_leaks,
        tool_calls=[{**asdict(c), "services_mentioned": sorted(c.services_mentioned)} for c in run.tool_calls],
        report=report.model_dump(mode="json") if report else None, messages=run.messages,
        metadata={**run.metadata, "score_breakdown": asdict(score)},
    )


def load_episodes_jsonl(path: Path) -> list[EpisodeRecord]:
    if not path.exists():
        return []
    rows, seen = [], set()
    with path.open("rb") as source:
        for line_no, line in enumerate(source, 1):
            try:
                row = EpisodeRecord.model_validate_json(line)
            except ValidationError as exc:
                # Never silently repeat a possibly billed case after a torn write.
                raise ValueError(f"{path}: invalid episode at line {line_no}; reconcile before resuming") from exc
            key = row.experiment_id, row.case_id, row.seed
            if key in seen:
                raise ValueError(f"{path}: duplicate episode {key!r} at line {line_no}")
            seen.add(key)
            rows.append(row)
    return rows


def append_episode_jsonl(path: Path, record: EpisodeRecord) -> None:
    """Durable single-writer append. A resume reader validates the entire journal first."""
    line = record.model_dump_json().encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as dest:
        if dest.seek(0, os.SEEK_END):
            dest.seek(-1, os.SEEK_END)
            if dest.read(1) != b"\n":
                # Valid JSON with no final newline can survive a torn terminator. An
                # incomplete record must be reconciled, never erased or stuck to the new one.
                load_episodes_jsonl(path)
                line = b"\n" + line
        dest.write(line)
        dest.flush()
        os.fsync(dest.fileno())


def recorded_tool_replies(record: EpisodeRecord) -> dict:
    """Look up returned payloads by the episode's canonical ID (including isolated sessions)."""
    replies = {}

    def remember(evidence):
        for entry in evidence:
            if isinstance(entry, dict) and "tool_call_id" in entry and "result" in entry:
                replies[entry["tool_call_id"]] = entry["result"]

    remember(record.metadata.get("lead_probes", []))
    sessions = [record.messages, *record.metadata.get("specialist_messages", {}).values()]
    for messages in sessions:
        for msg in messages:
            content = msg.get("content", "")
            if msg.get("role") not in ("user", "tool") or not isinstance(content, str):
                continue
            try:
                parsed = json.loads(content)
            except ValueError:
                parsed = content
            if msg["role"] == "tool" and "tool_call_id" in msg:
                replies[msg["tool_call_id"]] = parsed
            elif msg["role"] == "user" and isinstance(parsed, dict):
                # Fixed-SOP's one model call receives a prefetched evidence packet.
                remember(parsed.get("evidence", []))
    return replies


def render_episode_replay(record: EpisodeRecord, baseline_pred: str | None = None) -> str:
    """Keep wire messages and isolated specialist sessions available alongside the scored result."""
    lines = [f"{record.experiment_id} case={record.case_id} seed={record.seed} "
             f"dataset={record.dataset} system={record.system}",
             f"status={record.status} predicted={record.predicted_service} true={record.true_service} "
             f"AC@1={record.ac1} AC@3={record.ac3} fault_type_hit={record.fault_type_hit}",
             f"failure_category={record.failure_category} cascade_upstream_error={record.cascade_upstream_error} "
             f"reward={record.reward:g}",
             f"tools={record.tool_call_count} tokens(prompt/completion)={record.prompt_tokens}/{record.completion_tokens} "
             f"latency_ms={record.latency_ms:g} thinking_leaks={record.thinking_leaks}",
             f"known_cost_rmb={record.cost_rmb:g} cost_complete={record.metadata.get('cost_complete', True)}"]
    if baseline_pred is not None or "baseline_pred" in record.metadata:
        baseline = baseline_pred if baseline_pred is not None else record.metadata["baseline_pred"]
        lines.append(f"baseline_pred={baseline}")
    for label, value in (("Tool calls", record.tool_calls), ("Messages", record.messages),
                         ("Final report", record.report), ("Audit metadata (raw probes) / specialist sessions", record.metadata)):
        lines.append(f"{label}:\n{json.dumps(value, ensure_ascii=False, indent=2)}")
    return "\n".join(lines)
