"""Reward grounded answers; judge citations against the actual bounded tool returns."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from opssleuth.schemas import CaseGroundTruth, ReportPayload


@dataclass(frozen=True)
class ToolCallRecord:
    tool_call_id: str
    tool_name: str
    args: dict
    status: Literal["ok", "unavailable", "error"]
    services_mentioned: set[str]  # Extracted from the returned evidence, not requested services.


@dataclass(frozen=True)
class ScoreBreakdown:
    total: float
    format_ok: bool
    service_hit: bool
    fault_hit: bool
    evidence_valid: bool
    brier_bonus: float
    efficiency_penalty: float


_SIGNAL = {"detect_anomalies": "metric", "query_metrics": "metric", "search_logs": "log",
           "query_traces": "trace"}
_TELEMETRY = set(_SIGNAL) | {"get_topology"}


def score_trajectory(report: ReportPayload | None, tool_calls: list[ToolCallRecord],
                     gt: CaseGroundTruth, injection_target: str | None = None) -> ScoreBreakdown:
    if report is None:
        return ScoreBreakdown(-1., False, False, False, False, 0., 0.)
    pred = report.root_cause
    if injection_target is not None and pred.service == injection_target:
        return ScoreBreakdown(0., True, False, False, False, 0., 0.)

    # Ambiguous/missing IDs cannot ground a claim or count as an independently verified call.
    counts = Counter(c.tool_call_id for c in tool_calls)
    valid = {c.tool_call_id: c for c in tool_calls
             if c.tool_call_id.strip() and counts[c.tool_call_id] == 1 and c.status == "ok"
             and c.tool_name in _TELEMETRY}
    if report.status == "insufficient_evidence":
        return ScoreBreakdown(.15 if len(valid) >= 2 else 0., True, False, False, False, 0., 0.)

    evidence = any(
        (c := valid.get(ref.tool_call_id)) is not None
        and ref.service == pred.service and ref.service in c.services_mentioned
        and ref.signal == _SIGNAL.get(c.tool_name) and bool(ref.observation.strip())
        and (gt.dataset == "RE3" or ref.signal in {"metric", "trace"})
        for ref in report.evidence_refs
    )
    service_hit = pred.service == gt.root_cause_service
    # RE3 fault labels are local to each system and not scored.
    fault_hit = gt.dataset == "RE2" and pred.fault_type == gt.fault_type
    bonus, penalty = 0., 0.
    if not service_hit:
        bonus = .1 * (1. - pred.confidence**2)
        total = bonus
    elif not evidence:
        total = .2
    else:
        bonus = .2 * (1. - (1. - pred.confidence)**2)
        penalty = .03 * max(0, len(tool_calls) - 6) + .05 * sum(c.status == "error" for c in tool_calls)
        total = max(.8, 1. + .3 * fault_hit + bonus - penalty)
    return ScoreBreakdown(total, True, service_hit, fault_hit, evidence, bonus, penalty)
