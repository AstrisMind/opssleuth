"""Shared contracts; ground truth is never a field on runtime telemetry."""
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator


class TimeWindow(BaseModel):
    start_ts: int
    end_ts: int

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.end_ts <= self.start_ts:
            raise ValueError("end_ts must be greater than start_ts")
        return self


class EvidenceRef(BaseModel):
    tool_call_id: str
    service: str
    signal: Literal["metric", "log", "trace"]
    observation: str


Confidence = Annotated[float, Field(ge=0, le=1)]


CONFIDENCE_BUDGET = "root_cause.confidence + sum(backup_candidates[].confidence) <= 1.0"


class RootCausePrediction(BaseModel):
    service: str | None
    fault_type: str | None = Field(description="Use cpu|mem|disk|delay|loss|socket only when clear; otherwise or for code faults use null.")
    confidence: Confidence = Field(description=CONFIDENCE_BUDGET)


class BackupCandidate(BaseModel):
    service: str
    confidence: Confidence = Field(description=CONFIDENCE_BUDGET)


class ReportPayload(BaseModel):
    status: Literal["diagnosed", "insufficient_evidence"]
    root_cause: RootCausePrediction
    backup_candidates: list[BackupCandidate] = Field(max_length=2, description=CONFIDENCE_BUDGET)
    evidence_refs: list[EvidenceRef]
    observed_facts: list[str]
    next_readonly_checks: list[str]
    suggested_remediation: str

    @model_validator(mode="after")
    def check_report(self) -> Self:
        primary = self.root_cause
        if self.status == "diagnosed" and not (primary.service or "").strip():
            raise ValueError("diagnosed requires a root cause service")
        names = [b.service.strip() for b in self.backup_candidates]
        if "" in names or len(set(names)) != len(names):
            raise ValueError("backup service names must be nonempty and distinct")
        if (primary.service or "").strip() in names:
            raise ValueError("backup duplicates the root cause service")
        if primary.confidence + sum(b.confidence for b in self.backup_candidates) > 1 + 1e-6:
            raise ValueError("combined confidence exceeds one")
        if self.status == "insufficient_evidence" and not self.next_readonly_checks:
            raise ValueError("insufficient evidence requires a next readonly check")
        return self


class CaseGroundTruth(BaseModel):
    case_id: str
    dataset: Literal["RE2", "RE3"]
    system: str
    root_cause_service: str
    fault_type: str
    fault_group: str
    inject_ts: int


class CaseAuditRow(BaseModel):
    case_id: str
    dataset: str
    system: str
    fault_group: str
    has_metrics: bool
    has_logs: bool
    has_traces: bool
    start_ts: int
    end_ts: int
    pre_fault_sec: int
    post_fault_sec: int
    service_count: int
    injector_hits: list[str]


class SplitManifest(BaseModel):
    seed: int
    sealed: bool
    split_kind_id: Literal["group_split", "held_out_run"]
    sha256: str
    splits: dict[Literal["train", "dev", "test_id", "test_cross_system"], list[str]]
