import pytest
from pydantic import ValidationError
from opssleuth.schemas import (
    BackupCandidate, EvidenceRef, ReportPayload, RootCausePrediction, TimeWindow
)


def test_time_window_rejects_inverted_range():
    with pytest.raises(ValidationError):
        TimeWindow(start_ts=1000, end_ts=1000)


def test_diagnosed_report_requires_service_and_max_two_backups():
    with pytest.raises(ValidationError):
        ReportPayload(
            status="diagnosed",
            root_cause=RootCausePrediction(service=None, fault_type="cpu", confidence=0.8),
            backup_candidates=[],
            evidence_refs=[],
            observed_facts=["high latency"],
            next_readonly_checks=[],
            suggested_remediation="scale",
        )
    with pytest.raises(ValidationError):
        ReportPayload(
            status="diagnosed",
            root_cause=RootCausePrediction(service="cart", fault_type="cpu", confidence=0.6),
            backup_candidates=[
                BackupCandidate(service="a", confidence=0.1),
                BackupCandidate(service="b", confidence=0.1),
                BackupCandidate(service="c", confidence=0.1),
            ],
            evidence_refs=[],
            observed_facts=["x"],
            next_readonly_checks=[],
            suggested_remediation="x",
        )


def test_confidence_sum_must_not_exceed_one():
    with pytest.raises(ValidationError):
        ReportPayload(
            status="diagnosed",
            root_cause=RootCausePrediction(service="cart", fault_type="cpu", confidence=0.8),
            backup_candidates=[BackupCandidate(service="db", confidence=0.3)],
            evidence_refs=[],
            observed_facts=["x"],
            next_readonly_checks=[],
            suggested_remediation="x",
        )


def test_insufficient_evidence_allows_null_service_but_requires_next_checks():
    payload = ReportPayload(
        status="insufficient_evidence",
        root_cause=RootCausePrediction(service=None, fault_type=None, confidence=0.0),
        backup_candidates=[],
        evidence_refs=[
            EvidenceRef(tool_call_id="tc_1", service="frontend", signal="metric", observation="p99 up")
        ],
        observed_facts=["frontend p99 up"],
        next_readonly_checks=["inspect downstream db slow query log"],
        suggested_remediation="",
    )
    assert payload.status == "insufficient_evidence"
    with pytest.raises(ValidationError):
        ReportPayload(
            status="insufficient_evidence",
            root_cause=RootCausePrediction(service=None, fault_type=None, confidence=0.0),
            backup_candidates=[],
            evidence_refs=[],
            observed_facts=["x"],
            next_readonly_checks=[],
            suggested_remediation="",
        )


@pytest.mark.parametrize("names", [["   "], ["db", " db "]])
def test_backup_names_nonempty_and_unique(names):
    with pytest.raises(ValidationError):
        ReportPayload(status="diagnosed", root_cause=RootCausePrediction(
            service="frontend", fault_type="cpu", confidence=0.5),
            backup_candidates=[BackupCandidate(service=n, confidence=0.1) for n in names],
            evidence_refs=[], observed_facts=[], next_readonly_checks=[], suggested_remediation="")
