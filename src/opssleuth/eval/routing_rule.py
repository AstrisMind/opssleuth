"""Shared routing decision; usable by the dependency-free replay CLI."""

def should_escalate(record, policy, tau):
    if policy not in ("confidence_and_failure","failure_or_abstention") or not 0<=tau<=1:
        raise ValueError("invalid routing policy or threshold")
    if record.status!="diagnosed":
        return True, "abstention" if record.status=="insufficient_evidence" else "invalid_format"
    if policy=="confidence_and_failure":
        if record.report is None:
            return True,"invalid_format"
        if record.report["root_cause"]["confidence"]<tau:
            return True,"low_confidence"
    return False,"retained"
