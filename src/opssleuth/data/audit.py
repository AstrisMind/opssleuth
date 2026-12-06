"""Per-case, offline audit. Only the scrubbed object may continue to precomputation."""
from dataclasses import replace
import json
from pathlib import Path
import re

import pandas as pd

from opssleuth.schemas import CaseAuditRow, CaseGroundTruth
from .rcaeval_loader import RawCaseTelemetry, iter_cases


INJECTOR_PATTERNS: tuple[str, ...] = (
    "stress-ng", "stress", "netem", "chaos-mesh", "chaosblade", "chaos",
    "inject_time", "fault_inject", "tc qdisc",
)
# Underscores and punctuation delimit telemetry tokens (e.g. cpu_netem_drops).
_PATTERNS = {
    term: re.compile(r"(?<![^\W_])" + re.escape(term).replace(r"\ ", r"\s+") + r"(?![^\W_])", re.I)
    for term in INJECTOR_PATTERNS
}


def audit_and_scrub_case(raw: RawCaseTelemetry, gt: CaseGroundTruth) -> tuple[RawCaseTelemetry, CaseAuditRow]:
    if raw.case_id != gt.case_id or raw.system != gt.system:
        raise ValueError("telemetry/ground-truth mismatch")
    metrics, logs, traces = raw.metrics, raw.logs, raw.traces
    frames = [f for f in (metrics, logs, traces) if f is not None and not f.empty]
    if not frames:
        raise ValueError(f"no recorded timestamps for case {raw.case_id}")
    start = int(min(f["ts"].min() for f in frames))
    end = int(max(f["ts"].max() for f in frames))
    hits = set()
    dropped = set()
    bad_logs = pd.Series(False, index=logs.index) if logs is not None else None
    bad_services = set()
    for term, pattern in _PATTERNS.items():
        columns = {c for c in metrics if pattern.search(c)}
        # In the HF format the service prefix was also part of the original column name.
        prefixes = {s for s in metrics["service"].dropna().unique() if pattern.search(s)}
        if columns or prefixes:
            hits.add(term)
            dropped.update(columns)
            bad_services.update(prefixes)
        if logs is not None:
            mask = logs["message"].str.contains(pattern, na=False)
            if mask.any():
                hits.add(term)
                bad_logs |= mask
    clean_metrics = metrics.loc[~metrics["service"].isin(bad_services)].drop(columns=sorted(dropped))
    clean_logs = logs.loc[~bad_logs].copy() if logs is not None else None
    value_cols = clean_metrics.columns.difference(["ts", "service"])
    clean_metrics = clean_metrics.dropna(subset=value_cols, how="all")
    services = {s for frame in (clean_metrics, clean_logs, traces) if frame is not None
                for col in ("service", "caller", "callee") if col in frame
                for s in frame[col].dropna().unique()}
    row = CaseAuditRow(
        case_id=gt.case_id, system=gt.system, dataset=gt.dataset, fault_group=gt.fault_group,
        has_metrics=not clean_metrics.empty, has_logs=clean_logs is not None and not clean_logs.empty,
        has_traces=traces is not None and not traces.empty, start_ts=start, end_ts=end,
        pre_fault_sec=gt.inject_ts - start, post_fault_sec=end - gt.inject_ts,
        service_count=len(services), injector_hits=sorted(hits),
    )
    return replace(raw, metrics=clean_metrics, logs=clean_logs), row


def run_audit_suite(raw_dir: Path, out_dir: Path) -> list[CaseAuditRow]:
    rows = [audit_and_scrub_case(raw, gt)[1] for raw, gt in iter_cases(raw_dir, ("RE2", "RE3"))]
    if not rows:
        raise ValueError("no RE2/RE3 cases found")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [row.model_dump() | {"injector_hits": json.dumps(row.injector_hits)} for row in rows]
    pd.DataFrame(records).to_csv(out_dir / "data_audit.csv", index=False)
    (out_dir / "leakage_scan.json").write_text(json.dumps(
        {row.case_id: row.injector_hits for row in rows}, indent=2, sort_keys=True) + "\n")
    return rows
