from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.audit import audit_and_scrub_case, run_audit_suite


def test_loader_separates_ground_truth_and_detects_missing_traces(synthetic_rcaeval_dir):
    raw_cases, ground_truths = load_rcaeval_cases(synthetic_rcaeval_dir)
    assert len(raw_cases) == len(ground_truths) > 0
    by_id = {c.case_id: c for c in raw_cases}
    ss_cases = [c for c in raw_cases if c.system == "sock_shop"]
    assert ss_cases and all(c.traces is None for c in ss_cases)
    # Raw telemetry objects must never carry label attributes
    for c in raw_cases:
        assert not hasattr(c, "root_cause_service")
        assert not hasattr(c, "inject_ts")
        assert c.case_id in by_id


def test_audit_detects_and_scrubs_injector_artifacts(synthetic_rcaeval_dir, tmp_path):
    raw_cases, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt_map = {g.case_id: g for g in gts}
    hits_found = 0
    for raw in raw_cases:
        scrubbed, row = audit_and_scrub_case(raw, gt_map[raw.case_id])
        assert row.post_fault_sec > 0
        if row.injector_hits:
            hits_found += 1
        if scrubbed.logs is not None:
            joined = " ".join(scrubbed.logs["message"].astype(str).tolist()).lower()
            assert "stress-ng" not in joined
            assert "netem" not in joined
    assert hits_found >= 1

    rows = run_audit_suite(synthetic_rcaeval_dir, tmp_path)
    assert (tmp_path / "data_audit.csv").exists()
    assert (tmp_path / "leakage_scan.json").exists()
    assert len(rows) == len(raw_cases)


def test_upstream_parquet_layout_keeps_labels_out_and_normalizes_units(tmp_path):
    import pandas as pd

    start = 1_700_000_000
    case = tmp_path / "re3tt_ts-db_f1_1"
    case.mkdir()
    (case / "inject_time.txt").write_text(str(start + 60))
    (case / "root_cause.txt").write_text("private root-cause log")
    pd.DataFrame({
        "time": [start, start + 120], "ts-db_cpu": [1., 9.],
        "ts-db_NETEM_drops": [1., 0.], "ts-db_distress": [3., 5.],
        "ts-db_fault_inject_count": [0., 1.], "ts-db_system_cpu": [3., 5.],
        "root_cause_service": ["private-label"] * 2, "inject_ts": [start + 60] * 2,
    }).to_parquet(case / "metrics.parquet", index=False)
    pd.DataFrame({
        "timestamp": [(start + 1) * 10**9, (start + 2) * 10**9],
        "container_name": ["ts-db"] * 2, "message": ["STRESS-NG launched", "distress signal"],
        "fault_description": ["private-label"] * 2,
    }).to_parquet(case / "logs.parquet", index=False)
    pd.DataFrame({
        "time": [start, start + 3], "traceID": ["01", "01"], "spanID": ["01", "02"],
        "parentSpanID": ["", "01"], "serviceName": ["ts-ui", "ts-db"],
        "duration": [5000, 3000], "statusCode": [0, 2], "label": ["private-label"] * 2,
    }).to_parquet(case / "traces.parquet", index=False)

    assert load_rcaeval_cases(tmp_path, datasets=("RE2",)) == ([], [])
    [raw], [gt] = load_rcaeval_cases(tmp_path)
    assert gt.root_cause_service == "ts-db" and gt.fault_type.lower() == "f1"
    assert "ts-db" not in raw.case_id and "f1_1" not in raw.case_id
    for frame in (raw.metrics, raw.logs, raw.traces):
        assert "private-label" not in frame.to_string()
        assert not {"root_cause_service", "inject_ts", "fault_description", "label"} & set(frame)
    clean, row = audit_and_scrub_case(raw, gt)
    assert (row.start_ts, row.end_ts, row.pre_fault_sec, row.post_fault_sec) == (
        start, start + 120, 60, 60,
    )
    assert row.service_count == 2
    assert not any("netem" in col.lower() for col in clean.metrics)
    assert "distress" in clean.metrics
    assert {"netem", "stress-ng", "fault_inject"} <= set(row.injector_hits)
    assert "fault_inject_count" not in clean.metrics and "system_cpu" in clean.metrics
    assert clean.logs.message.tolist() == ["distress signal"]
    assert clean.logs.ts.tolist() == [start + 2]
    assert clean.traces[["caller", "callee", "duration_ms", "error"]].values.tolist() == [
        ["ts-ui", "ts-db", 3.0, True]
    ]
