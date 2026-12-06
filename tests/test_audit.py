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


def test_clean_availability_and_precise_signatures():
    from dataclasses import replace
    import pandas as pd
    from opssleuth.data.rcaeval_loader import RawCaseTelemetry
    from opssleuth.schemas import CaseGroundTruth

    gt = CaseGroundTruth(case_id="x", dataset="RE3", system="sock_shop", root_cause_service="db",
                         fault_type="f1", fault_group="ss::db::f1", inject_ts=4)
    messages = ["Segmentation fault", "RPC fault", "Spring dependency inject", "tc normal",
                "chaosblade started", "chaos-mesh started", "tc qdisc add"]
    logs = pd.DataFrame({"ts": range(7), "service": ["db"] * 4 + ["only-injector"] * 3,
                         "level": "ERROR", "message": messages})
    metrics = pd.DataFrame({"ts": [1, 8], "service": ["db", "db"], "page_fault_count": [2, 3]})
    raw = RawCaseTelemetry("x", "sock_shop", metrics, logs, None)
    clean, row = audit_and_scrub_case(raw, gt)
    assert clean.logs.message.tolist() == messages[:4]
    assert "page_fault_count" in clean.metrics and row.service_count == 1
    assert {"chaosblade", "chaos-mesh", "tc qdisc"} <= set(row.injector_hits)
    only_artifacts = replace(raw, logs=logs.iloc[4:], metrics=metrics.rename(
        columns={"page_fault_count": "netem_drops"}))
    _, empty = audit_and_scrub_case(only_artifacts, gt)
    assert not empty.has_metrics and not empty.has_logs and empty.service_count == 0


def test_timestamp_aliases_and_units_on_each_modality():
    import pandas as pd
    from opssleuth.data.rcaeval_loader import _logs, _metrics, _traces

    sec = 1_700_000_000
    for alias in ("ts", "time", "timestamp", "startTime"):
        for scale in (1, 10**3, 10**6, 10**9):
            stamp = sec * scale + (scale - 1)
            logs = _logs(pd.DataFrame({alias: [stamp], "container_name": ["db"], "message": ["ok"]}))
            metrics = _metrics(pd.DataFrame({alias: [stamp], "db_cpu": [2]}))
            traces = _traces(pd.DataFrame({alias: [stamp], "caller": ["front"], "callee": ["db"],
                                           "duration_ms": [1], "error": [False]}))
            assert [f.ts.item() for f in (logs, metrics, traces)] == [sec] * 3
            assert set(metrics) == {"ts", "service", "cpu"}


def test_duplicate_parent_key_and_mixed_trace_status():
    import pandas as pd
    from opssleuth.data.rcaeval_loader import _traces

    frame = pd.DataFrame({
        "time": [1] * 6, "traceID": ["A"] * 6, "spanID": ["p", "p", "a", "b", "c", "d"],
        "parentSpanID": ["", "", "p", "p", "p", "p"], "duration": [3000] * 6,
        "serviceName": ["front", "another", "db", "db", "db", "db"],
        "statusCode": [0, 0, "OK", "ERROR", "0", 2],
    })
    edges = _traces(frame)
    assert edges.caller.tolist() == ["front"] * 4
    assert edges.error.tolist() == [False, True, False, True]


def test_trace_display_time_does_not_shadow_epoch_start_time():
    import pandas as pd
    from opssleuth.data.rcaeval_loader import _traces

    spans = pd.DataFrame({"time": ["21:24", "21:25"],
                          "startTime": [1_700_000_000_123_456, 1_700_000_001_123_456],
                          "spanID": ["01", "02"], "parentSpanID": ["", "01"], "traceID": ["t", "t"],
                          "serviceName": ["front", "db"], "duration": [4000, 1000], "statusCode": [0, 0]})
    assert _traces(spans).ts.tolist() == [1_700_000_001]
