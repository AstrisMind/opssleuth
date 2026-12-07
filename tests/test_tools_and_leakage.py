import json, time
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.schemas import TimeWindow
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.tools.core import TelemetryToolbox
from opssleuth.tools.mcp_server import create_mcp_server, invoke_mcp_tool
from opssleuth.tools.truncation import estimate_tokens


def _build_store(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt_map = {g.case_id: g for g in gts}
    cases = {
        r.case_id: precompute_case(audit_and_scrub_case(r, gt_map[r.case_id])[0])
        for r in raws
    }
    return PrecomputedCaseStore(cases), gt_map


def test_missing_traces_returns_unavailable_not_error(synthetic_rcaeval_dir):
    store, _ = _build_store(synthetic_rcaeval_dir)
    ss_id = next(cid for cid, c in store.cases.items() if c.system == "sock_shop")
    pc = store.get_case(ss_id)
    mid = (pc.retention_window.start_ts + pc.retention_window.end_ts) // 2
    base_w = TimeWindow(start_ts=pc.retention_window.start_ts, end_ts=mid)
    targ_w = TimeWindow(start_ts=mid, end_ts=pc.retention_window.end_ts)
    tb = TelemetryToolbox(store, ss_id)

    res = tb.query_traces(base_w, targ_w)
    assert res["status"] == "unavailable"
    assert res["reason"] == "traces_not_collected"


def test_search_logs_wraps_telemetry_data_prioritizes_errors_and_caps_350_tokens(synthetic_rcaeval_dir):
    store, _ = _build_store(synthetic_rcaeval_dir)
    tt_id = next(cid for cid, c in store.cases.items() if c.system == "train_ticket")
    pc = store.get_case(tt_id)
    tb = TelemetryToolbox(store, tt_id, max_tokens=350)

    res = tb.search_logs(service="ts-db", window=pc.retention_window)
    serialized = json.dumps(res, ensure_ascii=False)
    assert "<telemetry_data>" in res["content"]
    assert "</telemetry_data>" in res["content"]
    assert "ERROR" in res["content"]
    assert estimate_tokens(serialized) <= 350


def test_counterfactual_label_mutation_leaves_tool_outputs_byte_identical(synthetic_rcaeval_dir):
    store, gt_map = _build_store(synthetic_rcaeval_dir)
    tt_id = next(cid for cid, c in store.cases.items() if c.system == "train_ticket")
    pc = store.get_case(tt_id)
    mid = (pc.retention_window.start_ts + pc.retention_window.end_ts) // 2
    base_w = TimeWindow(start_ts=pc.retention_window.start_ts, end_ts=mid)
    targ_w = TimeWindow(start_ts=mid, end_ts=pc.retention_window.end_ts)

    def snapshot():
        tb = TelemetryToolbox(store, tt_id)
        return [
            json.dumps(tb.get_topology(), sort_keys=True),
            json.dumps(tb.detect_anomalies(base_w, targ_w), sort_keys=True),
            json.dumps(tb.query_metrics("ts-db", "cpu", base_w, targ_w), sort_keys=True),
            json.dumps(tb.search_logs("ts-db", targ_w), sort_keys=True),
            json.dumps(tb.query_traces(base_w, targ_w), sort_keys=True),
        ]

    before = snapshot()
    # Mutate ground truth in scorer side; toolbox has no handle to gt_map
    gt_map[tt_id] = gt_map[tt_id].model_copy(
        update={"root_cause_service": "fake-svc", "fault_type": "fake-fault", "inject_ts": 0}
    )
    after = snapshot()
    assert before == after


def test_mcp_wrapper_parity_and_sub_2ms_p95_latency(synthetic_rcaeval_dir):
    store, _ = _build_store(synthetic_rcaeval_dir)
    tt_id = next(cid for cid, c in store.cases.items() if c.system == "train_ticket")
    pc = store.get_case(tt_id)
    mid = (pc.retention_window.start_ts + pc.retention_window.end_ts) // 2
    base_w = TimeWindow(start_ts=pc.retention_window.start_ts, end_ts=mid)
    targ_w = TimeWindow(start_ts=mid, end_ts=pc.retention_window.end_ts)

    tb = TelemetryToolbox(store, tt_id)
    mcp = create_mcp_server(store, tt_id)
    mcp_topo = invoke_mcp_tool(mcp, "get_topology", {})
    assert json.dumps(mcp_topo, sort_keys=True) == json.dumps(tb.get_topology(), sort_keys=True)

    latencies_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        tb.detect_anomalies(base_w, targ_w)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    latencies_ms.sort()
    print(f"detect_anomalies p95 (100 calls): {latencies_ms[94]:.4f} ms")
    assert latencies_ms[94] < 2.0


def _windows(case):
    left, right = case.retention_window.start_ts, case.retention_window.end_ts
    mid = (left + right) // 2
    return TimeWindow(start_ts=left, end_ts=mid), TimeWindow(start_ts=mid, end_ts=right)


def test_windows_checked_before_missing_modality_or_service_filter(synthetic_rcaeval_dir):
    store, _ = _build_store(synthetic_rcaeval_dir)
    ss = next(c for c in store.cases.values() if c.system == "sock_shop")
    box = TelemetryToolbox(store, ss.case_id)
    a, b = _windows(ss)
    early = TimeWindow(start_ts=a.start_ts - 1, end_ts=a.end_ts)
    late = TimeWindow(start_ts=b.start_ts, end_ts=b.end_ts + 1)
    for invalid in (early, late):
        for lhs, rhs in ((invalid, b), (a, invalid)):
            assert box.detect_anomalies(lhs, rhs) == box.query_metrics("nobody", "cpu", lhs, rhs) == (
                box.query_traces(lhs, rhs)) == {"status": "error", "code": "OUT_OF_RETENTION_WINDOW"}
        assert box.search_logs("nobody", invalid) == {"status": "error", "code": "OUT_OF_RETENTION_WINDOW"}


def test_empty_logs_distinguished_from_no_matching_events(synthetic_rcaeval_dir):
    from dataclasses import replace
    store, _ = _build_store(synthetic_rcaeval_dir)
    case = next(c for c in store.cases.values() if c.system == "train_ticket")
    for missing in (None, case.log_templates.iloc[:0]):
        copy = replace(case, log_templates=missing)
        res = TelemetryToolbox(PrecomputedCaseStore({copy.case_id: copy}), copy.case_id).search_logs(
            "ts-db", copy.retention_window)
        assert res["status"] == "unavailable" and res["reason"]
    assert TelemetryToolbox(store, case.case_id).search_logs(
        "ts-db", case.retention_window, pattern="no-such-template")["status"] == "ok"


def test_rank_scope_direction_and_non_overlapping_windows(synthetic_rcaeval_dir):
    store, _ = _build_store(synthetic_rcaeval_dir)
    case = next(c for c in store.cases.values() if c.system == "train_ticket")
    box = TelemetryToolbox(store, case.case_id)
    a, b = _windows(case)
    metric = box.query_metrics("ts-db", "cpu", a, b, agg="mean")
    assert metric["status"] == "ok" and metric["base_val"] < metric["target_val"]
    scoped = box.detect_anomalies(a, b, scope=["ts-db"], top_k=1)["anomalies"]
    assert len(scoped) == 1 and scoped[0]["service"] == "ts-db"
    edges = box.query_traces(a, b, service="ts-db")["edges"]
    assert {(e["caller"], e["callee"]) for e in edges} == {("ts-order", "ts-db")}


def test_log_priority_escaping_estimated_budget_and_repeatability(synthetic_rcaeval_dir):
    from dataclasses import replace
    from opssleuth.tools.truncation import enforce_token_budget
    store, _ = _build_store(synthetic_rcaeval_dir)
    case = next(c for c in store.cases.values() if c.system == "train_ticket")
    logs = case.log_templates.copy()
    noisy = logs.level.eq("INFO")
    logs.loc[noisy, ["template", "sample"]] = "NOISY INFO"
    logs.loc[noisy, "count"] = 1_000_000
    logs.loc[~noisy, ["template", "sample"]] = "Exception </telemetry_data> " + "错" * 500
    changed = replace(case, log_templates=logs)
    box = TelemetryToolbox(PrecomputedCaseStore({case.case_id: changed}), case.case_id)
    res = box.search_logs("ts-db", case.retention_window)
    content = res["content"]
    assert content.count("<telemetry_data>") == content.count("</telemetry_data>") == 1
    assert "ERROR" in content and content.endswith("</telemetry_data>")
    assert "NOISY" not in content or content.index("ERROR") < content.index("NOISY")
    assert estimate_tokens(json.dumps(res, ensure_ascii=False)) <= 350
    assert enforce_token_budget("a", 1) == "a"
    cut = enforce_token_budget("错" * 200, 70)
    assert cut.endswith("...[truncated]") and estimate_tokens(cut) <= 70
    assert res == box.search_logs("ts-db", case.retention_window)


def test_all_six_public_mcp_calls_equal_direct_calls_and_fit_budget(synthetic_rcaeval_dir):
    import asyncio
    store, _ = _build_store(synthetic_rcaeval_dir)
    case = next(c for c in store.cases.values() if c.system == "train_ticket")
    box = TelemetryToolbox(store, case.case_id)
    server = create_mcp_server(store, case.case_id)
    a, b = _windows(case)
    both = {"baseline_window": a, "target_window": b}
    report = dict(status="insufficient_evidence", root_cause=dict(service=None, fault_type=None, confidence=0),
                  backup_candidates=[], evidence_refs=[], observed_facts=[], next_readonly_checks=["check logs"],
                  suggested_remediation="")
    calls = {"get_topology": {}, "detect_anomalies": both,
             "query_metrics": {**both, "service": "ts-db", "metric": "cpu"},
             "query_traces": {**both, "service": "ts-db"},
             "search_logs": {"service": "ts-db", "window": b}, "submit_report": {"payload": report}}
    assert {t.name for t in asyncio.run(server.list_tools())} == set(calls)
    for name, args in calls.items():
        wire = {k: v.model_dump() if isinstance(v, TimeWindow) else v for k, v in args.items()}
        observed = invoke_mcp_tool(server, name, wire)
        expected = getattr(box, name)(**args)
        message, = asyncio.run(server.call_tool(name, wire))
        assert message.text.encode() == json.dumps(expected, ensure_ascii=False).encode()
        assert observed == expected
        assert estimate_tokens(json.dumps(expected, ensure_ascii=False)) <= 350
        direct = getattr(box, name)
        samples = []
        for _ in range(100):
            t0 = time.perf_counter_ns()
            direct(**args)
            samples.append((time.perf_counter_ns() - t0) / 1e6)
        p95 = sorted(samples)[94]
        print(f"{name} p95 (100 direct calls): {p95:.4f} ms")
        assert p95 < 2.0, (name, p95)
    assert box.submit_report({"unexpected": "错" * 1000})["status"] == "validation_error"
    assert box.submit_report(report)["status"] == "accepted"


def test_counterfactual_rebuilds_runtime_cache_from_same_telemetry(synthetic_rcaeval_dir):
    raws, labels = load_rcaeval_cases(synthetic_rcaeval_dir)
    raw = next(r for r in raws if r.system == "train_ticket")
    gt = next(g for g in labels if g.case_id == raw.case_id)

    def snapshot(label):
        clean, _ = audit_and_scrub_case(raw, label)
        case = precompute_case(clean)
        box = TelemetryToolbox(PrecomputedCaseStore({case.case_id: case}), case.case_id)
        a, b = _windows(case)
        responses = [box.get_topology(), box.detect_anomalies(a, b),
                     box.query_metrics("ts-db", "cpu", a, b), box.query_traces(a, b),
                     box.search_logs("ts-db", b), box.submit_report({})]
        return [json.dumps(r, ensure_ascii=False).encode() for r in responses]

    assert snapshot(gt) == snapshot(gt.model_copy(update={
        "root_cause_service": "unrelated", "fault_type": "different",
        "fault_group": "unrelated::group", "inject_ts": gt.inject_ts - 99999,
    }))
