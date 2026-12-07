"""Synthetic regression cases for the large-topology and minute-window review."""
from dataclasses import replace
import json

import pandas as pd
import pytest

from opssleuth.data.rcaeval_loader import RawCaseTelemetry, _traces
from opssleuth.schemas import TimeWindow
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.tools.core import TelemetryToolbox
from opssleuth.tools.mcp_server import create_mcp_server, invoke_mcp_tool
from opssleuth.tools.truncation import enforce_token_budget, estimate_tokens, fits


def _large_case():
    names = [f"ts-synthetic-observability-service-{i:02}" for i in range(70)]
    metrics = pd.DataFrame([(ts, svc, 10 + i * ts) for i, svc in enumerate(names) for ts in (0, 60)],
                           columns=["ts", "service", "cpu"])
    traces = pd.DataFrame([(0, a, b, 1., False) for a, b in zip(names, names[1:])],
                          columns=["ts", "caller", "callee", "duration_ms", "error"])
    return precompute_case(RawCaseTelemetry("case", "train_ticket", metrics, None, traces)), names


@pytest.mark.parametrize(("text", "tokens"), [("", 0), ("abcdefg", 2), ("abc界é🙂", 4),
                                                ("abcdefg界é🙂", 5), ("a" * 350, 100)])
def test_estimator_uses_requested_bpe_approximation(text, tokens):
    assert estimate_tokens(text) == tokens


def test_cut_and_wire_budget_use_the_same_estimate():
    payload = {"text": "x"*420 + "界"*30}
    wire = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    assert fits(payload, estimate_tokens(wire))
    assert not fits(payload, estimate_tokens(wire) - 1)
    original = "a"*400 + "界"*30
    assert enforce_token_budget(original, 145) == original
    cut = enforce_token_budget(original, 110)
    assert cut.endswith("...[truncated]") and 100 <= estimate_tokens(cut) <= 110


def _all_pages(box, service=None):
    services, edges = [], []
    offset = 0
    while True:
        page = box.get_topology(service=service, offset=offset)
        assert fits(page, 350) and page["status"] == "ok"
        services.extend(page["services"])
        edges.extend((edge["caller"], edge["callee"]) for edge in page["edges"])
        if not page.get("truncated"):
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    return services, edges


def test_topology_pagination_neighborhood_mcp_and_top_eight():
    case, names = _large_case()
    store = PrecomputedCaseStore({"case": case})
    box = TelemetryToolbox(store, "case")
    first = box.get_topology()
    assert first["total_services"] == 70 and first["total_edges"] == 69
    assert first["truncated"] and first["next_offset"] > 0
    assert _all_pages(box) == (names, list(zip(names, names[1:])))
    neighborhood = names[33:38]
    assert _all_pages(box, names[35]) == (neighborhood, list(zip(neighborhood, neighborhood[1:])))
    server = create_mcp_server(store, "case")
    for args in ({"offset": first["next_offset"]}, {"service": names[35], "offset": 0}):
        assert invoke_mcp_tool(server, "get_topology", args) == box.get_topology(**args)
    response = box.detect_anomalies(TimeWindow(start_ts=0, end_ts=60),
                                    TimeWindow(start_ts=60, end_ts=61), top_k=8)
    assert fits(response, 350)
    assert [row["service"] for row in response["anomalies"]] == names[:-9:-1]


def test_topology_offset_and_unrepresentable_item_progress():
    case, _ = _large_case()
    case = replace(case, services=["a"*1500, "b"], topology_edges=[])
    box = TelemetryToolbox(PrecomputedCaseStore({"case": case}), "case")
    first = box.get_topology()
    assert first["status"] == "error" and first["next_offset"] == 1
    assert box.get_topology(offset=1)["services"] == ["b"]
    assert box.get_topology(offset=2)["services"] == []
    assert box.get_topology(offset=-1)["status"] == "error"


def test_loader_and_precomputation_remove_intraservice_spans():
    spans = pd.DataFrame({"time": [0, 1, 2], "traceID": ["t"]*3, "spanID": ["p", "s", "c"],
                          "parentSpanID": ["", "p", "s"], "serviceName": ["a", "a", "b"],
                          "duration": [10]*3, "statusCode": [0]*3})
    local = pd.DataFrame({"ts": [1, 2], "caller": ["a", "a"], "callee": ["a", "b"],
                          "duration_ms": [1., 2.], "error": [False, True]})
    for df in (_traces(spans), _traces(local)):
        assert list(zip(df.caller, df.callee)) == [("a", "b")]
    metrics = pd.DataFrame({"ts": [0, 3], "service": ["a", "b"], "cpu": [0., 1.]})
    pc = precompute_case(RawCaseTelemetry("case", "train_ticket", metrics, None, local))
    assert pc.topology_edges == [("a", "b")] and pc.trace_edges["count"].sum() == 1


def test_non_aligned_windows_use_midpoint_then_per_series_or_edge_overlap():
    # Even with a complete result for a/cpu, a/rss and b/cpu each need a fallback.
    rows = [(s, "a", cpu, rss) for s, cpu, rss in
            [(0, 900, 1), (59, 900, 1), (60, 10, None), (119, 10, 9),
             (120, 20, None), (179, 20, None)]]
    rows.extend([(0, "b", 3, None), (59, "b", 3, None), (119, "b", 7, None)])
    metrics = pd.DataFrame(rows, columns=["ts", "service", "cpu", "rss"])
    trace_rows = [(s, "a", "b", val, False) for s, val in
                  [(0, 900), (59, 900), (60, 10), (119, 10), (120, 20), (179, 20)]]
    trace_rows.extend([(0, "a", "c", 1, False), (59, "a", "c", 1, False), (119, "a", "c", 9, True)])
    traces = pd.DataFrame(trace_rows, columns=["ts", "caller", "callee", "duration_ms", "error"])
    logs = pd.DataFrame({"ts": [60, 119], "service": "a", "level": "ERROR", "message": "overlap-log"})
    pc = precompute_case(RawCaseTelemetry("case", "train_ticket", metrics, logs, traces))
    box = TelemetryToolbox(PrecomputedCaseStore({"case": pc}), "case")
    base, target = TimeWindow(start_ts=59, end_ts=119), TimeWindow(start_ts=119, end_ts=179)
    expected = {("a", "cpu"): (10., 20.), ("a", "rss"): (1., 9.), ("b", "cpu"): (3., 7.)}
    for key, pair in expected.items():
        actual = box.query_metrics(*key, base, target, "mean")
        assert (actual["base_val"], actual["target_val"]) == pair
    ranking = box.detect_anomalies(base, target)["anomalies"]
    assert {(r["service"], r["metric"]): (r["base_val"], r["target_val"]) for r in ranking} == expected
    assert {e["callee"]: e["p95_ms_delta"] for e in box.query_traces(base, target)["edges"]} == {
        "b": 10., "c": 8.}
    assert "overlap-log" in box.search_logs("a", target)["content"]
