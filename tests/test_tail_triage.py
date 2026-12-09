"""A synthetic code fault whose useful trace is beyond the topology homepage."""
import json

import pandas as pd
import pytest

from opssleuth.agents.fixed_sop import run_fixed_sop_episode
from opssleuth.agents.llm_client import ScriptedChatClient
from opssleuth.agents.multi_agent import run_multi_agent_episode
from opssleuth.data.rcaeval_loader import RawCaseTelemetry
from opssleuth.observability.replay import build_episode_record
from opssleuth.schemas import CaseGroundTruth, TimeWindow
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.tools.truncation import estimate_tokens


NODES = [f"train-ticket-service-{i:02}-worker" for i in range(70)]
CALLER, TAIL = NODES[-2:]
METRIC = NODES[12]
BASE, TARGET = TimeWindow(start_ts=0, end_ts=60), TimeWindow(start_ts=60, end_ts=120)
CID = "synthetic-re3-code"


def store(with_metric=True):
    metrics = pd.DataFrame([(0, METRIC, 1), (119 if with_metric else 1, METRIC, 30)],
                           columns=["ts", "service", "cpu"])
    logs = pd.DataFrame([(119, n, "ERROR", "order validation failed") for n in NODES],
                        columns=["ts", "service", "level", "message"])
    edges = [(n, CALLER) for n in NODES[:23]] + [(CALLER, TAIL)]
    traces = pd.DataFrame([(t, a, b, 10, t == 119 and b == TAIL) for a, b in edges for t in (0, 119)],
                          columns=["ts", "caller", "callee", "duration_ms", "error"])
    pc = precompute_case(RawCaseTelemetry(CID, "train_ticket", metrics, logs, traces))
    return PrecomputedCaseStore({CID: pc})


def response(name=None, **args):
    calls = [{"id": "any", "type": "function", "function": {"name": name, "arguments": args}}] if name else []
    return {"role": "assistant", "content": "", "tool_calls": calls}


def test_lead_and_workers_receive_the_tail_trace_and_its_directed_two_hop_neighborhood():
    def respond(messages, tools):
        names = {t["function"]["name"] for t in tools}
        assert estimate_tokens(json.dumps([messages, tools], ensure_ascii=False)) < 6000
        packet = json.loads(messages[1]["content"])
        if "select_suspects" in names:
            probes = {p["name"]: p for p in packet["evidence"]}
            home = probes["get_topology"]["result"]
            assert home["truncated"] and not home["edges"] and CALLER not in home["services"]
            assert TAIL not in str(probes["detect_anomalies"])
            trace = probes["query_traces"]["result"]["edges"][0]
            assert (trace["caller"], trace["callee"], trace["error_rate_delta"]) == (CALLER, TAIL, 1)
            return response("select_suspects", suspects=[TAIL, CALLER], hypotheses=["inspect code errors"])
        brief = packet.get("triage", packet)
        assert brief["suspects"] == [TAIL, CALLER]
        edges = {(e["caller"], e["callee"]) for e in brief["edges"]}
        assert edges == {(n, CALLER) for n in NODES[:23]} | {(CALLER, TAIL)}
        assert METRIC in brief["neighbors"]
        if "query_metrics" in names and not any(m["role"] == "tool" for m in messages):
            assert names == {"query_metrics", "detect_anomalies"}
            return response("detect_anomalies", scope=[METRIC, TAIL])
        return response()

    run = run_multi_agent_episode(store(), CID, ScriptedChatClient(respond), BASE, TARGET)
    focus = [r.args for r in run.tool_calls if r.tool_name == "get_topology" and r.args]
    assert {a["service"] for a in focus} == {TAIL, CALLER} and any(a.get("offset", 0) for a in focus)
    trace = next(r for r in run.tool_calls if r.tool_call_id == "tc_lead_4")
    rows = next(p["result"]["edges"] for p in run.metadata["lead_probes"] if p["name"] == "query_traces")
    assert trace.args["top_k"] == 5
    assert trace.services_mentioned == {r[k] for r in rows for k in ("caller", "callee")}
    scan = next(r for r in run.tool_calls if r.tool_call_id == "tc_metric_1")
    assert scan.tool_name == "detect_anomalies" and scan.status == "ok" and scan.services_mentioned == {METRIC}


@pytest.mark.parametrize("with_metric", [False, True])
def test_fixed_sop_prefetches_logs_for_trace_callees_and_one_focused_topology(with_metric):
    def respond(messages, tools):
        assert estimate_tokens(json.dumps([messages, tools], ensure_ascii=False)) < 6000
        return response()
    run = run_fixed_sop_episode(store(with_metric), CID, ScriptedChatClient(respond), BASE, TARGET)
    candidates = ([METRIC] if with_metric else []) + [TAIL, CALLER]
    assert [r.args["service"] for r in run.tool_calls if r.tool_name == "search_logs"] == candidates
    assert [r.args for r in run.tool_calls if r.tool_name == "get_topology"] == [{}, {"service": candidates[0]}]
    packet = json.loads(run.messages[1]["content"])
    assert any(e["name"] == "search_logs" and e["arguments"]["service"] == TAIL
               and "order validation failed" in e["result"]["content"] for e in packet["evidence"])


@pytest.fixture
def star_store():
    case_store = store(with_metric=False)
    pc = case_store.get_case(CID)
    # Eight service-only pages used to consume the whole allowance before the first edge.
    leaves = [f"train-ticket-extra-dependency-{i:03}-worker" for i in range(419)]
    pc.services = leaves + [TAIL]
    pc.topology_edges = [(n, TAIL) for n in leaves]
    return case_store, leaves


def test_fixed_sop_gets_star_edges_in_its_only_focused_call(star_store):
    case_store, _ = star_store
    run = run_fixed_sop_episode(case_store, CID, ScriptedChatClient(lambda m, t: response()), BASE, TARGET)
    packet = json.loads(run.messages[1]["content"])
    focused = [e for e in packet["evidence"] if e["name"] == "get_topology" and e["arguments"]]
    assert len(focused) == 1 and focused[0]["arguments"] == {"service": TAIL}
    assert focused[0]["result"]["edges"]


def test_large_star_reaches_edge_records_before_focused_probe_budget_runs_out(star_store):
    case_store, leaves = star_store

    def respond(messages, tools):
        if tools[0]["function"]["name"] == "select_suspects":
            return response("select_suspects", suspects=[TAIL], hypotheses=[])
        return response()

    run = run_multi_agent_episode(case_store, CID, ScriptedChatClient(respond), BASE, TARGET)
    focused = [r for r in run.tool_calls if r.tool_name == "get_topology" and r.args.get("service") == TAIL]
    brief = json.loads(run.metadata["specialist_messages"]["trace"][1]["content"])
    assert 1 < len(focused) <= 8 and brief["neighborhood_incomplete"]
    assert brief["edges"] and all(e["callee"] == TAIL and e["caller"] in leaves for e in brief["edges"])



def test_focused_page_credits_only_its_edges_delivered_to_the_model(star_store):
    case_store, leaves = star_store

    def respond(messages, tools):
        action = tools[0]["function"]["name"]
        if action == "select_suspects":
            return response(action, suspects=[TAIL], hypotheses=[])
        if action == "submit_report":
            return response(action, payload={
                "status": "diagnosed", "root_cause": {"service": TAIL, "fault_type": "code", "confidence": .5},
                "backup_candidates": [], "evidence_refs": [], "observed_facts": ["trace"],
                "next_readonly_checks": [], "suggested_remediation": ""})
        return response()

    run = run_multi_agent_episode(case_store, CID, ScriptedChatClient(respond), BASE, TARGET)
    brief = json.loads(run.metadata["specialist_messages"]["trace"][1]["content"])
    included = {(edge["caller"], edge["callee"]) for edge in brief["edges"]}
    pages = {p["tool_call_id"]: p["result"] for p in run.metadata["lead_probes"]}
    focused = [c for c in run.tool_calls if c.tool_name == "get_topology" and c.args]
    raw_names = {v for c in focused for edge in pages[c.tool_call_id]["edges"] for v in edge.values()}
    messages = json.dumps([run.messages, run.metadata["specialist_messages"]])
    # The tool served this service but the bounded brief removed it from every model context.
    hidden = next(leaf for leaf in leaves if leaf in raw_names and leaf not in messages)
    truth = CaseGroundTruth(case_id=CID, system="train_ticket", dataset="RE3", root_cause_service=hidden,
                            fault_type="code", fault_group="synthetic star", inject_ts=60)
    assert build_episode_record("#3", 0, run, truth, []).failure_category == "truncated_or_buried"
    assert run.metadata["any_truncated"] and brief["neighborhood_incomplete"]
    for call in focused:
        on_page = {(e["caller"], e["callee"]) for e in pages[call.tool_call_id]["edges"]}
        assert call.services_mentioned == {v for edge in on_page & included for v in edge}
