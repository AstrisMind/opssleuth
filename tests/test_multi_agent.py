"""Offline evidence, cost and concurrency contracts of the hypothesis-driven graph."""
from copy import deepcopy
import json
from threading import Barrier

import httpx
import pytest

from opssleuth.agents.llm_client import ChatTurnResult, LLMCallStats, ScriptedChatClient
from opssleuth.agents.multi_agent import run_multi_agent_episode
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.eval.scorer import score_trajectory
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.tools.truncation import estimate_tokens


@pytest.fixture
def cases(synthetic_rcaeval_dir):
    raws, labels = load_rcaeval_cases(synthetic_rcaeval_dir)
    lookup = {gt.case_id: gt for gt in labels}
    selected = [next(r for r in raws if r.system == system and lookup[r.case_id].dataset == "RE2")
                for system in ("train_ticket", "sock_shop")]
    store = PrecomputedCaseStore({
        r.case_id: precompute_case(audit_and_scrub_case(r, lookup[r.case_id])[0]) for r in selected})
    return store, *[lookup[r.case_id] for r in selected]


def call(name, **arguments):
    # Deliberately recycle this provider ID across every role and turn.
    return {"id": "duplicate", "type": "function", "function": {"name": name, "arguments": arguments}}


def msg(*calls, text=""):
    return {"role": "assistant", "content": text, "tool_calls": list(calls)}


def report(service):
    return {"status": "diagnosed", "root_cause": {"service": service, "fault_type": "cpu", "confidence": .9},
            "backup_candidates": [], "observed_facts": ["CPU rose"], "suggested_remediation": "inspect load",
            "next_readonly_checks": [], "evidence_refs": [{"tool_call_id": "tc_metric_1", "service": service,
                                                            "signal": "metric", "observation": "CPU rose"}]}


def test_parallel_fanout_reuses_one_client_with_isolated_contexts_and_correct_cost(cases, monkeypatch):
    store, gt, _ = cases
    sync = Barrier(3, timeout=8)
    histories = {}
    service = gt.root_cause_service
    chosen = {"query_metrics": "metric", "search_logs": "log", "query_traces": "trace"}
    # Controlled episode clock; fake concurrent turn latencies sum to a very different value.
    ticks = iter([11.0, 11.25])
    monkeypatch.setattr("opssleuth.agents.multi_agent.perf_counter", lambda: next(ticks))

    class Client:
        def generate(self, messages, tools):
            names = {x["function"]["name"] for x in tools}
            if "select_suspects" in names:
                result = msg(call("select_suspects", suspects=[service], hypotheses=["CPU saturation"]))
            elif "submit_report" in names:
                final_context = json.dumps(messages)
                for name in chosen.values():
                    assert f"note-{name}" in final_context and f"tc_{name}_1" in final_context
                assert "count_weighted_minute_p95" not in final_context
                result = msg(call("submit_report", payload=report(service)))
            else:
                name = next(iter(names & chosen.keys()))
                modality = chosen[name]
                if not any(m["role"] == "tool" for m in messages):
                    assert service in str(messages) and "CPU saturation" in str(messages)
                    sync.wait()
                    args = {"service": service, **({"metric": "cpu"} if modality == "metric" else {})}
                    result = msg(call(name, **args))
                else:
                    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [f"tc_{modality}_1"]
                    histories[modality] = deepcopy(messages)
                    result = msg(text=f"note-{modality}: {service}")
            return ChatTurnResult(result, LLMCallStats(110, 11, 45000., .037, True))

    out = run_multi_agent_episode(store, gt.case_id, Client())
    assert set(histories) == {"metric", "log", "trace"}
    assert out.metadata["dispatched_specialists"] == ["metric", "log", "trace"]
    assert out.metadata["skipped_specialists"] == []
    assert out.latency_ms == 250.0
    assert (out.prompt_tokens, out.completion_tokens, out.thinking_leaks) == (8 * 110, 8 * 11, 8)
    assert out.cost_rmb == pytest.approx(8 * .037)
    ids = [rec.tool_call_id for rec in out.tool_calls]
    assert ids[:2] == ["tc_lead_1", "tc_lead_2"] and len(ids) == len(set(ids))
    assert [x for x in ids if not x.startswith("tc_lead_")] == ["tc_metric_1", "tc_log_1", "tc_trace_1"]
    assert score_trajectory(out.report, out.tool_calls, gt).evidence_valid


def test_probe_skip_top3_fallback_and_specialist_timeout_reach_lead(cases):
    store, _, gt = cases
    synth = []
    def respond(messages, tools):
        names = {tool["function"]["name"] for tool in tools}
        if "select_suspects" in names:
            return msg(text="No selection.")
        if "submit_report" in names:
            synth.append(json.dumps(messages))
            return msg()
        assert "query_traces" not in names
        if "search_logs" in names:
            raise httpx.ReadTimeout("secret raw provider prose")
        return msg(text="conflicting data " * 1000)

    out = run_multi_agent_episode(store, gt.case_id, ScriptedChatClient(respond))
    assert out.metadata["skipped_specialists"] == ["trace"]
    assert out.metadata["dispatched_specialists"] == ["metric", "log"]
    assert 1 <= len(out.metadata["suspects"]) <= 3
    anomaly = out.tool_calls[1]
    assert set(out.metadata["suspects"]) <= anomaly.services_mentioned
    findings = {f["modality"]: f for f in out.metadata["findings"]}
    assert findings["log"]["status"] == "error" and "timeout" in synth[0].lower()
    assert not out.metadata["cost_complete"] and out.metadata["unknown_usage_attempts"] == 1
    assert "secret raw provider prose" not in synth[0]
    assert findings["trace"]["status"] == "skipped_unavailable"
    assert all(estimate_tokens(f["summary"]) <= 250 for f in findings.values())
    assert out.report is None


def test_specialist_accounting_failure_is_not_hidden(cases):
    store, gt, _ = cases
    def respond(messages, tools):
        if any(t["function"]["name"] == "search_logs" for t in tools):
            raise ValueError("provider response is missing valid token usage; cost unknown")
        return msg()
    with pytest.raises(ValueError, match="cost unknown"):
        run_multi_agent_episode(store, gt.case_id, ScriptedChatClient(respond))


def test_parallel_tool_group_cannot_escape_branch_limit_or_submit_report(cases):
    store, gt, _ = cases
    def respond(messages, tools):
        names = {t["function"]["name"] for t in tools}
        if "query_metrics" in names:
            return msg(call("submit_report", payload=report(gt.root_cause_service)),
                       call("query_metrics", service=gt.root_cause_service, metric="cpu"))
        return msg()
    out = run_multi_agent_episode(store, gt.case_id, ScriptedChatClient(respond), max_specialist_steps=1)
    records = [r for r in out.tool_calls if r.tool_call_id.startswith("tc_metric_")]
    assert len(records) == 1 and records[0].status == "error"
    assert not records[0].services_mentioned and out.report is None




@pytest.mark.parametrize("change_probe", [False, True])
def test_sock_shop_positive_score_and_dynamic_probe_dispatch(cases, monkeypatch, change_probe):
    store, _, gt = cases
    if change_probe:
        # Same case, labels, telemetry storage and system identity. Only the public probe changes.
        from opssleuth.tools.core import TelemetryToolbox
        monkeypatch.setattr(TelemetryToolbox, "query_traces",
                            lambda self, baseline_window, target_window, service=None, top_k=10:
                            {"status": "ok", "edges": []})
    queries = []
    def respond(messages, tools):
        names = {t["function"]["name"] for t in tools}
        if "submit_report" in names:
            return msg(call("submit_report", payload=report(gt.root_cause_service)))
        if "query_traces" in names:
            queries.append("trace")
        if "query_metrics" in names and not any(m["role"] == "tool" for m in messages):
            return msg(call("query_metrics", service=gt.root_cause_service, metric="cpu"))
        return msg(text="CPU rose")
    out = run_multi_agent_episode(store, gt.case_id, ScriptedChatClient(respond))
    assert bool(queries) == change_probe
    assert ("trace" in out.metadata["skipped_specialists"]) == (not change_probe)
    ids = [c.tool_call_id for c in out.tool_calls]
    assert len(ids) == len(set(ids))
    assert score_trajectory(out.report, out.tool_calls, gt).evidence_valid



def test_oversized_specialist_turn_is_charged_and_returned_as_a_compact_gap(cases):
    store, gt, _ = cases
    class Costed:
        def generate(self, messages, tools):
            metric = any(t["function"]["name"] == "query_metrics" for t in tools)
            turn = msg(call("query_metrics", service=gt.root_cause_service, metric="cpu")) if metric else msg()
            return ChatTurnResult(turn, LLMCallStats(4000 if metric else 10, 2500 if metric else 2,
                                                       1, 1.0 if metric else 0.0, False))
    run = run_multi_agent_episode(store, gt.case_id, Costed())
    assert run.cost_rmb == 1 and run.prompt_tokens >= 4000
    finding = next(f for f in run.metadata["findings"] if f["modality"] == "metric")
    assert finding["status"] == "error" and "budget" in finding["summary"]
    assert not any(r.tool_call_id.startswith("tc_metric") for r in run.tool_calls)



def test_status_only_log_probe_cannot_ground_a_guessed_citation(cases):
    store, gt, _ = cases
    def respond(messages, tools):
        if any(t["function"]["name"] == "submit_report" for t in tools):
            payload = report(gt.root_cause_service)
            payload["evidence_refs"][0].update(tool_call_id="tc_lead_3", signal="log")
            return msg(call("submit_report", payload=payload))
        return msg()
    run = run_multi_agent_episode(store, gt.case_id, ScriptedChatClient(respond))
    probe = next(r for r in run.tool_calls if r.tool_call_id == "tc_lead_3")
    assert probe.tool_name == "search_logs" and probe.status == "ok" and not probe.services_mentioned
    assert run.report is not None and not score_trajectory(run.report, run.tool_calls, gt).evidence_valid
