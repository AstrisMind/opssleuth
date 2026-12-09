"""Non-thinking HTTP boundary and the deterministic, single-turn SOP protocol."""
from copy import deepcopy
import json

import httpx
import pytest

from opssleuth.agents.fixed_sop import run_fixed_sop_episode
from opssleuth.agents.llm_client import OpenAICompatChatClient, ScriptedChatClient
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.telemetry.windows import default_windows
from opssleuth.tools.truncation import estimate_tokens


def call(name, args, ident="c1"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": args}}


def message(content="", calls=()):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def test_openai_non_thinking_cost_and_round_trip_wire_roles():
    sent = []
    def handler(req):
        assert req.url.path == "/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer k"
        sent.append(json.loads(req.content))
        msg = message("<think>\nsecret chain\n</think>\nChecking db metrics.",
                      [call("query_metrics", '{"z":1,"a":{"y":2,"x":1}}')])
        return httpx.Response(200, json={"choices": [{"message": msg}],
                                        "usage": {"prompt_tokens": 200, "completion_tokens": 50}})
    client = OpenAICompatChatClient("https://example.invalid/v1/", "k", "Qwen/Qwen3-32B", 2, 6,
                                    transport=httpx.MockTransport(handler))
    tools = [{"type": "function", "function": {"name": "query_metrics"}}]
    user = {"role": "user", "content": "hi"}
    turn = client.generate([user], tools)
    assert sent[0]["enable_thinking"] is False
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent[0]["model"] == "Qwen/Qwen3-32B" and sent[0]["tools"] == tools
    assert turn.stats.thinking_leak_detected
    assert turn.assistant_message["content"] == "Checking db metrics."
    args = turn.assistant_message["tool_calls"][0]["function"]["arguments"]
    assert list(args) == ["z", "a"] and list(args["a"]) == ["y", "x"]
    assert (turn.stats.prompt_tokens, turn.stats.completion_tokens) == (200, 50)
    assert turn.stats.cost_rmb == pytest.approx((200*2 + 50*6)/1e6)
    assert turn.stats.latency_ms >= 0
    tool = {"role": "tool", "tool_call_id": "c1", "name": "query_metrics", "content": '{"status":"ok"}'}
    history = [user, turn.assistant_message, tool]
    original = deepcopy(history)
    client.generate(history, tools)
    sent_args = sent[1]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(sent_args, str)
    assert list(json.loads(sent_args)) == ["z", "a"] and list(json.loads(sent_args)["a"]) == ["y", "x"]
    assert sent[1]["messages"][2] == tool and history == original


@pytest.mark.parametrize("content,expected", [
    ("<think>a</think>answer<think>b</think>", "answer"),
    ("visible<think>unfinished", "visible"), ("orphaned thought</think> final", "final"),
    ("<think>one<think>two</think>three</think>answer", "answer"),
])
def test_thinking_is_removed_before_history(content, expected):
    out = ScriptedChatClient(lambda m, t: message(content)).generate([], [])
    assert out.assistant_message["content"] == expected
    assert out.stats.thinking_leak_detected


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 2}, {"prompt_tokens": True, "completion_tokens": 1},
                                   {"prompt_tokens": 2, "completion_tokens": -1}])
def test_usage_cannot_silently_be_charged_as_zero(usage):
    client = OpenAICompatChatClient("https://example.invalid", "k", "mock", transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json={"choices": [{"message": message()}], "usage": usage})))
    with pytest.raises(ValueError, match="usage"):
        client.generate([{"role": "user", "content": "hi"}], [])


@pytest.fixture
def case(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    raw = next(r for r in raws if r.system == "train_ticket")
    clean, _ = audit_and_scrub_case(raw, next(g for g in gts if g.case_id == raw.case_id))
    return PrecomputedCaseStore({raw.case_id: precompute_case(clean)}), raw.case_id


def test_fixed_sop_deterministic_evidence_and_one_report_turn(case):
    store, cid = case
    seen = []
    payload = {"status": "diagnosed", "root_cause": {"service": "ts-db", "fault_type": "cpu", "confidence": .85},
               "backup_candidates": [], "evidence_refs": [{"tool_call_id": "tc2", "service": "ts-db",
               "signal": "metric", "observation": "cpu spike"}], "observed_facts": ["ts-db cpu high"],
               "next_readonly_checks": [], "suggested_remediation": "scale ts-db"}
    def respond(messages, tools):
        seen.append(deepcopy(messages))
        assert [t["function"]["name"] for t in tools] == ["submit_report"]
        schema = tools[0]["function"]["parameters"]
        assert "payload" in schema["properties"] and "evidence_refs" in json.dumps(schema)
        assert estimate_tokens(json.dumps([messages, tools], ensure_ascii=False)) < 6000
        return message("Submitting.", [call("submit_report", json.dumps({"payload": payload}), "call_submit")])
    out = run_fixed_sop_episode(store, cid, ScriptedChatClient(respond))
    assert len(seen) == 1 and [m["role"] for m in seen[0]] == ["system", "user"]
    assert out.report.root_cause.service == "ts-db"
    records = out.tool_calls
    assert [r.tool_name for r in records[:3]] == ["get_topology", "detect_anomalies", "query_traces"]
    assert records[1].args["top_k"] == 8 and records[2].args["top_k"] == 10
    base, targ = default_windows(store.get_case(cid).retention_window)
    assert records[1].args["baseline_window"] == base.model_dump() and records[2].args["target_window"] == targ.model_dump()
    names = [r.args["service"] for r in records[3:-1] if r.tool_name == "search_logs"]
    assert 1 <= len(names) <= 3 and len(names) == len(set(names))
    assert all(r.args["window"] == targ.model_dump() for r in records[3:-1])
    assert [r.tool_call_id for r in records] == [f"tc{i+1}" for i in range(len(records))]
    assert all(r.tool_call_id in seen[0][-1]["content"] for r in records[:-1])
    assert "ts-db" in records[1].services_mentioned and records[-1].status == "ok"
    assert out.messages[-1]["role"] == "tool" and json.loads(out.messages[-1]["content"])["status"] == "accepted"


def test_fixed_sop_invalid_submission_is_recorded(case):
    store, cid = case
    out = run_fixed_sop_episode(store, cid, ScriptedChatClient(
        lambda m, t: message(calls=[call("submit_report", {"payload": {}})])))
    assert out.report is None and out.tool_calls[-1].status == "error"
    assert json.loads(out.messages[-1]["content"])["status"] == "validation_error"

def test_sop_canonical_submission_ids_and_truncated_report(case):
    store, cid = case
    payload = {"status": "insufficient_evidence", "root_cause": {"service": None, "fault_type": None, "confidence": 0},
               "evidence_refs": [], "observed_facts": ["fact " * 400],
               "next_readonly_checks": ["inspect telemetry"], "suggested_remediation": "", "backup_candidates": []}
    raw = message(calls=[call("submit_report", {"payload": payload}, "provider-id")])
    result = ScriptedChatClient(lambda m, t: raw).generate([], [])
    original = deepcopy(result.assistant_message)

    class ReturningSameTurn:
        def generate(self, messages, tools):
            return result

    out = run_fixed_sop_episode(store, cid, ReturningSameTurn())
    canonical = out.tool_calls[-1].tool_call_id
    assert out.messages[-2]["tool_calls"][0]["id"] == out.messages[-1]["tool_call_id"] == canonical
    assert result.assistant_message == original
    assert out.report is not None and json.loads(out.messages[-1]["content"])["truncated"]
    assert out.metadata["any_truncated"]


def test_recognizes_log_truncation_inside_safe_telemetry_wrapper():
    from opssleuth.agents.fixed_sop import was_truncated
    assert was_truncated({"status": "ok", "content": "<telemetry_data>text\n...[truncated]</telemetry_data>"})


@pytest.mark.parametrize("tail", ["{", "null", "[]"])
def test_billed_malformed_call_preserves_usage_but_executes_nothing(tail):
    attempts = []
    raw = message("<think>private note</think>Visible summary.",
                  [call("get_topology", "{}", "valid-prefix"), call("submit_report", tail, "cut-off")])

    def handler(req):
        attempts.append(req)
        return httpx.Response(200, json={"choices": [{"message": raw, "finish_reason": "length"}],
                                         "usage": {"prompt_tokens": 160, "completion_tokens": 40}})

    client = OpenAICompatChatClient("https://example.invalid/v1", "k", "mock", 2, 6,
                                    transport=httpx.MockTransport(handler))
    turn = client.generate([{"role": "user", "content": "diagnose"}], [])
    scripted = ScriptedChatClient(lambda m, t: raw).generate([], [])
    assert len(attempts) == 1
    assert (turn.stats.prompt_tokens, turn.stats.completion_tokens) == (160, 40)
    assert turn.stats.cost_rmb == pytest.approx((160*2 + 40*6)/1e6)
    for result in (turn, scripted):
        assert result.stats.thinking_leak_detected
        assert result.assistant_message == message("Visible summary.")
