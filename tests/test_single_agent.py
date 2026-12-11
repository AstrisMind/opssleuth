"""Serving must replay the same actions as training, including a grouped tool suffix."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from opssleuth.agents.llm_client import ChatTurnResult, LLMCallStats, ScriptedChatClient
from opssleuth.agents.single_agent import run_single_agent_episode
from opssleuth.training.env import OpsSleuthRolloutEnv
from opssleuth.training.prompt_formatter import PromptFormatter
from opssleuth.training.smoke import FixtureTokenizer, SYSTEM, TRLTools, _synthetic, tool_schemas


def turn(*calls, text=""):
    return {"role": "assistant", "content": text, "tool_calls": [
        {"id": "provider-id", "type": "function", "function": {"name": name, "arguments": args}}
        for name, args in calls]}


REPORT = dict(status="diagnosed", root_cause=dict(service="cart", fault_type="cpu", confidence=.9),
              backup_candidates=[], evidence_refs=[dict(tool_call_id="tc1", service="cart",
              signal="metric", observation="CPU increased")], observed_facts=["cpu high"],
              next_readonly_checks=[], suggested_remediation="scale")


def run(turns, transport="direct", **opts):
    store, labels = _synthetic(1)
    cid = next(iter(store.cases))
    captured = []
    def respond(messages, tools):
        captured.append((deepcopy(messages), deepcopy(tools)))
        return turns[len(captured)-1]
    out = run_single_agent_episode(store, cid, ScriptedChatClient(respond), tool_transport=transport, **opts)
    return out, captured, OpsSleuthRolloutEnv(store, labels, anonymize_prob=0)


def test_single_agent_matches_independent_rollout_and_actual_mcp(monkeypatch):
    from mcp.server.fastmcp import FastMCP
    original = FastMCP.call_tool
    invoked = []
    async def spy(self, name, arguments):
        invoked.append(name)
        return await original(self, name, arguments)
    monkeypatch.setattr(FastMCP, "call_tool", spy)
    turns = [turn(("query_metrics", {"service": "cart", "metric": "cpu"})),
             turn(("submit_report", {"payload": REPORT}))]
    direct, captured, env = run(turns)
    mcp, mcp_captured, _ = run(turns, "mcp")
    assert invoked == ["query_metrics", "submit_report"]
    assert direct.report == mcp.report and direct.report.root_cause.service == "cart"
    assert direct.messages == mcp.messages and direct.tool_calls == mcp.tool_calls
    env.reset(direct.case_id)
    for msg in turns:
        f = msg["tool_calls"][0]["function"]
        env.call_tool(f["name"], f["arguments"])
    assert direct.tool_calls == env.tool_calls
    fmt = PromptFormatter(SYSTEM, tool_schemas(TRLTools(env), real=False))
    assert fmt.format_messages(direct.messages, FixtureTokenizer()) == fmt.format_messages(env.messages, FixtureTokenizer())
    assert captured == mcp_captured
    assert captured[0][0] == [{"role": "system", "content": SYSTEM}, env.messages[0]]
    assert captured[1][0] == direct.messages[:-2]
    schemas = captured[0][1]
    assert [s["function"]["name"] for s in schemas] == sorted(
        ["detect_anomalies", "get_topology", "query_metrics", "query_traces", "search_logs", "submit_report"])
    assert all(s["function"]["description"] for s in schemas)
    assert turns[0]["tool_calls"][0]["id"] == "provider-id"


def test_explicit_windows_parallel_calls_and_last_call_overflow():
    burst = turn(*[("get_topology", {})]*3, text="Read the topology.")
    result, sent, env = run([burst]*3)
    assert len(sent) == 3 and len(result.tool_calls) == 8 and result.report is None
    assert [m["content"] for m in result.messages if m["role"] == "assistant"] == ["Read the topology."]*3
    tool = [m for m in result.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool] == [f"tc{i}" for i in range(1, 10)]
    assert json.loads(tool[-1]["content"]) == {"status": "error", "code": "EPISODE_TERMINATED"}
    env.reset(result.case_id)
    for _ in range(3):
        env.apply_turn(burst)
    assert env.messages == result.messages[1:]
    assert len(PromptFormatter(SYSTEM, []).format_messages(result.messages, FixtureTokenizer())) < 6000


def test_invalid_coercible_arguments_default_windows_and_midturn_submit():
    turns = [turn(("query_metrics", {"service": "cart", "metric": "cpu",
                    "baseline_window": {"end_ts": 131, "start_ts": 1}}),
                  ("detect_anomalies", {"top_k": "1"}), ("get_topology", {"extra": True}),
                  ("absent", {}), text="Inspect evidence."),
             turn(("submit_report", {"payload": {"status": "bad"}}), ("get_topology", {}))]
    direct, _, env = run(turns)
    remote, _, _ = run(turns, "mcp")
    env.reset(direct.case_id)
    for msg in turns:
        env.apply_turn(msg)
    assert direct.tool_calls == remote.tool_calls == env.tool_calls
    assert direct.messages == remote.messages == [{"role": "system", "content": SYSTEM}, *env.messages]
    wires = [json.loads(m["content"]) for m in direct.messages if m["role"] == "tool"]
    assert [w.get("code", w["status"]) for w in wires] == [
        "ok", "INVALID_TOOL_ARGUMENTS", "INVALID_TOOL_ARGUMENTS", "INVALID_TOOL_ARGUMENTS",
        "validation_error", "EPISODE_TERMINATED"]
    assert direct.tool_calls[0].args["target_window"] == env.target_window.model_dump()
    assert direct.tool_calls[0].args["baseline_window"] == {"start_ts": 1, "end_ts": 131}
    assert direct.report is None and len(direct.tool_calls) == 5


def test_budget_rejects_last_assistant_and_final_tool_suffix():
    out, _, _ = run([turn(text="long " * 12000)])
    assert out.metadata["termination_reason"] == "context_budget"
    assert [m["role"] for m in out.messages] == ["system", "user"]
    assert out.completion_tokens > 0 and not out.tool_calls and out.report is None
    store, _ = _synthetic(1)
    class NearLimit:
        def generate(self, messages, tools):
            if len(messages) == 2:
                return ChatTurnResult(turn(("get_topology", {})), LLMCallStats(1100, 5, 0, .2, True))
            return ChatTurnResult(turn(("submit_report", {"payload": REPORT})), LLMCallStats(5990, 8, 0, .5, False))
    out = run_single_agent_episode(store, next(iter(store.cases)), NearLimit())
    assert out.metadata["termination_reason"] == "context_budget" and out.report is None
    assert out.cost_rmb == pytest.approx(.7) and out.thinking_leaks == 1
    assert (out.prompt_tokens, out.completion_tokens) == (7090, 13)
    assert len(out.messages) == 4 and [c.tool_name for c in out.tool_calls] == ["get_topology"]
    assert out.metadata["unpublished_tool_calls"] == [
        {"tool_call_id": "tc2", "tool_name": "submit_report", "status": "ok"}]


def test_single_agent_no_call_finishes_and_counts_every_turn():
    out, reqs, _ = run([turn(("get_topology", {})), turn(text="<think>secret</think>No more evidence.")])
    assert len(reqs) == 2 and len(out.tool_calls) == 1 and out.thinking_leaks == 1
    assert out.report is None and out.messages[-1]["content"] == "No more evidence."
    assert out.latency_ms >= 0 and out.prompt_tokens > 0 and out.completion_tokens > 0


def test_qwen_native_grouped_ids_and_real_production_schemas():
    pytest.importorskip("transformers")
    from opssleuth.agents.single_agent import local_qwen_tokenizer
    tok = local_qwen_tokenizer()
    if tok is None:
        pytest.skip("offline Qwen assets not installed")
    turns = [turn(("query_metrics", {"service": "cart", "metric": "cpu"}), ("get_topology", {}),
                  text="Measure CPU and read topology."), turn(("submit_report", {"payload": REPORT}))]
    out, calls, env = run(turns, "mcp")
    env.reset(out.case_id)
    schemas = tool_schemas(TRLTools(env), real=True)
    assert json.dumps(calls[0][1]) == json.dumps(schemas)  # order is visible to the native template
    fmt = PromptFormatter(SYSTEM, schemas)
    for i, msg in enumerate(turns):
        train_prefix = fmt.format_messages(env.messages, tok, add_generation_prompt=True)
        actual = tok.apply_chat_template(calls[i][0], tools=calls[i][1], enable_thinking=False,
            tokenize=True, return_dict=False, add_generation_prompt=True)
        assert list(actual) == train_prefix
        env.apply_turn(msg)
    ids, mask = env.token_trajectory(fmt, tok)
    native = tok.apply_chat_template(out.messages, tools=calls[-1][1], enable_thinking=False,
        tokenize=True, return_dict=False, add_generation_prompt=False)
    assert ids == fmt.format_messages(out.messages, tok) == list(native)
    assert len(mask) == len(ids) < 6000 and 0 < sum(mask) < len(mask)
    print(f"Qwen3 native train/serve/MCP parity: turns={len(turns)} ids={len(ids)} "
          f"sha256={sha256(json.dumps(ids).encode()).hexdigest()}")


def test_json_literal_service_name_is_not_coerced_to_wildcard():
    turns = [turn(("get_topology", {"service": "null"}))]
    direct, _, _ = run(turns, max_turns=1)
    mcp, _, _ = run(turns, "mcp", max_turns=1)
    assert json.loads(direct.messages[-1]["content"])["services"] == []
    assert mcp.messages == direct.messages


def test_native_incremental_suffix_does_not_spuriously_charge_utf8_bytes(monkeypatch):
    class TinyNativeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(100 + len(messages)*10))
        def encode(self, text, **kwargs):
            return [123]*10
    monkeypatch.setattr("opssleuth.agents.single_agent.local_qwen_tokenizer", TinyNativeTokenizer)
    class AlmostFull:
        def generate(self, messages, tools):
            return ChatTurnResult(turn(("get_topology", {})), LLMCallStats(5900, 20, 0, 0, False))
    store, _ = _synthetic(1)
    out = run_single_agent_episode(store, next(iter(store.cases)), AlmostFull(), max_turns=1)
    assert out.metadata["budget_check"] == "native_qwen3" and len(out.tool_calls) == 1


def test_real_http_json_strings_match_training_tokens():
    pytest.importorskip("transformers")
    import httpx
    from opssleuth.agents.llm_client import OpenAICompatChatClient
    from opssleuth.agents.single_agent import local_qwen_tokenizer
    tok = local_qwen_tokenizer()
    if tok is None:
        pytest.skip("offline Qwen assets not installed")
    store, labels = _synthetic(1)
    cid = next(iter(store.cases))
    env = OpsSleuthRolloutEnv(store, labels, anonymize_prob=0)
    env.reset(cid)
    turns = [turn(("query_metrics", {"metric": "cpu", "service": "cart",
                  "target_window": {"end_ts": 710, "start_ts": 501}}), text="Compare CPU."),
             turn(("submit_report", {"payload": REPORT}))]
    bodies = []
    def respond(request):
        body = json.loads(request.content)
        i = len(bodies)
        bodies.append(body)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert json.dumps(body["tools"]) == json.dumps(tool_schemas(TRLTools(env), real=True))
        assert list(tok.apply_chat_template(body["messages"], tools=body["tools"], enable_thinking=False,
            tokenize=True, add_generation_prompt=True, return_dict=False)) == PromptFormatter(
                SYSTEM, body["tools"]).format_messages(env.messages, tok, add_generation_prompt=True)
        msg = turns[i]
        env.apply_turn(msg)
        return httpx.Response(200, json={"choices": [{"message": msg}],
                              "usage": {"prompt_tokens": 1200, "completion_tokens": 100}})
    client = OpenAICompatChatClient("https://test.invalid/v1", "test", "Qwen3",
                                    transport=httpx.MockTransport(respond))
    out = run_single_agent_episode(store, cid, client)
    assert out.messages[1:] == env.messages and len(bodies) == 2
    print("Qwen3 literal OpenAI request-body token parity: both generation prompts match training")


def test_native_long_valid_tool_wire_matches_rollout_and_mcp():
    pytest.importorskip("transformers")
    from test_tool_query_regressions import _large_case
    from opssleuth.agents.single_agent import local_qwen_tokenizer
    from opssleuth.schemas import CaseGroundTruth, TimeWindow
    from opssleuth.telemetry.store import PrecomputedCaseStore
    from opssleuth.tools.truncation import estimate_tokens
    tok = local_qwen_tokenizer()
    if tok is None:
        pytest.skip("offline Qwen assets not installed")
    case, names = _large_case()
    cid = case.case_id
    store = PrecomputedCaseStore({cid: case})
    gt = CaseGroundTruth(case_id=cid, dataset="RE2", system="train_ticket", root_cause_service=names[0],
                         fault_type="cpu", fault_group="synthetic", inject_ts=60)
    base, target = TimeWindow(start_ts=0, end_ts=60), TimeWindow(start_ts=60, end_ts=61)
    env = OpsSleuthRolloutEnv(store, {cid: gt}, anonymize_prob=0, max_turns=1)
    env.reset(cid, base, target)
    msg = turn(("detect_anomalies", {"top_k": 8}))
    env.apply_turn(msg)
    wire = env.messages[-1]["content"]
    assert estimate_tokens(wire) <= 350 < len(tok.encode(wire, add_special_tokens=False))
    for transport in ("direct", "mcp"):
        out = run_single_agent_episode(store, cid, ScriptedChatClient(lambda *_: msg),
                                       base, target, max_turns=1, tool_transport=transport)
        assert out.messages[1:] == env.messages and out.tool_calls == env.tool_calls


def test_local_serving_preflight_rejects_stock_qwen_accepts_training_template():
    transformers = pytest.importorskip("transformers")
    from pathlib import Path
    from opssleuth.agents.single_agent import check_serving_tokenizer, local_qwen_tokenizer
    trained = local_qwen_tokenizer()
    if trained is None:
        pytest.skip("offline Qwen assets not installed")
    directory = Path(__file__).resolve().parents[1] / "data/cache/qwen3-tokenizer"
    candidate = transformers.AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    assert candidate.chat_template.strip() != trained.chat_template.strip()
    with pytest.raises(ValueError, match="template"):
        check_serving_tokenizer(candidate, trained)
    candidate.chat_template = trained.chat_template
    check_serving_tokenizer(candidate, trained)


@pytest.mark.parametrize("limit", [1, 3, 8])
def test_first_prompt_reserves_report_call(limit):
    _, sent, _ = run([turn(("submit_report", {"payload": REPORT}))], max_turns=limit)
    prompt = sent[0][0][1]["content"]
    assert f"Tool call budget: {limit} total, including submit_report." in prompt
    assert f"At most {limit - 1} investigative calls" in prompt


def test_estimated_budget_allows_ascii_history_through_submission(monkeypatch):
    monkeypatch.setattr("opssleuth.agents.single_agent.local_qwen_tokenizer", lambda: None)
    inspect = turn(("get_topology", {}), text="Check latency. " * 140)
    result, sent, _ = run([inspect] * 3 + [turn(("submit_report", {"payload": REPORT}))])
    assert len(sent) == 4 and result.report is not None
    assert result.metadata["budget_check"] == "estimated_tokens_with_margin"


@pytest.mark.parametrize("transport", ["direct", "mcp"])
def test_countdown_inside_tool_results(transport):
    from test_tool_query_regressions import _large_case
    from opssleuth.telemetry.store import PrecomputedCaseStore
    from opssleuth.schemas import TimeWindow
    from opssleuth.tools.truncation import estimate_tokens

    import pandas as pd

    case, names = _large_case()
    case.log_templates = pd.DataFrame([dict(service=names[0], level="ERROR", template="timeout",
        sample="request timeout " * 200, count=1, min_ts=60, max_ts=60)])
    actions = iter([turn(("get_topology", {}), ("get_topology", {"offset": -1})),
                    turn(("search_logs", {"service": names[0]})),
                    turn(("submit_report", {"payload": REPORT}))])
    out = run_single_agent_episode(PrecomputedCaseStore({case.case_id: case}), case.case_id,
        ScriptedChatClient(lambda *_: next(actions)), TimeWindow(start_ts=0, end_ts=60),
        TimeWindow(start_ts=60, end_ts=61), max_turns=4, tool_transport=transport)
    wires = [m["content"] for m in out.messages if m["role"] == "tool"]
    page, invalid, log, submit = map(json.loads, wires)
    assert page["truncated"] and invalid["status"] == "error"
    for i, reply in enumerate((page, invalid, log), 1):
        assert list(reply)[:2] == ["tool_call_id", "calls_remaining"]
        assert (reply["tool_call_id"], reply["calls_remaining"]) == (f"tc{i}", 4-i)
        assert "call_id" not in reply and ("action_required" in reply) == (i == 3)
    assert list(log)[2] == "action_required" and log["action_required"] == "FINAL_CALL_USE_submit_report_NOW"
    assert log["content"].startswith("<telemetry_data>") and log["content"].endswith("</telemetry_data>")
    assert submit["status"] == "accepted" and "calls_remaining" not in submit
    assert max(map(estimate_tokens, wires)) <= 350


def test_submit_report_describes_reference_keys_and_signal_types():
    from opssleuth.training.production_schemas import production_schemas
    tool = next(t["function"] for t in production_schemas() if t["function"]["name"] == "submit_report")
    desc = tool["parameters"]["properties"]["payload"]["description"]
    for fragment in ('status: "diagnosed"|"insufficient_evidence"', 'tool_call_id ("tc1"...',
                     'signal ("metric"|"log"|"trace")', 'backup_candidates: [{service, confidence}]',
                     '"cpu"|"mem"|"disk"|"delay"|"loss"|"socket"|null'):
        assert fragment in desc
