from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.schemas import TimeWindow
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.training.prompt_formatter import PromptFormatter
from opssleuth.training.env import OpsSleuthRolloutEnv


class _DummyTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False, enable_thinking=False):
        assert enable_thinking is False
        text = "|".join(f"{m['role']}:{m.get('content','')}" for m in messages)
        return [ord(ch) for ch in text]


def test_prompt_formatter_token_ids_match_between_langgraph_and_trl():
    fmt = PromptFormatter(system_prompt="You are an SRE.", tool_schemas=[{"name": "get_topology"}])
    tok = _DummyTokenizer()
    trl_msgs = [
        {"role": "user", "content": "Investigate window"},
        {"role": "assistant", "content": "Checking topology"},
        {"role": "tool", "name": "get_topology", "tool_call_id": "tc1", "content": "{}"},
    ]
    lg_msgs = [
        {"type": "human", "content": "Investigate window"},
        {"type": "ai", "content": "Checking topology"},
        {"type": "tool", "name": "get_topology", "tool_call_id": "tc1", "content": "{}"},
    ]
    ids_trl = fmt.format_messages(trl_msgs, tok)
    ids_lg = fmt.format_messages(fmt.from_langgraph_messages(lg_msgs), tok)
    assert ids_trl == ids_lg


def test_rollout_env_isolation_append_only_and_tool_mask(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt_map = {g.case_id: g for g in gts}
    cases = {r.case_id: precompute_case(audit_and_scrub_case(r, gt_map[r.case_id])[0]) for r in raws}
    store = PrecomputedCaseStore(cases)
    tt_id = next(cid for cid, c in cases.items() if c.system == "train_ticket")
    pc = cases[tt_id]
    mid = (pc.retention_window.start_ts + pc.retention_window.end_ts) // 2
    base_w = TimeWindow(start_ts=pc.retention_window.start_ts, end_ts=mid)
    targ_w = TimeWindow(start_ts=mid, end_ts=pc.retention_window.end_ts)

    env_a = OpsSleuthRolloutEnv(store, gt_map, anonymize_prob=0.0, max_turns=8)
    env_b = OpsSleuthRolloutEnv(store, gt_map, anonymize_prob=1.0, max_turns=8)
    env_a.reset(tt_id, base_w, targ_w, seed=1)
    env_b.reset(tt_id, base_w, targ_w, seed=2)

    out_a = env_a.call_tool("get_topology", {})
    out_b = env_b.call_tool("get_topology", {})
    assert "ts-db" in out_a
    assert "ts-db" not in out_b and "svc_" in out_b
    # Verify assistant-vs-tool mask marks tool output tokens as 0
    assert env_a.last_turn_mask_role() == 0
    assert len(env_a.tool_calls) == 1 and len(env_b.tool_calls) == 1

import json

import pytest

from opssleuth.telemetry.windows import default_windows


@pytest.fixture
def episode_inputs(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt = next(g for g in gts if g.system == "train_ticket" and g.dataset == "RE2")
    raw = next(r for r in raws if r.case_id == gt.case_id)
    pc = precompute_case(audit_and_scrub_case(raw, gt)[0])
    return PrecomputedCaseStore({pc.case_id: pc}), {gt.case_id: gt}, pc


class _StructuredTokenizer:
    """An additive chat template including headers, tool IDs, schemas and argument values."""
    def apply_chat_template(self, messages, tools, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is True and enable_thinking is False
        text = json.dumps(tools) + "|"
        for msg in messages:
            text += "[" + msg["role"] + "]" + json.dumps(msg, ensure_ascii=False) + "[end]"
        if add_generation_prompt:
            text += "[assistant]"
        return {"input_ids": list(text.encode())}


def test_canonical_nested_tool_calls_preserve_ids_args_system_and_prefix():
    fmt = PromptFormatter("S", [{"name": "inspect"}])
    lg = [{"type": "system", "content": "S"}, {"type": "human", "content": "check"},
          {"type": "ai", "content": "", "tool_calls": [{"type": "tool_call", "name": "inspect",
              "args": {"tags": ["α"], "n": 3}, "id": "tc1"}]},
          {"type": "tool", "name": "inspect", "tool_call_id": "tc1", "content": "{}"}]
    hf = [{"role": "user", "content": "check"},
          {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "type": "function",
            "function": {"name": "inspect", "arguments": '{"tags":["α"],"n":3}'}}]},
          {"role": "tool", "name": "inspect", "tool_call_id": "tc1", "content": "{}"}]
    tok = _StructuredTokenizer()
    ids = fmt.format_messages(fmt.from_langgraph_messages(lg), tok)
    assert ids == fmt.format_messages(hf, tok)
    text = bytes(ids).decode()
    assert text.count("[system]") == 1 and '"id": "tc1"' in text
    assert '"arguments": {"tags": ["α"], "n": 3}' in text
    with pytest.raises(ValueError):
        PromptFormatter("S", [], enable_thinking=True)


def test_env_default_windows_anonymous_scoring_and_reset_isolation(episode_inputs):
    store, gts, pc = episode_inputs
    env = OpsSleuthRolloutEnv(store, gts, anonymize_prob=1)
    env.reset(pc.case_id, seed=7)
    assert (env.baseline_window, env.target_window) == default_windows(pc.retention_window)
    anon = env.effective_gt.root_cause_service
    assert anon.startswith("svc_") and anon != gts[pc.case_id].root_cause_service
    assert anon not in env.messages[0]["content"] and "tc1" in env.messages[0]["content"]
    reply = json.loads(env.call_tool("query_metrics", {"service": anon, "metric": "cpu"}))
    assert reply["base_val"] is not None and reply["target_val"] is not None
    tc = env.tool_calls[0]
    assert tc.tool_call_id == "tc1" and tc.services_mentioned == {anon}
    payload = {"status": "diagnosed", "root_cause": {"service": anon, "fault_type": "cpu", "confidence": .9},
               "backup_candidates": [], "evidence_refs": [{"service": anon, "signal": "metric",
                "tool_call_id": "tc1", "observation": "reported CPU increased"}],
               "observed_facts": [], "next_readonly_checks": [], "suggested_remediation": ""}
    assert json.loads(env.call_tool("submit_report", {"payload": payload}))["status"] == "accepted"
    assert env.terminated and env.compute_reward() > 1
    frozen = json.dumps(env.messages, sort_keys=True)
    assert json.loads(env.call_tool("get_topology", {}))["code"] == "EPISODE_TERMINATED"
    assert json.dumps(env.messages, sort_keys=True) == frozen
    base, target = TimeWindow(start_ts=pc.retention_window.start_ts, end_ts=pc.retention_window.start_ts+1), env.target_window
    env.reset(pc.case_id, base, target, seed=7)
    assert env.baseline_window == base and not env.terminated and not env.tool_calls and env.report is None
    assert len(env.messages) == 1 and env.effective_gt.root_cause_service == anon


def test_real_outputs_bind_services_and_invalid_submit_or_turn_limit_terminate(episode_inputs):
    store, gts, case = episode_inputs
    env = OpsSleuthRolloutEnv(store, gts, anonymize_prob=0, max_turns=8)
    env.reset(case.case_id)
    env.call_tool("query_metrics", {"service": "ts-db", "metric": "not-a-metric"})
    env.call_tool("search_logs", {"service": "ts-db", "pattern": "no such event"})
    assert not any(r.services_mentioned for r in env.tool_calls)
    env.call_tool("query_traces", {"service": "ts-db"})
    assert env.tool_calls[-1].services_mentioned == {"ts-db", "ts-order"}
    env.call_tool("search_logs", {"service": "ts-db", "window": {
        "start_ts": 0, "end_ts": 1}})
    assert env.tool_calls[-1].status == "error" and not env.tool_calls[-1].services_mentioned
    for _ in range(4):
        env.call_tool("get_topology", {})
    assert env.terminated and len(env.tool_calls) == 8 and env.compute_reward() == -1.
    env.reset(case.case_id)
    result = env.call_tool("submit_report", {"payload": {"status": "bad"}})
    assert json.loads(result)["status"] == "validation_error" and env.report is None and env.terminated
    assert env.compute_reward() == -1.


def test_env_token_mask_matches_each_actual_token_and_is_append_only(episode_inputs):
    store, gts, case = episode_inputs
    env = OpsSleuthRolloutEnv(store, gts, anonymize_prob=0)
    env.reset(case.case_id)
    tok, fmt = _StructuredTokenizer(), PromptFormatter("S", [])
    expected, mask = env.token_trajectory(fmt, tok)
    assert expected and mask == [0] * len(expected)
    for name, args in (("get_topology", {}), ("detect_anomalies", {"top_k": 1})):
        previous, previous_mask = expected, mask
        env.call_tool(name, args)
        before = fmt.format_messages(env.messages[:-2], tok, add_generation_prompt=True)
        action = fmt.format_messages(env.messages[:-1], tok)
        expected, mask = env.token_trajectory(fmt, tok)
        assert expected[:len(previous)] == previous and mask[:len(previous)] == previous_mask
        assert expected == fmt.format_messages(env.messages, tok)
        assert mask[len(previous):len(before)] == [0] * (len(before)-len(previous))
        assert mask[len(before):len(action)] == [1] * (len(action)-len(before))
        assert mask[len(action):] == [0] * (len(expected)-len(action))
        assert len(mask) == len(expected) and mask == env.env_token_mask


def test_explicit_and_implicit_windows_record_two_successful_calls(episode_inputs):
    store, labels, case = episode_inputs
    env = OpsSleuthRolloutEnv(store, labels, anonymize_prob=0)
    env.reset(case.case_id)
    args = {"service": "ts-db", "metric": "cpu"}
    env.call_tool("query_metrics", args)
    env.call_tool("query_metrics", {**args, "baseline_window": env.baseline_window.model_dump(),
                                    "target_window": env.target_window.model_dump()})
    payload = {"status": "insufficient_evidence",
               "root_cause": {"service": None, "fault_type": None, "confidence": 0.},
               "backup_candidates": [], "evidence_refs": [], "observed_facts": [],
               "suggested_remediation": "", "next_readonly_checks": ["inspect logs"]}
    env.call_tool("submit_report", {"payload": payload})
    assert env.compute_reward() == .15
    assert env.tool_calls[0].tool_call_id != env.tool_calls[1].tool_call_id
    assert env.tool_calls[0].args == env.tool_calls[1].args
    # Effective args are normalized for the scorer, not rewritten into the model's action history.
    assert env.messages[1]["tool_calls"][0]["function"]["arguments"] == args


def test_invented_call_id_is_not_scored_as_grounded(episode_inputs):
    store, labels, case = episode_inputs
    env = OpsSleuthRolloutEnv(store, labels, anonymize_prob=0)
    env.reset(case.case_id)
    env.call_tool("query_metrics", {"service": "ts-db", "metric": "cpu"})
    payload = {"status": "diagnosed", "root_cause": {"service": "ts-db", "fault_type": "cpu", "confidence": .9},
               "backup_candidates": [], "evidence_refs": [{"service": "ts-db", "signal": "metric",
                "tool_call_id": "never-executed", "observation": "CPU increased"}],
               "observed_facts": [], "next_readonly_checks": [], "suggested_remediation": ""}
    env.call_tool("submit_report", {"payload": payload})
    assert env.compute_reward() == .2


def test_formatter_preserves_sampled_argument_order_against_native_template():
    fmt, tok = PromptFormatter("S", []), _StructuredTokenizer()
    def ids(args):
        call = {"type": "function", "function": {"name": "search_logs", "arguments": args}}
        msg = {"role": "assistant", "content": "", "tool_calls": [call]}
        raw = tok.apply_chat_template([{"role": "system", "content": "S"}, msg], tools=[],
                tokenize=True, add_generation_prompt=False, enable_thinking=False)["input_ids"]
        rendered = fmt.format_messages([msg], tok)
        assert rendered == raw
        return rendered
    assert ids({"service": "db", "window": {"start_ts": 4, "end_ts": 10}}) != (
        ids({"window": {"end_ts": 10, "start_ts": 4}, "service": "db"}))


def test_cpu_mask_does_not_credit_template_newline_after_assistant_eos(episode_inputs):
    class StopTokenizer(_StructuredTokenizer):
        eos_token_id = 300
        def apply_chat_template(self, messages, **kwargs):
            ids = []
            for m in messages:
                ids += list(("[" + m["role"] + "]").encode()) + list(m["content"].encode())
                ids += [300, 10]
            if kwargs["add_generation_prompt"]:
                ids += list(b"[assistant]")
            return ids
        def decode(self, ids):
            return "".join("<eos>" if i == 300 else chr(i) for i in ids)

    store, labels, pc = episode_inputs
    env = OpsSleuthRolloutEnv(store, labels, anonymize_prob=0)
    env.reset(pc.case_id)
    env.call_tool("get_topology", {})
    formatter, tokenizer = PromptFormatter("S", []), StopTokenizer()
    end = len(formatter.format_messages(env.messages[:2], tokenizer))
    ids, mask = env.token_trajectory(formatter, tokenizer)
    assert ids[end-2:end] == [300, 10]
    assert mask[end-2:end] == [1, 0]  # TRL adds the newline as part of the tool suffix.
