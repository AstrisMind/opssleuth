"""Offline replay contracts; every episode here is synthetic."""
import json
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from opssleuth.agents.llm_client import AgentRunOutput
from opssleuth.eval.scorer import ToolCallRecord
from opssleuth.observability.langfuse_tracer import LangfuseTracer
from opssleuth.observability.replay import (
    append_episode_jsonl, build_episode_record, classify_failure, load_episodes_jsonl,
    render_episode_replay,
)
from opssleuth.schemas import CaseGroundTruth, ReportPayload


def gt(dataset="RE2"):
    return CaseGroundTruth(case_id="c1", dataset=dataset, system="tt", root_cause_service="db",
                           fault_type="cpu", fault_group="tt::db::cpu", inject_ts=500)


def run(pred="ui", backups=(), calls=(), metadata=None, status="diagnosed"):
    report = ReportPayload.model_validate(dict(status=status,
        root_cause=dict(service=pred, fault_type="cpu", confidence=.7),
        backup_candidates=[dict(service=b, confidence=.1) for b in backups], evidence_refs=[],
        observed_facts=["slow"], next_readonly_checks=["inspect logs"], suggested_remediation=""))
    return AgentRunOutput("c1", [{"role":"user", "content":"inspect"}], list(calls), report,
                          21, 7, .15, 52, 1, metadata or {})


def record(pred="ui", seed=0, **kwargs):
    return build_episode_record("#2", seed, run(pred, **kwargs), gt(), [("ui","order"),("order","db")])


@pytest.mark.parametrize("pred,call,truncated,expected", [
    ("db", ToolCallRecord("t","search_logs",{},"error",set()), True, "correct"),
    ("ui", ToolCallRecord("t","query_metrics",{},"ok",{"db"}), True, "misjudged_in_context"),
    ("ui", ToolCallRecord("t","query_metrics",{"service":"db"},"ok",set()), False, "truncated_or_buried"),
    ("ui", ToolCallRecord("t","detect_anomalies",{},"ok",set()), True, "truncated_or_buried"),
    ("ui", ToolCallRecord("t","query_metrics",{"service":"db"},"error",set()), False, "truncated_or_buried"),
    ("ui", ToolCallRecord("t","search_logs",{"service":"db"},"unavailable",set()), False, "truncated_or_buried"),
    ("ui", ToolCallRecord("t","query_metrics",{"service":"ui"},"ok",{"ui"}), False, "unvisited_root_cause"),
])
def test_failure_priority(pred, call, truncated, expected):
    assert classify_failure(run(pred, calls=[call]), gt(), truncated) == expected


def test_scores_abstention_identity_and_replay_context():
    case = run("ui", ["db"], [ToolCallRecord("t","detect_anomalies",{},"ok",{"ui","db"})],
               {"cost_complete":False,"unknown_usage_attempts":1,
                "specialist_messages":{"metric":[{"role":"tool","content":"visible spike"}]}})
    rec = build_episode_record("#3", 7, case, gt(), [("ui","order"),("order","db")])
    assert (rec.ac1, rec.ac3, rec.fault_type_hit, rec.cascade_upstream_error) == (0,1,True,True)
    assert rec.failure_category == "misjudged_in_context" and rec.tool_calls[0]["services_mentioned"] == ["db","ui"]
    assert (rec.prompt_tokens,rec.completion_tokens,rec.cost_rmb,rec.latency_ms,rec.thinking_leaks) == (21,7,.15,52,1)
    rendered = render_episode_replay(rec, baseline_pred="order")
    for fragment in ("misjudged_in_context","cascade_upstream_error=True","db","order","metric",
                     "visible spike","cost_complete=False","inspect"):
        assert fragment in rendered
    assert not build_episode_record("#3", 7, case, gt("RE3"), []).fault_type_hit
    abstain = record("db", status="insufficient_evidence")
    assert abstain.ac1 == abstain.ac3 == 0 and abstain.predicted_service is None
    case.report = None
    assert classify_failure(case, gt(), True) == "invalid_report_format"
    assert build_episode_record("#2", 0, case, gt(), []).reward == -1
    case.case_id = "different"
    with pytest.raises(ValueError, match="case"):
        build_episode_record("#2", 0, case, gt(), [])


def test_jsonl_persistence_recovery_and_corruption(tmp_path):
    path = tmp_path / "nested" / "replay.jsonl"
    assert load_episodes_jsonl(path) == []
    rec = record()
    append_episode_jsonl(path, rec)
    assert load_episodes_jsonl(path) == [rec]
    path.write_bytes(path.read_bytes().rstrip(b"\r\n"))
    append_episode_jsonl(path, record("db", 1))
    assert [r.seed for r in load_episodes_jsonl(path)] == [0,1]
    with path.open("ab") as f:
        f.write(b'{"incomplete":')
    damaged = path.read_bytes()
    with pytest.raises(ValueError, match="line 3"):
        load_episodes_jsonl(path)
    with pytest.raises(ValueError):
        append_episode_jsonl(path, record("db", 2))
    assert path.read_bytes() == damaged
    path.write_text((rec.model_dump_json() + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_episodes_jsonl(path)


CLI = Path(__file__).resolve().parents[1] / "scripts" / "replay_case.py"


def cli(path, *args):
    return subprocess.run([sys.executable, str(CLI), "--jsonl", str(path), *args],
                          capture_output=True, text=True, encoding="utf-8")


def test_cli_lists_real_seed_matched_flips_in_both_directions(tmp_path):
    current, old = tmp_path / "agent.jsonl", tmp_path / "baseline.jsonl"
    for seed, before, after in [(0,"ui","db"), (1,"db","order"), (2,"db","db")]:
        append_episode_jsonl(current, record(after, seed, metadata={"baseline_pred":before,
                            "baseline_upstream_error":before == "ui"}))
    for seed, before in [(2,"db"),(1,"db"),(0,"ui")]:
        append_episode_jsonl(old, record(before, seed))
    for compare in [str(old),"#0a"]:
        out = cli(current, "--list-flips-vs", compare)
        assert out.returncode == 0, out.stderr
        assert "wrong_to_right" in out.stdout and "seed=0" in out.stdout and "upstream" in out.stdout
        assert "right_to_wrong" in out.stdout and "seed=1" in out.stdout and "seed=2" not in out.stdout
    viewed = cli(current,"--case-id","c1","--seed","1")
    assert viewed.returncode == 0 and "seed=1" in viewed.stdout and "seed=0" not in viewed.stdout
    assert cli(current,"--case-id","missing").returncode != 0


def test_tracer_no_credentials_no_dependency_no_network(monkeypatch):
    def unavailable():
        pytest.fail("SDK constructed without credentials")
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(Langfuse=unavailable))
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    for flag in (False, None, True):
        tracer = LangfuseTracer(flag)
        tracer.log_episode(record())
        tracer.flush()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY","pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY","sk-test")
    monkeypatch.setitem(sys.modules, "langfuse", None)
    LangfuseTracer().log_episode(record())


def test_configured_tracer_verifies_dataset_and_scores_without_network(monkeypatch):
    calls, scores, observations, runs = [], [], [], []

    class Fake:
        def create_dataset(self, *, name):
            calls.append(name)
        def create_dataset_item(self, *, dataset_name, id, input, expected_output):
            assert input == {"case_id":"c1"} and expected_output == {"service":"db"}
            calls.append(id)
            return SimpleNamespace(id=id, dataset_id=dataset_name)
        def run_experiment(self, *, name, run_name, experiment_id, data, task):
            runs.append((name, run_name, experiment_id, data[0].id))
            task(item=data[0])
            return SimpleNamespace(item_results=[data[0]])
        @contextmanager
        def start_as_current_observation(self, *, name, as_type, input, output, metadata):
            observations.append((name, as_type, input, output, metadata))
            yield SimpleNamespace(trace_id="fake-trace")
        def create_score(self, *, name, value, trace_id):
            scores.append((name, value, trace_id))
        def flush(self):
            calls.append("flush")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY","pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY","sk-test")
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(Langfuse=Fake))
    tracer = LangfuseTracer()
    rec = record("db", calls=[ToolCallRecord("t","query_metrics",{"service":"db"},"ok",{"db"})])
    rec.metadata["specialist_messages"] = {"metric": [{"role":"tool", "tool_call_id":"t", "name":"query_metrics",
                                     "content":'{"status":"ok","target_val":27}'}]}
    tracer.log_episode(rec)
    tracer.flush()
    assert runs and calls[-1] == "flush"
    assert {"ac1","ac3","reward"} <= {s[0] for s in scores}
    assert all(s[2] == "fake-trace" for s in scores)
    metadata = observations[0][-1]
    assert (metadata["prompt_tokens"], metadata["completion_tokens"], metadata["cost_rmb"],
            metadata["latency_ms"]) == (21,7,.15,52)
    assert ("query_metrics","tool") in [(n,k) for n,k,*_ in observations]
    assert observations[-1][3] == {"status":"ok","target_val":27}
