import json
from pathlib import Path
import runpy
import sys

import httpx
import pytest

from opssleuth.agents.llm_client import ChatTurnResult, LLMCallStats, OpenAICompatChatClient
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.splits import build_split_manifest, save_split_manifest
from opssleuth.eval import runner
from opssleuth.observability.langfuse_tracer import LangfuseTracer
from opssleuth.observability.replay import load_episodes_jsonl
from opssleuth.telemetry.cache_io import write_indexed_cache
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore


@pytest.fixture
def corpus(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    labels = {g.case_id: g for g in gts}
    manifest = build_split_manifest(gts, seed=42)
    ids = manifest.splits["dev"]
    store = PrecomputedCaseStore({r.case_id: precompute_case(audit_and_scrub_case(r, labels[r.case_id])[0])
                                  for r in raws if r.case_id in ids})
    return store, labels, ids, manifest


class Dummy:
    def __init__(self, calls, cost=1, fault=False):
        self.calls, self.cost, self.fault = calls, cost, fault

    def generate(self, messages, tools):
        self.calls.append(1)
        if self.fault:
            raise TimeoutError("transport timed out")
        payload = {"status": "insufficient_evidence",
                   "root_cause": {"service": None, "fault_type": None, "confidence": 0},
                   "evidence_refs": [], "observed_facts": [], "backup_candidates": [],
                   "next_readonly_checks": ["inspect logs"], "suggested_remediation": ""}
        msg = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "submit_report", "arguments": {"payload": payload}}}]}
        return ChatTurnResult(msg, LLMCallStats(100, 30, 5., self.cost, False))


def test_budget_resume_config_isolation_and_summary(corpus, tmp_path):
    store, labels, ids, _ = corpus
    calls = []
    kw = dict(store=store, labels=labels, case_ids=ids, out_dir=tmp_path, seeds=(7, 9),
              client_factory=lambda s: Dummy(calls), run_config={"model": "dummy-v1"})
    with pytest.raises(runner.BudgetExceededError, match="2"):
        runner.evaluate_experiment("#2", **kw, max_cost_rmb=1.5)
    journal = tmp_path / "trajectories.jsonl"
    assert len(calls) == len(load_episodes_jsonl(journal)) == 2
    with pytest.raises(runner.BudgetExceededError):
        runner.evaluate_experiment("#2", **kw, max_cost_rmb=2)
    for exp, override in [("#1", {}), ("#2", {"run_config": {"model": "dummy-v2"}}),
                          ("#2", {"case_ids": ids[:1]}), ("#2", {"seeds": (7,)})]:
        with pytest.raises(ValueError, match="config"):
            runner.evaluate_experiment(exp, **(kw | override))
    assert len(calls) == 2
    s = runner.evaluate_experiment("#2", **kw, max_cost_rmb=100)
    rows = load_episodes_jsonl(journal)
    assert len(calls) == len(rows) == len(ids) * 2 == len({(r.case_id, r.seed) for r in rows})
    assert all({"baseline_pred", "baseline_upstream_error", "baseline_ac1"} <= r.metadata.keys() for r in rows)
    assert set(s["by_dataset"]) == {labels[c].dataset for c in ids}
    for block in [s["overall"], *s["by_dataset"].values()]:
        assert block["total_cost_rmb"] == block["n_episodes"]
        assert block["mean_total_tokens"] == 130 and block["latency_p95_ms"] >= block["latency_p50_ms"]
        assert block["ac1_ci95"] == [0, 0] and block["paired_vs_0a"]["diff_mean"] <= 0
        assert block["coverage_rate"] == 0 and block["answered_ac1"] is None
        assert block["abstention_rate"] == 1 and block["abstention_accuracy"] is None
        assert sum(block["failure_breakdown"].values()) == block["n_episodes"]
    assert s == json.loads((tmp_path / "summary.json").read_text())
    tail = rows[-1]
    (tmp_path / "pending.json").write_text(json.dumps({"case_id": tail.case_id, "seed": tail.seed}))
    assert runner.evaluate_experiment("#2", **kw, max_cost_rmb=100) == s
    assert len(calls) == len(rows) and not (tmp_path / "pending.json").exists()


def test_timeout_never_rebills_unreconciled_call(corpus, tmp_path):
    store, labels, ids, _ = corpus
    calls = []
    def run():
        return runner.evaluate_experiment("#1", store, labels, ids, lambda s: Dummy(calls, fault=True), tmp_path)
    with pytest.raises(runner.UnknownSpendError, match="provider"):
        run()
    with pytest.raises(runner.UnknownSpendError, match="provider"):
        run()
    assert len(calls) == 1 and not (tmp_path / "summary.json").exists()


def test_unknown_partial_cost_blocks_even_with_completed_row(corpus, tmp_path, monkeypatch):
    store, labels, ids, _ = corpus
    calls = []
    original = runner.run_fixed_sop_episode
    def unknown(*args):
        run = original(*args)
        run.metadata.update(cost_complete=False, unknown_usage_attempts=1)
        return run
    monkeypatch.setattr(runner, "run_fixed_sop_episode", unknown)
    for _ in range(2):
        with pytest.raises(runner.UnknownSpendError):
            runner.evaluate_experiment("#1", store, labels, ids, lambda s: Dummy(calls), tmp_path)
    assert len(calls) == 1 and len(load_episodes_jsonl(tmp_path / "trajectories.jsonl")) == 1


CLI = Path(__file__).resolve().parents[1] / "scripts" / "run_agent_eval.py"


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(CLI), *map(str, args)])
    runpy.run_path(str(CLI), run_name="__main__")


@pytest.mark.parametrize("split", ["test_id", "test_cross_system"])
def test_sealed_guard_before_manifest_or_cache(split, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        cli(monkeypatch, "--mock", "--exp", "#2", "--split", split, "--manifest", tmp_path / "nonexistent")
    assert "sealed" in capsys.readouterr().err


def test_cli_all_four_mock_methods(corpus, tmp_path, monkeypatch):
    store, labels, ids, manifest = corpus
    save_split_manifest(manifest, tmp_path / "manifest.json")
    write_indexed_cache(((store.get_case(c), labels[c]) for c in ids), tmp_path / "cache")
    def forbidden(*args, **kwargs):
        pytest.fail("offline mock tried to construct live infrastructure")
    monkeypatch.setattr(OpenAICompatChatClient, "__init__", forbidden)
    monkeypatch.setattr(LangfuseTracer, "__init__", forbidden)
    for exp in ("#1", "#2", "#3", "#4", "#5", "#6"):
        out = tmp_path / exp
        cli(monkeypatch, "--mock", "--exp", exp, "--cache-dir", tmp_path / "cache", "--manifest",
            tmp_path / "manifest.json", "--out-dir", out, "--seeds", "0,1", "--checkpoint-id", "fixture")
        assert json.loads((out / "run_config.json").read_text())["parameters"]["checkpoint_id"] == "fixture"
        s = json.loads((out / "summary.json").read_text())
        assert s["mode"] == "mock" and s["split"] == "dev"
        assert s["overall"]["total_cost_rmb"] == 0 and s["overall"]["n_cases"] == len(ids)
        rows = load_episodes_jsonl(out / "trajectories.jsonl")
        assert len(rows) == 2 * len(ids) and all(r.status == "diagnosed" and r.report["evidence_refs"] for r in rows)
        if exp == "#3":
            assert all(any(c["tool_name"] == "query_metrics" and c["status"] == "ok" for c in r.tool_calls) for r in rows)


def test_seed_reaches_provider_without_live_traffic():
    seen = []
    def reply(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                         "usage": {"prompt_tokens": 4, "completion_tokens": 1}})
    OpenAICompatChatClient("https://example.invalid", "k", "m", seed=17,
                           transport=httpx.MockTransport(reply)).generate([], [])
    assert seen[0]["seed"] == 17

def test_mixed_seed_results_are_paired_once_per_case(corpus, tmp_path, monkeypatch):
    store, labels, ids, _ = corpus
    cid = ids[0]
    original_build = runner.build_episode_record
    def mixed(experiment, seed, run, gt, edges):
        row = original_build(experiment, seed, run, gt, edges)
        return row.model_copy(update={"ac1": int(seed == 8)})
    monkeypatch.setattr(runner, "build_episode_record", mixed)
    s = runner.evaluate_experiment("#1", store, labels, [cid], lambda s: Dummy([]),
                                   tmp_path, seeds=(7, 8))["overall"]
    assert s["n_cases"] == 1 and s["n_episodes"] == 2
    assert s["ac1"] == .5 and s["ac1_ci95"] == [.5, .5]
    baseline = load_episodes_jsonl(tmp_path / "trajectories.jsonl")[0].metadata["baseline_ac1"]
    diff = .5 - baseline
    assert (s["paired_vs_0a"]["diff_mean"], s["paired_vs_0a"]["ci_low"], s["paired_vs_0a"]["ci_high"]) == (diff, diff, diff)
