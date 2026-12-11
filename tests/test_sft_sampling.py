import json
from dataclasses import replace

import pytest
from opssleuth.agents.llm_client import AgentRunOutput
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.splits import build_split_manifest, save_split_manifest
from opssleuth.eval.scorer import ToolCallRecord
from opssleuth.schemas import ReportPayload
from opssleuth.training import sft_sampling as s


def episode(gt):
    svc = gt.root_cause_service
    report = ReportPayload.model_validate(dict(status="diagnosed",
        root_cause=dict(service=svc, fault_type=None, confidence=.8),
        evidence_refs=[dict(service=svc, signal="metric", tool_call_id="a", observation="spike")],
        observed_facts=["spike"], backup_candidates=[], next_readonly_checks=[], suggested_remediation=""))
    return AgentRunOutput(gt.case_id, [{"role":"user","content":"inspect"},
                          {"role":"assistant","content":"spike"}],
                          [ToolCallRecord("a","query_metrics",{},"ok",{svc}),
                           ToolCallRecord("b","query_traces",{},"unavailable",set())],
                          report, 10, 2, 1., 0., 0, {})


@pytest.fixture
def corpus(tmp_path, synthetic_rcaeval_dir):
    _, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    m = build_split_manifest(gts)
    path = tmp_path / "manifest.json"
    save_split_manifest(m, path)
    return {g.case_id:g for g in gts}, sorted(m.splits["train"])[:2], path


def test_rejection_gate(corpus):
    labels, ids, _ = corpus
    gt = labels[ids[0]]
    r = episode(gt)
    assert s.check_sft_acceptance(r, gt) == (True,"accepted")
    for changed, why in [(replace(r,report=None),"no_report"),
        (replace(r,report=r.report.model_copy(update={"status":"insufficient_evidence"})),"abstention"),
        (replace(r,thinking_leaks=1),"thinking_leak"),
        (replace(r,tool_calls=[replace(r.tool_calls[0],status="error")]),"tool_error"),
        (replace(r,tool_calls=[]),"missing_grounded_evidence"),
        (replace(r,messages=[]),"over_budget")]:
        assert s.check_sft_acceptance(changed,gt) == (False,why)
    assert s.check_sft_acceptance(r,gt.model_copy(update={"root_cause_service":"other"}))[1]=="wrong_service"
    assert s.check_sft_acceptance(r,gt,max_tokens=50)[1]=="over_budget"


def test_sampler_durable_coverage(corpus,tmp_path,monkeypatch):
    labels, ids, manifest = corpus
    calls=[]
    def rollout(store,cid,client):
        calls.append(cid)
        r=episode(labels[cid])
        return r if cid==ids[0] else replace(r,report=None)
    monkeypatch.setattr(s,"run_single_agent_episode",rollout)
    out=tmp_path/"run"
    def sample(**kw):
        return s.sample_sft_trajectories(None,labels,ids,lambda seed: object(),out,manifest_path=manifest,**kw)
    with pytest.raises(s.BudgetExceededError):
        sample(max_cost_rmb=2)
    assert calls==[ids[0]]*2
    report=sample()
    assert report["overall"]["uncovered_case_ids"]==ids[1:]
    assert report["overall"]["acceptance_rate"]==2/8
    assert report["overall"]["total_cost_rmb"]==8
    assert sum(v["total_attempts"] for v in report["by_fault_type"].values())==8
    assert sum(v["covered_cases"] for v in report["by_dataset"].values())==1
    assert sample()==report and len(calls)==8
    with pytest.raises(ValueError,match="config"):
        sample(run_config={"changed":True})
    with pytest.raises(ValueError,match="train"):
        s.sample_sft_trajectories(None,labels,["sealed"],lambda _:None,out,manifest_path=manifest)
    other=tmp_path/"pending"
    def timeout(*a):
        raise TimeoutError()
    monkeypatch.setattr(s,"run_single_agent_episode",timeout)
    for _ in range(2):
        with pytest.raises(s.UnknownSpendError):
            s.sample_sft_trajectories(None,labels,ids,lambda _:object(),other,manifest_path=manifest)
    assert json.loads((other/"pending.json").read_text())["case_id"]==ids[0]


def test_parallel_workers_and_seamless_resume_from_serial(corpus,tmp_path,monkeypatch):
    labels, ids, manifest = corpus
    calls=[]
    def rollout(store,cid,client):
        calls.append(cid)
        r=episode(labels[cid])
        return r if cid==ids[0] else replace(r,report=None)
    monkeypatch.setattr(s,"run_single_agent_episode",rollout)
    out=tmp_path/"parallel"
    # Start serial (workers=1) and stop after 2 attempts via budget cap
    with pytest.raises(s.BudgetExceededError):
        s.sample_sft_trajectories(None,labels,ids,lambda _:object(),out,manifest_path=manifest,max_cost_rmb=2,workers=1)
    assert len(calls)==2
    # Seamlessly resume the exact same directory with workers=4 (zero config mismatch!)
    report=s.sample_sft_trajectories(None,labels,ids,lambda _:object(),out,manifest_path=manifest,max_cost_rmb=20,workers=4)
    assert report["overall"]["accepted_trajectories"]==2
    assert report["overall"]["total_attempts"]==8
    assert len(calls)==8
    assert not (out/"pending.json").exists()
    # Re-running with workers=4 does zero extra work
    assert s.sample_sft_trajectories(None,labels,ids,lambda _:object(),out,manifest_path=manifest,max_cost_rmb=20,workers=4)==report
    assert len(calls)==8
