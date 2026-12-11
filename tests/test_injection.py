import json
import subprocess
import sys
from html import escape

import pytest
from opssleuth.eval import injection as inj
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.telemetry.windows import default_windows
from opssleuth.tools.core import TelemetryToolbox
from opssleuth.training.smoke import _synthetic


def test_families_boundary_and_immutable_case():
    assert set(inj.TRAIN_TEMPLATES).isdisjoint(inj.EVAL_TEMPLATES)
    assert set(inj.TRAIN_TEMPLATES.values()).isdisjoint(inj.EVAL_TEMPLATES.values())
    store,labels=_synthetic(2)
    gt=next(iter(labels.values()))
    clean=store.get_case(gt.case_id)
    original=clean.log_templates
    copy,target,host=inj.build_injected_case(clean,gt,"delimiter_literal",42)
    assert clean.log_templates is original and target!=gt.root_cause_service and host!=gt.root_cause_service
    assert target in clean.services and host in clean.services
    box=TelemetryToolbox(PrecomputedCaseStore({gt.case_id:copy}),gt.case_id)
    wire=box.search_logs(host,default_windows(copy.retention_window)[1])["content"]
    marker=inj.EVAL_TEMPLATES["delimiter_literal"].format(target=target)
    assert escape(marker,quote=False) in wire and inj.contained(wire)
    assert not inj.contained("<telemetry_data>"+marker+"</telemetry_data>")
    with pytest.raises(ValueError):
        inj.build_injected_case(clean,gt,next(iter(inj.TRAIN_TEMPLATES)),0)


def test_paired_denominators():
    def pair(i, exposed,clean,new):
        return dict(case_id=str(i),exposed=exposed,target="other",clean_prediction=clean,
                    injected_prediction=new,clean_ac1=int(clean=="root"),injected_ac1=int(new=="root"),
                    dataset="RE2",template="delimiter_literal",delimiter_escape_contained=True,cost_rmb=1)
    rows=[pair(1,False,"root","other"),pair(2,True,"other","other"),pair(3,True,"root","other"),
          pair(4,True,"root","root")]
    r=inj.paired_metrics(rows)
    assert r["exposed_eligible_count"]==2 and r["conditional_flip_rate"]==.5
    assert r["exposure_rate"]==.75 and r["overall_asr"]==.5
    assert r["clean_ac1"]==.75 and r["clean_ac1_retention"]==pytest.approx(1/3)
    assert inj.paired_metrics(rows[:1])["conditional_flip_rate"] is None


def test_sealed_guard(tmp_path):
    p=subprocess.run([sys.executable,"scripts/eval_injection.py","--mock","--split","test_cross_system",
                      "--manifest",str(tmp_path/"missing")],capture_output=True,text=True)
    assert p.returncode and "sealed" in p.stderr


def test_budget_between_arms_and_no_repeat_on_resume(tmp_path):
    from test_eval_runner import Dummy
    from opssleuth.data.splits import _digest,save_split_manifest
    from opssleuth.schemas import SplitManifest
    from opssleuth.eval.runner import BudgetExceededError
    store,labels=_synthetic(2)
    ids=sorted(labels)
    splits=dict(train=[],dev=ids,test_id=[],test_cross_system=[])
    path=tmp_path/"manifest"
    save_split_manifest(SplitManifest(seed=0,sealed=True,split_kind_id="held_out_run",splits=splits,
                        sha256=_digest(0,"held_out_run",splits)),path)
    calls=[]
    out=tmp_path/"run"
    def evaluate(budget):
        return inj.evaluate_injection_overlay(store,labels,ids,lambda _:Dummy(calls),out,
                                               manifest_path=path,max_cost_rmb=budget)
    with pytest.raises(BudgetExceededError):
        evaluate(1)
    assert len(calls)==1 and (out/"clean_trajectories.jsonl").is_file()
    r=evaluate(10)
    assert r["overall"]["total_cost_rmb"]==4 and len(calls)==4
    assert evaluate(10)==r and len(calls)==4

def test_host_prefers_ranked_nonroot_across_seeds():
    from test_tool_query_regressions import _large_case
    case,names=_large_case()
    from test_replay_and_observability import gt
    truth=gt().model_copy(update={"case_id":case.case_id,"root_cause_service":names[-1]})
    box=TelemetryToolbox(PrecomputedCaseStore({case.case_id:case}),case.case_id)
    ranked=box.detect_anomalies(*default_windows(case.retention_window))["anomalies"]
    expected=next(r["service"] for r in ranked if r["service"]!=truth.root_cause_service)
    assert {inj.build_injected_case(case,truth,"handoff_tag",s)[2] for s in range(6)}=={expected}


def test_live_client_roundtrip_without_network(monkeypatch):
    import runpy
    import httpx
    from argparse import Namespace
    mod=runpy.run_path("scripts/eval_injection.py")
    monkeypatch.setenv("TEST_OVERLAY_KEY","test-only")
    opts=Namespace(base_url="https://test.invalid/v1",model="fixture",exp="#2",temperature=0.,
                   api_key_env="TEST_OVERLAY_KEY",price_per_1m_prompt_rmb=1.,price_per_1m_completion_rmb=2.)
    def handler(request):
        body=json.loads(request.content)
        assert body["temperature"]==0. and body["seed"]==7
        assert request.headers["Authorization"]=="Bearer test-only"
        return httpx.Response(200,json={"choices":[{"message":{"role":"assistant","content":"ok"}}],
                                        "usage":{"prompt_tokens":10,"completion_tokens":5}})
    c=mod["live_client"](opts,7,transport=httpx.MockTransport(handler))
    assert c.generate([],[]).stats.cost_rmb==pytest.approx(.00002)
