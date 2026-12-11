import json
import subprocess
import sys
import pytest
from test_replay_and_observability import record
from opssleuth.eval.router import evaluate_router_pair, select_and_freeze_router, should_escalate


def rows():
    s,b=[],[]
    for i in range(8):
        small=record("db" if i<4 else "ui")
        small.report["root_cause"]["confidence"]=.9 if i<4 else .4
        s.append(small.model_copy(update=dict(case_id=str(i),cost_rmb=1.,latency_ms=10.)))
        b.append(record("ui" if i<4 else "db").model_copy(update=dict(case_id=str(i),cost_rmb=4.,latency_ms=30.)))
    return s,b


def test_decision_accounting_and_matched_baseline(tmp_path):
    s,b=rows()
    for status,reason in [("invalid_report_format","invalid_format"),("insufficient_evidence","abstention")]:
        assert should_escalate(s[0].model_copy(update={"status":status}),"failure_or_abstention",.5)==(True,reason)
    r=evaluate_router_pair(s,b,"confidence_and_failure",.5)
    assert (r["router_ac1"],r["retained_error_rate"],r["small_wrong_big_right"],r["small_right_big_wrong"])==(1,0,4,0)
    assert r["total_cost_rmb"]==24 and r["mean_cost_rmb"]==3
    assert (r["latency_p50_ms"],r["latency_p95_ms"])==(25,40)
    assert r["beats_random"] and r["resume_claim_allowed"]
    frozen=select_and_freeze_router(s,b,tmp_path,split="dev",manifest_path=dev_manifest(tmp_path,[r.case_id for r in s]))
    assert frozen==json.loads((tmp_path/"router_config.json").read_text()) and frozen["policy"]=="confidence_and_failure"
    for small in s:
        small.report["root_cause"]["confidence"]=.5
    assert not evaluate_router_pair(s,b,"confidence_and_failure",.6)["resume_claim_allowed"]


def test_pairing_and_split_guards(tmp_path):
    s,b=rows()
    three=[r.model_copy(update=dict(seed=i)) for r in s for i in (1,2,3)]
    assert evaluate_router_pair(three,b,"confidence_and_failure",.5)["n_episodes"]==24
    with pytest.raises(ValueError):
        evaluate_router_pair(s,b[:-1],"confidence_and_failure",.5)
    with pytest.raises(ValueError,match="dev"):
        select_and_freeze_router(s,b,tmp_path,split="test_id")
    proc=subprocess.run([sys.executable,"scripts/eval_router.py","--fit-dev","--split","test_cross_system",
                         "--small-jsonl","missing","--big-jsonl","missing","--out-dir",str(tmp_path)],capture_output=True,text=True)
    assert proc.returncode and "dev" in proc.stderr


def dev_manifest(tmp_path,ids):
    from opssleuth.data.splits import _digest,save_split_manifest
    from opssleuth.schemas import SplitManifest
    splits=dict(train=[],dev=ids,test_id=[],test_cross_system=[])
    m=SplitManifest(seed=0,sealed=True,split_kind_id="held_out_run",splits=splits,
                    sha256=_digest(0,"held_out_run",splits))
    path=tmp_path/"manifest.json"
    save_split_manifest(m,path)
    return path


def test_freeze_rejects_rows_mislabeled_as_dev(tmp_path):
    small,big=rows()
    with pytest.raises(ValueError,match="dev coverage"):
        select_and_freeze_router(small,big,tmp_path,split="dev")
