import json
from dataclasses import replace
import pytest

from opssleuth.training import grpo_filter as gf
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.splits import build_split_manifest, save_split_manifest
from test_sft_sampling import episode


@pytest.fixture
def corpus(tmp_path, synthetic_rcaeval_dir):
    _, labels = load_rcaeval_cases(synthetic_rcaeval_dir)
    m = build_split_manifest(labels)
    path = tmp_path/"manifest.json"
    save_split_manifest(m,path)
    return m,path,{g.case_id:g for g in labels}


def test_group_boundaries_partial_resume_and_budget(corpus,tmp_path,monkeypatch):
    m,path,labels=corpus
    ids=sorted(m.splits["train"])[:5]
    hits=dict(zip(ids,[0,1,6,7,8],strict=True))
    calls=[]
    def rollout(store,cid,seed):
        calls.append((cid,seed))
        r=episode(labels[cid])
        return r if seed < hits[cid] else replace(r,report=None)
    monkeypatch.setattr(gf,"run_single_agent_episode",rollout)
    out=tmp_path/"run"
    def run(**kw):
        return gf.filter_grpo_cases(None,labels,ids,lambda s:s,out,manifest_path=path,seed=0,**kw)
    with pytest.raises(gf.BudgetExceededError):
        run(max_cost_rmb=3)
    assert len(calls)==3
    report=run()
    assert report["selected_case_ids"]==ids[1:3]
    assert report["dropped_too_easy_ids"]==ids[3:]
    assert report["dropped_too_hard_ids"]==ids[:1]
    assert report["summary"]["zero_variance_ratio"]==.4
    assert run()==report and len(set(calls))==len(calls)==40
    assert len((out/"rollouts.jsonl").read_text().splitlines())==40
    with pytest.raises(ValueError,match="config"):
        run(checkpoint_id="changed")
    with pytest.raises(ValueError,match="train"):
        gf.filter_grpo_cases(None,labels,m.splits["dev"],lambda _:None,out,manifest_path=path)


def test_empty_selection_and_uncertain_spend(corpus,tmp_path,monkeypatch):
    m,path,labels=corpus
    ids=m.splits["train"][:1]
    def run(out,**kw):
        return gf.filter_grpo_cases(None,labels,ids,lambda _:object(),tmp_path/out,manifest_path=path,**kw)
    monkeypatch.setattr(gf,"run_single_agent_episode",lambda st,cid,c:episode(labels[cid]))
    with pytest.raises(ValueError,match="zero cases passed"):
        run("empty")
    assert not run("empty",allow_empty=True)["selected_case_ids"]
    def timeout(*args):
        raise TimeoutError()
    monkeypatch.setattr(gf,"run_single_agent_episode",timeout)
    for _ in range(2):
        with pytest.raises(gf.UnknownSpendError):
            run("uncertain")
