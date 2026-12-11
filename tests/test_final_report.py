import json
import pytest
from test_replay_and_observability import record
from opssleuth.eval.final_report import build_final_report, primary_comparison, flip_cases, render_markdown


def sample(cid,seed,hit,baseline,ds="RE2"):
    r=record("db" if hit else "ui",seed)
    return r.model_copy(update=dict(case_id=cid,dataset=ds,fault_group=cid,metadata={
        "baseline_ac1":baseline,"baseline_pred":"db" if baseline else "ui","baseline_upstream_error":not baseline}))


def test_primary_averages_seeds_before_cluster_bootstrap():
    s=[sample("a",0,0,0),sample("a",1,1,0),sample("b",0,1,1,"RE3"),sample("b",1,1,1,"RE3")]
    g=[sample("a",0,1,0),sample("a",1,1,0),sample("b",0,0,1,"RE3"),sample("b",1,0,1,"RE3")]
    p=primary_comparison(s,g)
    assert p["overall"]["diff_mean"]==-.25
    assert p["by_dataset"]["RE2"]["ci_low"]==.5
    assert p["by_dataset"]["RE3"]["right_to_wrong"]==1
    cases=flip_cases(g)
    assert cases["positive"][0]["case_id"]=="a" and cases["negative"][0]["case_id"]=="b"
    with pytest.raises(ValueError):
        primary_comparison(s,g[:-1])


def test_sealed_domains_never_pooled_and_missing_stays_pending(tmp_path):
    from types import SimpleNamespace
    manifest=SimpleNamespace(splits={"test_cross_system":["x"],"test_id":["y"]},sha256="fixture")
    mapping={}
    for split,ds,hit in [("test_cross_system","RE2",1),("test_id","RE3",0)]:
        path=tmp_path/(split+".json")
        path.write_text(json.dumps(dict(split=split,manifest_sha256="fixture",results={
            ds:{"#0a":{"n":1,"ac1":hit,"cascade_upstream_error_rate":0}}})))
        mapping[split]={"#0a":path}
    with pytest.raises(ValueError,match="sealed"):
        build_final_report(mapping,manifest)
    r=build_final_report(mapping,manifest,allow_sealed_test=True)
    assert set(r["domains"])==set(mapping) and "overall" not in r
    for split in mapping:
        d=r["domains"][split]
        assert d["experiments"]["#6"]=={"status":"PENDING"}
        assert d["primary_comparison"]=={"status":"PENDING"}
    md=render_markdown(r)
    assert "RE2" in md and "RE3" in md and "PENDING" in md and all(k in md for k in mapping)
