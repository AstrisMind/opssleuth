import json
import subprocess
import sys
from test_replay_and_observability import record


def test_demo_pure_stdlib_replay_flips_and_route(tmp_path):
    rows=[]
    for cid,hit,baseline in [("a",1,0),("b",0,1)]:
        r=record("db" if hit else "ui")
        assert r.metadata["score_breakdown"]["total"]==r.reward
        rows.append(r.model_copy(update=dict(case_id=cid,metadata={**r.metadata,"baseline_ac1":baseline,
                    "baseline_pred":"ui" if hit else "db"})).model_dump())
    primary=tmp_path/"rows.jsonl"
    primary.write_text("".join(json.dumps(r)+"\n" for r in rows))
    config=tmp_path/"router.json"
    config.write_text(json.dumps(dict(policy="confidence_and_failure",tau=.9)))
    def cli(*args):
        return subprocess.run([sys.executable,"-I","-S","scripts/replay_demo.py","--jsonl",str(primary),
             "--no-color",*args],text=True,capture_output=True)
    direct=cli("--case-id","a")
    assert direct.returncode==0 and "AC@1=1" in direct.stdout and "brier_bonus=" in direct.stdout
    for opt,cid in [("--auto-positive-flip","a"),("--auto-negative-flip","b")]:
        out=cli(opt,"--router-config",str(config),"--compare-jsonl",str(primary))
        assert out.returncode==0 and f"case={cid}" in out.stdout
        assert "ESCALATED: low_confidence" in out.stdout and "Comparison" in out.stdout and "\x1b" not in out.stdout
    assert cli("--case-id","missing").returncode!=0

    config.write_text(json.dumps(dict(policy="confidence_and_failure",tau=.9,big_fingerprint="different")))
    mismatch=cli("--case-id","a","--router-config",str(config),"--compare-jsonl",str(primary))
    assert mismatch.returncode!=0 and "Routed prediction:" not in mismatch.stdout