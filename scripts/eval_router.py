"""Fit the router on dev or replay a frozen policy on one named split."""
import argparse
import json
from pathlib import Path
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.router import read_run,select_and_freeze_router,evaluate_router_pair
from opssleuth.eval.runner import _atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit-dev",action="store_true")
    mode.add_argument("--eval",action="store_true")
    p.add_argument("--split",choices=["dev","test_id","test_cross_system"],default="dev")
    p.add_argument("--allow-sealed-test",action="store_true")
    p.add_argument("--manifest",type=Path,default=Path("splits/manifest.json"))
    p.add_argument("--small-jsonl",type=Path,required=True)
    p.add_argument("--big-jsonl",type=Path,required=True)
    p.add_argument("--router-config",type=Path)
    p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args()
    if a.fit_dev and a.split!="dev":
        p.error("fit is dev-only")
    if a.split!="dev" and not a.allow_sealed_test:
        p.error("sealed split requires explicit override")
    if a.eval and not a.router_config:
        p.error("--eval requires --router-config")
    manifest=load_and_verify_manifest(a.manifest)
    s,sf,_=read_run(a.small_jsonl,a.split,manifest)
    b,bf,_=read_run(a.big_jsonl,a.split,manifest)
    if a.fit_dev:
        r=select_and_freeze_router(s,b,a.out_dir,split=a.split,small_fingerprint=sf,big_fingerprint=bf,manifest_path=a.manifest)
    else:
        c=json.loads(a.router_config.read_bytes())
        if c["manifest_sha256"]!=manifest.sha256:
            p.error("frozen manifest mismatch")
        if (c["split"],c["small_fingerprint"],c["big_fingerprint"])!=("dev",sf,bf):
            p.error("frozen policy identity mismatch")
        r=evaluate_router_pair(s,b,c["policy"],c["tau"],c["n_random_trials"],c["seed"])
        r.update(split=a.split,policy=c["policy"],tau=c["tau"],resume_claim_allowed=c["resume_claim_allowed"] and r["resume_claim_allowed"])
        a.out_dir.mkdir(exist_ok=True,parents=True)
        _atomic_json(a.out_dir/"router_summary.json",r)
    print(json.dumps({k:r[k] for k in ("policy","tau","beats_random","resume_claim_allowed")}))


if __name__=="__main__":
    main()
