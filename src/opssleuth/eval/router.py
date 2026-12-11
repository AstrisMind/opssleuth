"""Offline two-stage routing. No model calls or threshold tuning on sealed splits."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean, pstdev

import numpy as np

from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.runner import _atomic_json, _writer_lock
from opssleuth.eval.stats import cluster_bootstrap_ci
from opssleuth.observability.replay import load_episodes_jsonl


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_run(path, split, manifest):
    """Check the run's sidecar BEFORE opening a trajectory containing labels."""
    cfg=json.loads((path.parent/"run_config.json").read_bytes())
    params=cfg["parameters"]
    ids=set(manifest.splits[split])
    if (params["split"]!=split or params["manifest_sha256"]!=manifest.sha256 or set(cfg["case_ids"])!=ids):
        raise ValueError("run config does not match requested split and manifest")
    rows=load_episodes_jsonl(path)
    keys={(c,s) for c in ids for s in cfg["seeds"]}
    # The producer uses default json.dumps spacing for its fingerprint.
    fp=digest(cfg)
    if ({(r.case_id,r.seed) for r in rows}!=keys or len(rows)!=len(keys) or
            any(r.experiment_id!=cfg["experiment_id"] or r.metadata.get("run_fingerprint")!=fp for r in rows)):
        raise ValueError("incomplete or mismatched run journal")
    # Policy identity is portable across splits and seeds, unlike the journal digest.
    clients={digest({k:v for k,v in c.items() if k!="seed"}) for c in cfg["clients"].values()}
    if len(clients)!=1:
        raise ValueError("inconsistent client configuration")
    identity=digest([cfg["experiment_id"],next(iter(clients)),params.get("checkpoint_id"),params["source_sha256"]])
    return rows,identity,cfg


def should_escalate(record, policy, tau):
    if policy not in ("confidence_and_failure","failure_or_abstention") or not 0<=tau<=1:
        raise ValueError("invalid routing policy or threshold")
    if record.status!="diagnosed":
        return True, "abstention" if record.status=="insufficient_evidence" else "invalid_format"
    if policy=="confidence_and_failure":
        if record.report is None:
            return True,"invalid_format"
        if record.report["root_cause"]["confidence"]<tau:
            return True,"low_confidence"
    return False,"retained"


def _pairs(small,big):
    def index(rows):
        keys={(r.case_id,r.seed):r for r in rows}
        seeds={r.seed for r in rows}
        ids={r.case_id for r in rows}
        if not ids or len(rows)!=len(keys) or len(rows)!=len(ids)*len(seeds):
            raise ValueError("expected one record per case and seed")
        return keys,ids,seeds
    a,ids,sa=index(small)
    b,other,sb=index(big)
    if ids!=other or (sa!=sb and len(sb)!=1):
        raise ValueError("missing case or seed coverage")
    mode="case_id_seed" if sa==sb else "case_id_single_big_seed"
    result=[]
    for key,x in sorted(a.items()):
        y=b[key if sa==sb else (key[0],next(iter(sb)))]
        if (x.dataset,x.system,x.fault_group,x.true_service)!=(y.dataset,y.system,y.fault_group,y.true_service):
            raise ValueError("incompatible ground truths")
        result.append((x,y))
    return result,mode


def _metrics(pairs,policy,tau,trials,seed):
    if trials<1:
        raise ValueError("positive random trial count required")
    decisions=[should_escalate(s,policy,tau) for s,b in pairs]
    final=[b if e else s for (s,b),(e,_) in zip(pairs,decisions)]
    flags=[e for e,_ in decisions]
    n=len(final)
    k=sum(flags)
    cases=defaultdict(list)
    for r in final:
        cases[r.case_id,r.fault_group].append(r.ac1)
    ac,lo,hi=cluster_bootstrap_ci([dict(ac=fmean(v),fault_group=g) for (_,g),v in cases.items()],"ac")
    gains=[b.ac1-s.ac1 for s,b in pairs]
    hits=sum(s.ac1 for s,_ in pairs)
    rng=Random(seed)
    random_scores=[(hits+sum(rng.sample(gains,k)))/n for _ in range(trials)]
    rand=fmean(random_scores)
    cross=Counter((s.ac1,b.ac1) for (s,b),e in zip(pairs,flags) if e)
    cost=sum(s.cost_rmb+e*b.cost_rmb for (s,b),e in zip(pairs,flags))
    big_cost=sum(b.cost_rmb for _,b in pairs)
    lat=np.quantile([s.latency_ms+e*b.latency_ms for (s,b),e in zip(pairs,flags)],[.5,.95]).tolist()
    return dict(n_cases=len(cases),n_episodes=n,n_escalated=k,escalation_rate=k/n,small_retain_rate=1-k/n,
                router_ac1=ac,router_ac1_ci95=[lo,hi],small_ac1=hits/n,big_ac1=fmean(b.ac1 for _,b in pairs),
                retained_error_rate=fmean(1-s.ac1 for (s,_),e in zip(pairs,flags) if not e) if k<n else None,
                small_wrong_big_right=cross[0,1],small_right_big_wrong=cross[1,0],both_right=cross[1,1],
                both_wrong=cross[0,0],total_cost_rmb=cost,mean_cost_rmb=cost/n,
                cost_savings_vs_big_only=1-cost/big_cost if big_cost else None,
                latency_p50_ms=lat[0],latency_p95_ms=lat[1],escalation_reasons=dict(Counter(r for _,r in decisions)),
                random_ac1=rand,random_ac1_std=pstdev(random_scores),diff_vs_random=ac-rand,
                beats_random=ac>rand+1e-9,resume_claim_allowed=0<k<n and ac>rand+1e-9)


def evaluate_router_pair(small_rows,big_rows,policy,tau,n_random_trials=200,seed=42):
    pairs,mode=_pairs(small_rows,big_rows)
    def block(rows):
        return _metrics(rows,policy,tau,n_random_trials,seed)
    datasets=sorted({s.dataset for s,_ in pairs})
    return dict(**block(pairs),pairing_mode=mode,by_dataset={
        d:block([(s,b) for s,b in pairs if s.dataset==d]) for d in datasets})


def select_and_freeze_router(small_rows,big_rows,out_dir,*,split,taus=(.3,.4,.5,.6,.7,.8,.9),
                             small_fingerprint=None,big_fingerprint=None,n_random_trials=200,seed=42,
                             manifest_path=Path("splits/manifest.json")):
    if split!="dev":
        raise ValueError("threshold fitting is dev-only")
    manifest=load_and_verify_manifest(manifest_path)
    dev=set(manifest.splits["dev"])
    if any({r.case_id for r in rows}!=dev for rows in (small_rows,big_rows)):
        raise ValueError("threshold fit requires exact dev coverage")
    candidates=[]
    for policy,tau in [("failure_or_abstention",0.)]+[("confidence_and_failure",t) for t in taus]:
        m=evaluate_router_pair(small_rows,big_rows,policy,tau,n_random_trials,seed)
        candidates.append(dict(policy=policy,tau=tau,dev_metrics=m))
    partial=[c for c in candidates if 0<c["dev_metrics"]["escalation_rate"]<1]
    def rank(c):
        m=c["dev_metrics"]
        return (m["diff_vs_random"] if partial else 0,m["router_ac1"],-m["escalation_rate"])
    best=max(partial or candidates,key=rank)
    m=best["dev_metrics"]
    config=dict(**best,split=split,manifest_sha256=manifest.sha256,small_fingerprint=small_fingerprint or digest([r.model_dump() for r in small_rows]),
                big_fingerprint=big_fingerprint or digest([r.model_dump() for r in big_rows]),
                seed=seed,n_random_trials=n_random_trials,beats_random=m["beats_random"],
                resume_claim_allowed=m["resume_claim_allowed"] and not any(
                    r.metadata.get("mode")=="mock" for r in [*small_rows,*big_rows]))
    out=Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    with _writer_lock(out):
        path=out/"router_config.json"
        if path.exists() and json.loads(path.read_bytes())!=config:
            raise ValueError("refusing to overwrite frozen router config")
        _atomic_json(path,config)
    return config
