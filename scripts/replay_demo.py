"""Replay stored episodes without installing the project. Never invokes tools or models."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def preview(value,limit=160):
    text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
    return "".join(c if c.isprintable() else " " for c in text)[:limit]


def read(path):
    rows={}
    with path.open(encoding="utf-8") as stream:
        for n,line in enumerate(stream,1):
            r=json.loads(line)
            key=r["case_id"],r["seed"]
            if key in rows:
                raise ValueError(f"duplicate case/seed at line {n}")
            rows[key]=r
    if not rows or len({r["experiment_id"] for r in rows.values()})!=1:
        raise ValueError("expected a single nonempty experiment")
    return rows


def select(rows,a):
    candidates=[r for (_,s),r in rows.items() if a.seed is None or s==a.seed]
    if a.case_id is not None:
        candidates=[r for r in candidates if r["case_id"]==a.case_id]
    else:
        hit=int(a.auto_positive_flip)
        candidates=[r for r in candidates if r["ac1"]==hit and r["metadata"].get("baseline_ac1")==1-hit]
    if not candidates:
        raise ValueError("no matching case/seed or observed flip")
    return min(candidates,key=lambda r:(not r["metadata"].get("baseline_upstream_error",False) if a.auto_positive_flip else False,
        -(r["tool_call_count"]>2) if not a.case_id else 0,r["case_id"],r["seed"]))


def replies(r):
    result={}
    def remember(evidence):
        for e in evidence:
            if isinstance(e,dict) and "tool_call_id" in e and "result" in e:
                result[e["tool_call_id"]]=e["result"]
    meta=r["metadata"]
    remember(meta.get("lead_probes",[]))
    for history in [r["messages"],*meta.get("specialist_messages",{}).values()]:
        for m in history:
            if m.get("role") not in {"user","tool"} or not isinstance(m.get("content"),str):
                continue
            try:
                value=json.loads(m["content"])
            except ValueError:
                value=m["content"]
            if m["role"]=="tool" and "tool_call_id" in m:
                result[m["tool_call_id"]]=value
            elif isinstance(value,dict):
                remember(value.get("evidence",[]))
    return result


def timeline(r):
    meta=r["metadata"]
    hit=meta.get("baseline_ac1")
    base=("HIT" if hit else "MISS") if hit in (0,1) else "not recorded"
    print(f"{r['experiment_id']} case={r['case_id']} seed={r['seed']} system={r['system']} dataset={r['dataset']} group={r['fault_group']}")
    print(f"#0a: {meta.get('baseline_pred','not recorded')} [{base}]")
    observations=replies(r)
    for n,c in enumerate(r["tool_calls"],1):
        cid=c["tool_call_id"]
        print(f"  {n:02d}. {cid} {c['tool_name']}({preview(c['args'])}) [{c['status']}]")
        print("      "+preview(observations.get(cid,"observation not recorded")))
    report=r["report"] or {}
    cause=report.get("root_cause",{})
    print(f"Report: {r['status']}; predicted={r['predicted_service']}, truth={r['true_service']}, "
          f"fault_type={cause.get('fault_type')}, confidence={cause.get('confidence')}")
    for ref in report.get("evidence_refs",[]):
        print(f"  evidence {ref['tool_call_id']} {ref['service']}/{ref['signal']}: {preview(ref['observation'])}")
    breakdown={"total":r["reward"],"service_hit":bool(r["ac1"]),"fault_hit":r["fault_type_hit"],
               **meta.get("score_breakdown",{})}
    print("ScoreBreakdown: "+" ".join(f"{k}={breakdown.get(k,'not recorded')}" for k in
        ("total","format_ok","service_hit","fault_hit","evidence_valid","brier_bonus","efficiency_penalty")))
    print(f"Verdict: AC@1={r['ac1']} AC@3={r['ac3']} {r['failure_category']}; "
          f"tokens={r['prompt_tokens']+r['completion_tokens']} cost_rmb={r['cost_rmb']:g} latency_ms={r['latency_ms']:g}")


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def check_identity(config,r,path,side):
    key=f"{side}_fingerprint"
    if key in config:
        cfg=json.loads((path.parent/"run_config.json").read_bytes())
        params=cfg["parameters"]
        client=cfg["clients"][str(r["seed"])]
        identity=digest([cfg["experiment_id"],digest({k:v for k,v in client.items() if k!="seed"}),
                         params.get("checkpoint_id"),params["source_sha256"]])
        if (identity!=config[key] or r["metadata"].get("run_fingerprint")!=digest(cfg)
                or config.get("manifest_sha256")!=params["manifest_sha256"]):
            raise ValueError(f"frozen router does not match the {side}-model trajectory")


def route(config,r,path):
    check_identity(config,r,path,"small")
    # Import only the stdlib-only decision rule, including under python -I -S.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
    from opssleuth.eval.routing_rule import should_escalate
    escalate,reason=should_escalate(SimpleNamespace(**r),config["policy"],config["tau"])
    return f"ESCALATED: {reason}" if escalate else "RETAINED"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonl",type=Path,required=True)
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--case-id")
    choice.add_argument("--auto-positive-flip",action="store_true")
    choice.add_argument("--auto-negative-flip",action="store_true")
    p.add_argument("--seed",type=int)
    p.add_argument("--compare-jsonl",type=Path)
    p.add_argument("--router-config",type=Path)
    p.add_argument("--no-color",action="store_true",help="plain text (also the default)")
    a=p.parse_args()
    try:
        r=select(read(a.jsonl),a)
        config=json.loads(a.router_config.read_bytes()) if a.router_config else None
        decision=route(config,r,a.jsonl) if config is not None else None
        timeline(r)
        if decision:
            print("Router:",decision)
        if a.compare_jsonl:
            others=read(a.compare_jsonl)
            other=others.get((r["case_id"],r["seed"]))
            if other is None:
                matches=[row for (cid,_),row in others.items() if cid==r["case_id"]]
                if len(matches)!=1:
                    raise ValueError("no unambiguous comparison episode")
                other=matches[0]
            if any(r[k]!=other[k] for k in ("true_service","fault_group","dataset","system")):
                raise ValueError("comparison ground truth mismatch")
            if config is not None:
                check_identity(config,other,a.compare_jsonl,"big")
            print("\nComparison:")
            timeline(other)
            if decision:
                routed=other if decision.startswith("ESCALATED") else r
                print(f"Routed prediction: {routed['predicted_service']} AC@1={routed['ac1']}")
    except (ValueError,KeyError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
