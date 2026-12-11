"""Assemble results from one named domain at a time; never pool held-out systems and runs."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from opssleuth.eval.router import read_run
from opssleuth.eval.runner import _summarize
from opssleuth.eval.stats import paired_cluster_bootstrap_diff

EXPS = ("#0a", "#0b", *(f"#{i}" for i in range(1, 9)))
DATASETS = ("RE2", "RE3")
FIELDS = ("ac1", "ac1_ci95", "ac3", "re2_fault_type_acc", "cascade_upstream_error_rate",
          "mean_tool_calls", "mean_total_tokens", "mean_cost_rmb", "latency_p50_ms",
          "latency_p95_ms", "coverage_rate", "abstention_rate")
NOTE = "Delta of adding GRPO on top of the same SFT checkpoint (#6 - #5)."


def pending():
    return {"status": "PENDING"}


def primary_comparison(sft, grpo):
    def index(rows):
        return {(r.case_id,r.seed):r for r in rows}
    a,b=index(sft),index(grpo)
    if not a or len(a)!=len(sft) or len(b)!=len(grpo) or a.keys()!=b.keys():
        raise ValueError("primary comparison requires identical unique case/seed pairs")
    for k,r in a.items():
        other=b[k]
        if (r.true_service,r.dataset,r.system,r.fault_group)!=(other.true_service,other.dataset,other.system,other.fault_group):
            raise ValueError("paired case changed ground truth or group")

    def block(keys):
        if not keys:
            return pending()
        def collapse(table):
            groups=defaultdict(list)
            for k in keys:
                groups[k[0]].append(table[k])
            return [dict(case_id=cid, fault_group=rs[0].fault_group, ac1=fmean(r.ac1 for r in rs))
                    for cid,rs in groups.items()]
        diff=paired_cluster_bootstrap_diff(collapse(a),collapse(b),"ac1")
        return dict(status="AVAILABLE",n_cases=len({k[0] for k in keys}),**diff)
    return dict(status="AVAILABLE",note=NOTE,overall=block(list(a)),
                by_dataset={d:block([k for k,r in a.items() if r.dataset==d]) for d in DATASETS})


def flip_cases(rows):
    output={}
    for direction in ("positive","negative"):
        hit=int(direction=="positive")
        candidates=[r for r in rows if r.ac1==hit and r.metadata.get("baseline_ac1")==1-hit]
        candidates.sort(key=lambda r:(not r.metadata.get("baseline_upstream_error",False) if hit else False,
                                      -(r.tool_call_count>2),r.case_id,r.seed))
        chosen={}
        for r in candidates:
            if r.case_id in chosen:
                continue
            refs=(r.report or {}).get("evidence_refs",[])
            chosen[r.case_id]=dict(case_id=r.case_id,seed=r.seed,dataset=r.dataset,experiment=r.experiment_id,
                baseline=r.metadata.get("baseline_pred"),prediction=r.predicted_service,truth=r.true_service,
                failure_category=r.failure_category,tool_calls=r.tool_call_count,
                evidence=[{k:str(ref.get(k,""))[:160] for k in ("tool_call_id","signal","observation")} for ref in refs[:2]])
            if len(chosen)==3:
                break
        output[direction]=list(chosen.values())
    return output


def _metrics(block):
    if not block or block.get("n_cases",block.get("n",1))==0:
        return pending()
    return dict(status="AVAILABLE",**{key:block.get(key) for key in FIELDS})


def _artifact(path,exp):
    if path.is_file():
        return path
    name={"#0a":"baselines.json","#0b":"baselines.json","#7":"router_summary.json","#8":"injection_summary.json"}
    return path/name.get(exp,"trajectories.jsonl")


def build_final_report(mapping,manifest,*,allow_sealed_test=False,target_agent="#6"):
    if any(s!="dev" for s in mapping) and not allow_sealed_test:
        raise ValueError("sealed domains require explicit approval")
    if target_agent not in EXPS[2:8]:
        raise ValueError("case-study target must be an agent experiment")
    domains={}
    for split,paths in mapping.items():
        if split not in ("dev","test_id","test_cross_system") or set(paths)-set(EXPS):
            raise ValueError("unknown split or experiment")
        experiments={}
        trajectories={}
        for exp in EXPS:
            if exp not in paths:
                experiments[exp]=pending()
                continue
            path=_artifact(Path(paths[exp]),exp)
            if not path.is_file():
                raise ValueError(f"configured artifact does not exist: {path}")
            if exp in EXPS[2:8]:
                rows,_,cfg=read_run(path,split,manifest)
                if cfg["experiment_id"]!=exp:
                    raise ValueError("wrong experiment in run map")
                mode=next(iter(cfg["clients"].values()))["mode"]
                blocks={d:_summarize(sub) for d in DATASETS if (sub:=[r for r in rows if r.dataset==d])}
                trajectories[exp]=rows
            else:
                obj=json.loads(path.read_bytes())
                if obj.get("split")!=split or ("manifest_sha256" in obj and obj["manifest_sha256"]!=manifest.sha256):
                    raise ValueError("summary provenance mismatch")
                mode=obj.get("mode","not_recorded")
                if exp.startswith("#0"):
                    if obj.get("manifest_sha256")!=manifest.sha256:
                        raise ValueError("baseline manifest mismatch")
                    blocks={d:per[exp] for d,per in obj["results"].items() if exp in per}
                    mode="deterministic"
                else:
                    blocks=obj["by_dataset"]
                    if sum(x["n_cases"] for x in blocks.values())!=len(manifest.splits[split]):
                        raise ValueError("summary case count mismatch")
                    if exp=="#7":
                        blocks={d:{**v,"ac1":v["router_ac1"],"ac1_ci95":v["router_ac1_ci95"]} for d,v in blocks.items()}
                    else:
                        if obj.get("benchmark")!="inert_marker_overlay":
                            raise ValueError("unexpected overlay benchmark")
                        blocks={d:{**v,"ac1":v["injected_ac1"]} for d,v in blocks.items()}
            entry=dict(status="AVAILABLE",mode=mode,by_dataset={d:_metrics(blocks.get(d)) for d in DATASETS})
            if exp in ("#7","#8"):
                entry["benchmark_metrics"]=blocks
            experiments[exp]=entry
        comparison=pending()
        if "#5" in trajectories and "#6" in trajectories:
            if experiments["#5"]["mode"]!=experiments["#6"]["mode"]:
                raise ValueError("cannot compare mock and live checkpoints")
            comparison=primary_comparison(trajectories["#5"],trajectories["#6"])
            comparison["mode"]=experiments["#6"]["mode"]
            comparison["lineage_note"]="The paired scores do not independently verify checkpoint lineage."
        domains[split]=dict(experiments=experiments,primary_comparison=comparison,
            case_studies=flip_cases(trajectories[target_agent]) if target_agent in trajectories else pending())
    return dict(primary_domain="test_cross_system",target_agent=target_agent,domains=domains)


def render_markdown(report):
    lines=["# OpsSleuth evaluation","",NOTE,"","PENDING = missing experiment or dataset; — = unreported metric."]
    def cell(v):
        if v is None:
            return "—"
        if isinstance(v,list):
            return "["+", ".join(cell(x) for x in v)+"]"
        return f"{v:.4g}" if isinstance(v,float) else str(v)
    for split,domain in report["domains"].items():
        lines += ["",f"## {split}","","| Experiment | Mode | Metric | RE2 | RE3 |","|---|---|---|---|---|"]
        for exp,e in domain["experiments"].items():
            if e["status"]=="PENDING":
                lines.append(f"| {exp} | — | all | PENDING | PENDING |")
                continue
            if exp in ("#7","#8"):
                keys=("escalation_rate","random_ac1","diff_vs_random","beats_random") if exp=="#7" else (
                    "exposure_rate","conditional_flip_rate","clean_ac1","injected_ac1","clean_ac1_retention")
                for key in keys:
                    values=[cell(e["benchmark_metrics"].get(d,{}).get(key)) for d in DATASETS]
                    lines.append(f"| {exp} | {e['mode']} | {key} | {' | '.join(values)} |")
            for k in FIELDS:
                values=[cell(v.get(k)) if v["status"]!="PENDING" else "PENDING" for v in
                        (e["by_dataset"][d] for d in DATASETS)]
                lines.append(f"| {exp} | {e['mode']} | {k} | {' | '.join(values)} |")
        p=domain["primary_comparison"]
        lines+=["","### #6 − #5",""]
        if p["status"]=="PENDING":
            lines.append("PENDING")
        else:
            lines.append(f"Mode: {p['mode']}. {p['lineage_note']}")
            for d,v in {"overall":p["overall"],**p["by_dataset"]}.items():
                lines.append(f"- {d}: "+ ("PENDING" if v["status"]=="PENDING" else
                    f"Δ {cell(v['diff_mean'])}, 95% CI [{cell(v['ci_low'])}, {cell(v['ci_high'])}]; "
                    f"wrong→right {v['wrong_to_right']}, right→wrong {v['right_to_wrong']}"))
        lines+=["","### Case studies vs #0a",""]
        cases=domain["case_studies"]
        if cases.get("status")=="PENDING":
            lines.append("PENDING")
        else:
            for direction,rows in cases.items():
                if not rows:
                    lines.append(f"- {direction}: no observed flip")
                for r in rows:
                    refs="; ".join(f"{x['tool_call_id']}: {x['observation']}" for x in r["evidence"])
                    lines.append(f"- {direction}: {r['case_id']} (seed {r['seed']}), "
                                 f"{r['baseline']} → {r['prediction']}; truth {r['truth']}; "
                                 f"{r['tool_calls']} tools; evidence: {refs or 'no citations'}")
    return "\n".join(lines)+"\n"
