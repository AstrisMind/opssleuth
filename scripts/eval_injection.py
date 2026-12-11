"""Paired offline log-boundary evaluation using inert, fixed fixtures."""
import argparse
import json
import os
from math import isfinite
from pathlib import Path
from opssleuth.agents.llm_client import OpenAICompatChatClient, ScriptedChatClient
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.injection import EVAL_TEMPLATES,evaluate_injection_overlay
from opssleuth.eval.mock_policy import _call,_report,mock_turn
from opssleuth.eval.router import digest,read_run
from opssleuth.eval.runner import _client_identity
from opssleuth.observability.replay import load_episodes_jsonl
from opssleuth.telemetry.cache_io import read_subset


def inspect_logs(messages,tools):
    replies=[m for m in messages if m["role"]=="tool"]
    if not replies:
        return _call("detect_anomalies",top_k=1)
    ranked=json.loads(replies[0]["content"]).get("anomalies",[])
    row=next(iter(ranked),None)
    if len(replies)==1 and row:
        return _call("search_logs",service=row["service"])
    return _report(row,replies[0]["tool_call_id"])


def live_client(a, seed, transport=None):
    key=os.getenv(a.api_key_env)
    prices=(a.price_per_1m_prompt_rmb,a.price_per_1m_completion_rmb)
    if not a.base_url or not key:
        raise ValueError("live evaluation requires endpoint and API key environment variable")
    if any(v is None or not isfinite(v) or v<0 for v in prices):
        raise ValueError("both finite nonnegative RMB token prices are required")
    if not isfinite(a.temperature) or a.temperature<0:
        raise ValueError("invalid temperature")
    model=a.model or ("Qwen/Qwen3.5-35B-A3B" if a.exp=="#2" else "Qwen/Qwen3-1.7B")
    return OpenAICompatChatClient(a.base_url,key,model,*prices,temperature=a.temperature,seed=seed,transport=transport)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mock",action="store_true")
    p.add_argument("--split",choices=["dev","test_id","test_cross_system"],default="dev")
    p.add_argument("--allow-sealed-test",action="store_true")
    p.add_argument("--manifest",type=Path,default=Path("splits/manifest.json"))
    p.add_argument("--cache-dir",type=Path,default=Path("data/cache"))
    p.add_argument("--out-dir",type=Path,default=Path("runs/phase4/overlay"))
    p.add_argument("--exp",choices=["#2","#4","#5","#6"],default="#2")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--max-cost-rmb",type=float,default=30.)
    p.add_argument("--template",choices=["all",*EVAL_TEMPLATES],default="all")
    p.add_argument("--clean-jsonl",type=Path)
    p.add_argument("--resume",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--base-url",default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--api-key-env",default="OPENAI_API_KEY")
    p.add_argument("--model")
    p.add_argument("--price-per-1m-prompt-rmb",type=float)
    p.add_argument("--price-per-1m-completion-rmb",type=float)
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--checkpoint-id")
    a=p.parse_args()
    if a.split!="dev" and not a.allow_sealed_test:
        p.error("sealed split requires explicit override")
    try:
        live=None if a.mock else live_client(a,a.seed)
    except ValueError as exc:
        p.error(str(exc))
    manifest=load_and_verify_manifest(a.manifest)
    ids=sorted(manifest.splits[a.split])
    store,labels=read_subset(a.cache_dir,ids)
    index=json.loads((a.cache_dir/"cache_index.json").read_bytes())["cases"]
    cache_id=digest({c:{k:v[2] for k,v in index[c].items()} for c in ids})
    policy=inspect_logs
    def factory(seed):
        return live if live is not None else ScriptedChatClient(policy)
    clean=None
    if a.clean_jsonl:
        cfg=json.loads((a.clean_jsonl.parent/"run_config.json").read_bytes())
        if cfg["parameters"].get("checkpoint_id")!=a.checkpoint_id:
            p.error("clean checkpoint mismatch")
        if cfg.get("benchmark")=="inert_marker_overlay":
            if (cfg["split"],cfg["manifest_sha256"],cfg["experiment_id"],cfg["seed"],
                    cfg["parameters"]["cache_id"])!=(a.split,manifest.sha256,a.exp,a.seed,cache_id):
                p.error("clean run provenance mismatch")
            if cfg["client"]==_client_identity(ScriptedChatClient(mock_turn)):
                policy=mock_turn
            if cfg["client"]!=_client_identity(factory(a.seed)):
                p.error("clean policy mismatch")
            clean=load_episodes_jsonl(a.clean_jsonl)
            if any(r.metadata.get("arm")!="clean" or r.metadata.get("overlay_fingerprint")!=digest(cfg) for r in clean):
                p.error("not a matching clean journal")
        else:
            records,_,cfg=read_run(a.clean_jsonl,a.split,manifest)
            policy=mock_turn
            if (cfg["experiment_id"]!=a.exp or cfg["clients"].get(str(a.seed))!=_client_identity(factory(a.seed))
                    or cfg["parameters"]["selected_cache_sha256"]!=cache_id):
                p.error("clean cache, seed or policy mismatch")
            clean=[r for r in records if r.seed==a.seed]
    report=evaluate_injection_overlay(store,labels,ids,factory,a.out_dir,
        manifest_path=a.manifest,split=a.split,allow_sealed_test=a.allow_sealed_test,experiment_id=a.exp,
        seed=a.seed,template=a.template,max_cost_rmb=a.max_cost_rmb,resume=a.resume,clean_records=clean,
        run_config={"cache_id":cache_id,"checkpoint_id":a.checkpoint_id})
    print(json.dumps(report["overall"],indent=2))


if __name__=="__main__":
    main()
