"""Filter train cases with the served SFT checkpoint or a deterministic offline policy."""
import argparse
from hashlib import sha256
import json
import os
from math import isfinite
from pathlib import Path

from opssleuth.agents.llm_client import OpenAICompatChatClient, ScriptedChatClient
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.mock_policy import _call, _report
from opssleuth.telemetry.cache_io import read_subset
from opssleuth.training.grpo_filter import filter_grpo_cases


def mock_policy(seed):
    def turn(messages, tools):
        last=messages[-1]
        if last["role"]!="tool":
            return _call("detect_anomalies",top_k=3)
        rows=json.loads(last["content"]).get("anomalies",[])
        # Vary rank and occasionally abstain; never consult a label.
        i=seed%4
        return _report(rows[i] if i<len(rows) else None,last["tool_call_id"])
    return ScriptedChatClient(turn)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["train"],default="train")
    p.add_argument("--manifest",type=Path,default=Path("splits/manifest.json"))
    p.add_argument("--cache-dir",type=Path,default=Path("data/cache"))
    p.add_argument("--out-dir",type=Path,default=Path("runs/phase3/grpo-filter"))
    p.add_argument("--mock",action="store_true")
    p.add_argument("--allow-empty",action="store_true")
    p.add_argument("--resume",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--limit-cases",type=int)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--k-samples",type=int,default=8)
    p.add_argument("--min-hits",type=int,default=1)
    p.add_argument("--max-hits",type=int,default=6)
    p.add_argument("--max-cost-rmb",type=float,default=80)
    p.add_argument("--base-url",default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--api-key-env",default="OPENAI_API_KEY")
    p.add_argument("--model")
    p.add_argument("--checkpoint-id")
    p.add_argument("--temperature",type=float,default=.7)
    p.add_argument("--price-per-1m-prompt-rmb",type=float)
    p.add_argument("--price-per-1m-completion-rmb",type=float)
    a=p.parse_args()
    if a.limit_cases is not None and a.limit_cases<1:
        p.error("limit must be positive")
    checkpoint=a.checkpoint_id or ("mock-ranked-v1" if a.mock else None)
    if a.mock:
        factory=mock_policy
    else:
        prices=a.price_per_1m_prompt_rmb,a.price_per_1m_completion_rmb
        if (not (a.base_url and checkpoint and a.model and os.getenv(a.api_key_env)) or
                any(v is None or not isfinite(v) or v<0 for v in prices) or not isfinite(a.temperature) or a.temperature<0):
            p.error("live filter needs an explicit SFT model, checkpoint, endpoint, credentials and RMB prices")
        def factory(seed):
            return OpenAICompatChatClient(a.base_url,os.environ[a.api_key_env],a.model,*prices,
                                          temperature=a.temperature,seed=seed)
    m=load_and_verify_manifest(a.manifest)
    ids=sorted(m.splits["train"])[:a.limit_cases]
    store,labels=read_subset(a.cache_dir,ids)
    index=json.loads((a.cache_dir/"cache_index.json").read_bytes())["cases"]
    digest=sha256(json.dumps({cid:index[cid] for cid in ids},sort_keys=True).encode()).hexdigest()
    report=filter_grpo_cases(store,labels,ids,factory,a.out_dir,manifest_path=a.manifest,checkpoint_id=checkpoint,
        k_samples=a.k_samples,min_hits=a.min_hits,max_hits=a.max_hits,seed=a.seed,max_cost_rmb=a.max_cost_rmb,
        resume=a.resume,allow_empty=a.allow_empty,run_config={"cache_digest":digest,"limit_cases":a.limit_cases})
    print(json.dumps({k:v for k,v in report["summary"].items() if not k.startswith("by_")},indent=2))


if __name__=="__main__":
    main()
