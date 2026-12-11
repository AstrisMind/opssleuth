"""Sample grounded SFT demonstrations from verified train cache records only."""
import argparse
import hashlib
import json
from math import isfinite
import os
from pathlib import Path

from opssleuth.agents.llm_client import OpenAICompatChatClient, ScriptedChatClient
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.mock_policy import mock_turn
from opssleuth.telemetry.cache_io import read_subset
from opssleuth.training.sft_sampling import sample_sft_trajectories


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3/sft-sampling"))
    p.add_argument("--mock", action="store_true")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--limit-cases", type=int)
    p.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--price-per-1m-prompt-rmb", type=float)
    p.add_argument("--price-per-1m-completion-rmb", type=float)
    p.add_argument("--target-per-case", type=int, default=2)
    p.add_argument("--max-attempts-per-case", type=int, default=6)
    p.add_argument("--max-total-accepted", type=int, default=600)
    p.add_argument("--seed-base", type=int, default=100)
    p.add_argument("--max-cost-rmb", type=float, default=80.)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.limit_cases is not None and a.limit_cases < 1:
        p.error("limit must be positive")
    if a.workers < 1:
        p.error("workers must be positive")
    if a.mock:
        def factory(seed):
            return ScriptedChatClient(mock_turn)
    else:
        prices = a.price_per_1m_prompt_rmb, a.price_per_1m_completion_rmb
        if (not a.base_url or not os.getenv(a.api_key_env) or any(v is None or not isfinite(v) or v<0 for v in prices)
                or not isfinite(a.temperature) or a.temperature < 0):
            p.error("live sampling requires endpoint, credentials, valid temperature and explicit RMB prices")
        def factory(seed):
            return OpenAICompatChatClient(a.base_url, os.environ[a.api_key_env], a.model, *prices,
                                          temperature=a.temperature, seed=seed)
    m = load_and_verify_manifest(a.manifest)
    ids = sorted(m.splits["train"])[:a.limit_cases]
    store, labels = read_subset(a.cache_dir, ids)
    index = json.loads((a.cache_dir/"cache_index.json").read_bytes())["cases"]
    digest = hashlib.sha256(json.dumps({c:index[c] for c in ids}, sort_keys=True).encode()).hexdigest()
    report = sample_sft_trajectories(store, labels, ids, factory, a.out_dir, a.target_per_case,
        a.max_attempts_per_case, a.max_total_accepted, a.seed_base, a.max_cost_rmb, a.resume,
        {"limit_cases":a.limit_cases, "cache_digest":digest}, manifest_path=a.manifest, workers=a.workers)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
