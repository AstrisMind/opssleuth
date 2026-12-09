"""Evaluate one dev baseline. Offline mock results exercise the pipeline and are not model scores."""
import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path

from opssleuth.agents.llm_client import OpenAICompatChatClient, ScriptedChatClient
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.mock_policy import mock_turn
from opssleuth.eval.runner import BudgetExceededError, UnknownSpendError, evaluate_experiment
from opssleuth.observability.langfuse_tracer import LangfuseTracer
from opssleuth.telemetry.cache_io import read_subset


def _source_identity():
    """Bind resumes to the actual evaluated source tree, including uncommitted changes."""
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in [Path(__file__).resolve(), *sorted((root / "src/opssleuth").rglob("*.py"))]:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, choices=("#1", "#2", "#3", "#4", "#5", "#6"))
    parser.add_argument("--checkpoint-id", help="immutable evaluated checkpoint identifier")
    parser.add_argument("--split", choices=("dev", "test_id", "test_cross_system"), default="dev")
    parser.add_argument("--allow-sealed-test", action="store_true")
    parser.add_argument("--mock", action="store_true", help="deterministic offline script, zero API charges")
    parser.add_argument("--out-dir", type=Path, help="dedicated run directory; defaults to runs/phase2/<split>/<mode>/N")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seeds", nargs="+", help="integers separated by spaces or commas")
    parser.add_argument("--max-cost-rmb", type=float, default=30,
                        help="stop before the next episode at this cumulative spend (one episode may exceed it)")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--model", help="default: Qwen/Qwen3-1.7B for #4/#5/#6, Qwen/Qwen3.5-35B-A3B otherwise")
    parser.add_argument("--price-per-1m-prompt-rmb", type=float)
    parser.add_argument("--price-per-1m-completion-rmb", type=float)
    parser.add_argument("--temperature", type=float, help="#1: 0; #2-4: 0.7 by default")
    parser.add_argument("--langfuse", action="store_true", help="export live episodes using configured Langfuse credentials")
    args = parser.parse_args()
    if args.split != "dev" and not args.allow_sealed_test:
        parser.error("sealed test evaluation requires --allow-sealed-test")
    try:
        seeds = (tuple(int(v) for item in args.seeds for v in item.split(",")) if args.seeds else
                 (0,) if args.mock or args.exp == "#1" else (0, 1, 2))
    except ValueError:
        parser.error("--seeds requires integer values")
    if len(set(seeds)) != len(seeds) or not isfinite(args.max_cost_rmb) or args.max_cost_rmb < 0:
        parser.error("duplicate seed or invalid cost limit")

    if args.mock:
        factory = lambda seed: ScriptedChatClient(mock_turn)
        tracer = None
    else:
        if not args.base_url:
            parser.error("live evaluation requires --base-url or OPENAI_BASE_URL")
        prices = args.price_per_1m_prompt_rmb, args.price_per_1m_completion_rmb
        if any(p is None or not isfinite(p) or p < 0 for p in prices):
            parser.error("set both RMB token prices explicitly (use 0 for confirmed free local inference)")
        temperature = args.temperature if args.temperature is not None else (0 if args.exp == "#1" else 0.7)
        if not isfinite(temperature) or temperature < 0 or (args.exp == "#1" and temperature != 0):
            parser.error("invalid temperature; #1 requires temperature 0")
        key = os.environ.get(args.api_key_env)
        if not key:
            parser.error(f"missing API key environment variable: {args.api_key_env}")
        model = args.model or ("Qwen/Qwen3-1.7B" if args.exp in ("#4", "#5", "#6") else "Qwen/Qwen3.5-35B-A3B")
        def factory(seed):
            return OpenAICompatChatClient(args.base_url, key, model, *prices, temperature=temperature, seed=seed)
        tracer = LangfuseTracer() if args.langfuse else None

    try:
        manifest = load_and_verify_manifest(args.manifest)
        ids = manifest.splits[args.split]
        if not ids:
            parser.error("requested split is empty")
        store, labels = read_subset(args.cache_dir, ids)
        index = json.loads((args.cache_dir / "cache_index.json").read_bytes())["cases"]
        digests = {cid: {k: ref[2] for k, ref in index[cid].items()} for cid in ids}
        provenance = {"split": args.split, "manifest_sha256": manifest.sha256, "source_sha256": _source_identity(),
                      "selected_cache_sha256": sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()}
        if args.checkpoint_id is not None:
            provenance["checkpoint_id"] = args.checkpoint_id
        phase = "phase3" if args.exp in ("#5", "#6") else "phase2"
        mode = "mock" if args.mock else "live"
        out = args.out_dir or Path("runs") / phase / args.split / mode / args.exp[1:]
        summary = evaluate_experiment(args.exp, store, labels, ids, factory, out, seeds, args.max_cost_rmb,
                                      args.resume, tracer, run_config=provenance)
    except (ValueError, OSError, BudgetExceededError, UnknownSpendError) as exc:
        parser.error(str(exc))
    print(json.dumps({"summary": str(out / "summary.json"), "experiment_id": args.exp, "split": args.split,
                      "mode": mode, **summary["overall"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
