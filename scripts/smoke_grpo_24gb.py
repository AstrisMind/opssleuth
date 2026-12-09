"""Verify ten CPU rollouts, or explicitly run a single LoRA GRPO update on a 24 GB GPU."""
import argparse
from importlib.metadata import distribution
import json
from pathlib import Path

from opssleuth.training.smoke import dry_run


def tokenizer_for(args):
    from transformers import AutoTokenizer

    source = str(args.tokenizer_dir) if args.tokenizer_dir else args.model
    tok = AutoTokenizer.from_pretrained(source, local_files_only=args.dry_run or bool(args.tokenizer_dir),
                                       trust_remote_code=False)
    # Share TRL's matching prefix-preserving Qwen3 template between inference and training.
    # Only its formatting is selected here; thinking is always disabled natively at render time.
    if args.template_dir:
        directory = args.template_dir
    else:
        directory = Path(distribution("trl").locate_file("trl/chat_templates"))
    for name in ("qwen3", "qwen3_v2"):
        original = (directory / f"{name}.jinja").read_text(encoding="utf-8")
        stable = (directory / f"{name}_training.jinja").read_text(encoding="utf-8")
        if tok.chat_template.strip() in {original.strip(), stable.strip()}:
            tok.chat_template = stable
            return tok
    raise ValueError("Qwen3 template not recognized by the locked TRL registry")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--gpu", action="store_true")
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    p.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/smoke_24gb"))
    p.add_argument("--synthetic", action="store_true", help="use CPU fixtures even if a train cache exists")
    p.add_argument("--tokenizer-dir", type=Path, help="local Qwen3 tokenizer for an offline parity check")
    p.add_argument("--template-dir", type=Path, help="template registry extracted from the locked TRL wheel")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--cases", type=int, choices=range(10, 21), default=10, help="distinct real cases for GPU")
    p.add_argument("--num-generations", type=int, default=4, choices=range(2, 9),
                   help="sampled completions per training case during GPU smoke")
    p.add_argument("--allow-any-24gb-gpu", action="store_true",
                   help="accept a single BF16 GPU with 22 to 25.5 GiB in place of an RTX 4090")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-liger", action="store_true")
    p.add_argument("--loss-type", default="dr_grpo", choices=["dr_grpo"])
    p.add_argument("--hourly-rmb", type=float, default=4.0, help="rental rate for GPU cost projection")
    p.add_argument("--weekly-rollouts", type=int, default=1000, help="assumed weekly rollout volume")
    args = p.parse_args()
    if args.gpu and args.synthetic:
        p.error("--gpu requires real training cases")
    if args.hourly_rmb <= 0 or args.weekly_rollouts <= 0:
        p.error("GPU budget assumptions must be positive")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        report = dry_run(args, tokenizer_for(args) if args.tokenizer_dir else None)
    else:
        from opssleuth.training.gpu_smoke import run_gpu
        report = run_gpu(args, tokenizer_for(args))
    encoded = json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    (args.out_dir / "smoke_report.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    print("SMOKE_DRY_RUN_OK" if args.dry_run else "SMOKE_GPU_OK")


if __name__ == "__main__":
    main()
