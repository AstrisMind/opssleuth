"""Validate SFT loss masks offline (default), or explicitly start LoRA training."""
import argparse
import json
from pathlib import Path
from opssleuth.training.sft_train import run_sft


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    p.add_argument("--split", choices=["train"], default="train")
    p.add_argument("--accepted-jsonl", type=Path, default=Path("runs/phase3/sft-sampling/accepted.jsonl"))
    p.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3/sft"))
    p.add_argument("--synthetic-tokenizer", action="store_true")
    p.add_argument("--allow-any-24gb-gpu", action="store_true")
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--trl-templates-dir", type=Path)
    p.add_argument("--merge-out-dir", type=Path)
    p.add_argument("--max-wall-minutes", type=float, default=120.)
    print(json.dumps(run_sft(p.parse_args()), indent=2))


if __name__ == "__main__":
    main()
