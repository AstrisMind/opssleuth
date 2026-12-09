"""Exercise offline rollouts by default. Train GRPO only with --gpu and a merged SFT model."""
import argparse
import json
from pathlib import Path
from opssleuth.training.grpo_train import run_grpo_train


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--gpu",action="store_true")
    p.add_argument("--manifest",type=Path,default=Path("splits/manifest.json"))
    p.add_argument("--split",choices=["train"],default="train")
    p.add_argument("--cache-dir",type=Path,default=Path("data/cache"))
    p.add_argument("--out-dir",type=Path,default=Path("runs/phase3/grpo"))
    p.add_argument("--selected-cases",type=Path)
    p.add_argument("--model",help="merged SFT model path or checkpoint")
    p.add_argument("--merge-out-dir",type=Path)
    p.add_argument("--trl-templates-dir",type=Path)
    p.add_argument("--synthetic-tokenizer",action="store_true")
    p.add_argument("--allow-any-24gb-gpu",action="store_true")
    p.add_argument("--num-generations",type=int,default=4)
    p.add_argument("--num-epochs",type=int,default=2)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--max-wall-minutes",type=float,default=120.)
    p.add_argument("--grad-accum",type=int)
    p.add_argument("--beta",type=float,default=0.)
    p.add_argument("--lr",type=float,default=5e-6)
    p.add_argument("--vllm-gpu-util",type=float,default=.4)
    p.add_argument("--save-steps",type=int,default=20)
    print(json.dumps(run_grpo_train(p.parse_args()),indent=2))


if __name__=="__main__":
    main()
