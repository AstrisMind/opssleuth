"""Export a standalone BF16 model and its train/serve chat template."""
import argparse
from pathlib import Path
from opssleuth.training.sft_train import merge_lora_adapter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--trl-templates-dir", type=Path)
    a = p.parse_args()
    print(merge_lora_adapter(a.base_model,a.adapter_dir,a.out_dir,a.trl_templates_dir))


if __name__ == "__main__":
    main()
