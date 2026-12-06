"""Freeze reproducible splits from case metadata. No telemetry files are read."""
import argparse
from pathlib import Path

from opssleuth.data.rcaeval_loader import iter_case_paths
from opssleuth.data.splits import build_split_manifest, load_and_verify_manifest, save_split_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    labels = [gt for _, gt in iter_case_paths(args.raw_dir, ("RE2", "RE3"))]
    save_split_manifest(build_split_manifest(labels, seed=args.seed), args.out)
    sealed = load_and_verify_manifest(args.out)
    counts = " ".join(f"{part}={len(ids)}" for part, ids in sorted(sealed.splits.items()))
    print(f"{sealed.split_kind_id} {counts} sha256={sealed.sha256}")


if __name__ == "__main__":
    main()
