"""Stream separate, indexed artifacts for runtime telemetry and scorer-only ground truth."""
import argparse
from pathlib import Path

from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.data.rcaeval_loader import iter_cases
from opssleuth.telemetry.cache_io import write_indexed_cache
from opssleuth.telemetry.precompute import precompute_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    count = 0

    def records():
        nonlocal count
        for raw, gt in iter_cases(args.raw_dir, ("RE2", "RE3")):
            scrubbed, _ = audit_and_scrub_case(raw, gt)
            yield precompute_case(scrubbed), gt
            count += 1

    write_indexed_cache(records(), args.out_dir)
    print(f"Precomputed {count} cases in {args.out_dir}")


if __name__ == "__main__":
    main()
