"""Build two separate artifacts: runtime telemetry and scorer-only ground truth."""
import argparse
from pathlib import Path

from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.data.rcaeval_loader import iter_cases
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.store import PrecomputedCaseStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/cache"))
    args = parser.parse_args()
    cases, labels = {}, []
    for raw, gt in iter_cases(args.raw_dir, ("RE2", "RE3")):
        if gt.case_id in cases:
            raise ValueError("duplicate case ID")
        scrubbed, _ = audit_and_scrub_case(raw, gt)
        cases[gt.case_id] = precompute_case(scrubbed)
        labels.append(gt)
    if not cases:
        raise ValueError("no RE2/RE3 cases found")
    PrecomputedCaseStore(cases).save(args.out_dir / "telemetry_store.pkl")
    with (args.out_dir / "ground_truth.jsonl").open("w", encoding="utf-8") as out:
        for gt in labels:
            out.write(gt.model_dump_json() + "\n")
    print(f"Precomputed {len(cases)} cases in {args.out_dir}")


if __name__ == "__main__":
    main()
