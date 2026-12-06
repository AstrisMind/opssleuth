"""Generate audit artifacts without loading the entire telemetry corpus into memory."""
import argparse
from pathlib import Path

import pandas as pd

from opssleuth.data.audit import run_audit_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = run_audit_suite(args.raw_dir, args.out_dir)
    df = pd.DataFrame([r.model_dump() for r in rows])
    by_system = df.groupby("system")
    print(by_system[["pre_fault_sec", "post_fault_sec"]].agg(["min", "median"]).to_string())
    print(by_system[["has_metrics", "has_logs", "has_traces"]].sum().assign(cases=by_system.size()).to_string())
    re3 = sorted({r.fault_group.rsplit("::", 1)[-1] for r in rows if r.dataset == "RE3"})
    print(f"fault_groups={df.fault_group.nunique()} RE3_fault_types={','.join(re3)} "
          f"injector_hits(case,pattern)={sum(len(r.injector_hits) for r in rows)}")


if __name__ == "__main__":
    main()
