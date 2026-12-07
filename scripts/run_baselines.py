"""Evaluate the two frozen metric baselines; dev is the default and no predictions are tuned."""
import argparse
import json
from pathlib import Path

from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.baselines import run_anomaly_top1_baseline, run_baro_style_baseline
from opssleuth.eval.stats import is_cascade_upstream_error
from opssleuth.telemetry.cache_io import read_subset
from opssleuth.telemetry.windows import default_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/manifest.json"))
    parser.add_argument("--split", choices=("dev", "test_id", "test_cross_system"), default="dev")
    parser.add_argument("--allow-sealed-test", action="store_true")
    args = parser.parse_args()
    if args.split != "dev" and not args.allow_sealed_test:
        parser.error("sealed test evaluation requires --allow-sealed-test")
    manifest = load_and_verify_manifest(args.manifest)
    ids = manifest.splits[args.split]
    if not ids:
        parser.error("requested split is empty")
    store, labels = read_subset(args.cache_dir, ids)
    methods = {"#0a": run_anomaly_top1_baseline, "#0b": run_baro_style_baseline}
    results = {ds: {name: dict(n=0, hits=0, upstream_errors=0) for name in methods}
               for ds in ("RE2", "RE3")}
    for cid in ids:
        pc = store.get_case(cid)
        windows = default_windows(pc.retention_window)
        for name, predict in methods.items():
            pred = predict(store, cid, *windows)
            # Join the label only after predicting. None counts as a miss.
            gt = labels[cid]
            row = results[gt.dataset][name]
            row["n"] += 1
            row["hits"] += pred == gt.root_cause_service
            row["upstream_errors"] += is_cascade_upstream_error(pred, gt.root_cause_service, pc.topology_edges)
    for per_dataset in results.values():
        for row in per_dataset.values():
            n = row["n"]
            row["ac1"] = row["hits"] / n if n else None
            row["cascade_upstream_error_rate"] = row["upstream_errors"] / n if n else None
    print(json.dumps({"split": args.split, "manifest_sha256": manifest.sha256,
                      "denominator": "all selected cases per dataset", "results": results}, indent=2))


if __name__ == "__main__":
    main()
