"""Case-weighted statistics with fault-group (not individual-case) resampling."""
from collections import defaultdict
from math import isfinite
import numpy as np


def cluster_bootstrap_ci(records: list[dict], metric_key: str, cluster_key: str = "fault_group",
                         n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    if not records or n_boot < 1:
        raise ValueError("nonempty records and positive n_boot required")
    grouped = defaultdict(list)
    for row in records:
        value = float(row[metric_key])
        if not isfinite(value):
            raise ValueError("non-finite bootstrap metric")
        grouped[row[cluster_key]].append(value)
    ordered = [grouped[key] for key in sorted(grouped)]
    sums = np.array([sum(items) for items in ordered])
    sizes = np.array([len(items) for items in ordered])
    rng = np.random.default_rng(seed)
    # Keep groups intact, including their unequal numbers of cases.
    chosen = rng.integers(len(ordered), size=(n_boot, len(ordered)))
    means = sums[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)
    lo, hi = np.quantile(means, (.025, .975))
    return float(sums.sum()/sizes.sum()), float(lo), float(hi)


def paired_cluster_bootstrap_diff(records_a: list[dict], records_b: list[dict], metric_key: str,
                                  cluster_key: str = "fault_group", n_boot: int = 2000,
                                  seed: int = 42) -> dict:
    """Estimate B minus A on matched cases; count exact binary wrong/right flips."""
    a, b = ({r["case_id"]: r for r in rows} for rows in (records_a, records_b))
    if len(a) != len(records_a) or len(b) != len(records_b) or a.keys() != b.keys():
        raise ValueError("expected identical, unique case IDs")
    diffs, gained, lost = [], 0, 0
    for cid in sorted(a):
        if a[cid][cluster_key] != b[cid][cluster_key]:
            raise ValueError("paired case changed fault group")
        old, new = float(a[cid][metric_key]), float(b[cid][metric_key])
        diffs.append({"group": a[cid][cluster_key], "diff": new - old})
        gained += old == 0 and new == 1
        lost += old == 1 and new == 0
    mean, lo, hi = cluster_bootstrap_ci(diffs, "diff", "group", n_boot, seed)
    return dict(diff_mean=mean, ci_low=lo, ci_high=hi, wrong_to_right=gained, right_to_wrong=lost)


def is_cascade_upstream_error(pred_service: str | None, true_service: str,
                              topology_edges: list[tuple[str, str]]) -> bool:
    if pred_service is None or pred_service == true_service:
        return False
    children = defaultdict(set)
    for caller, callee in topology_edges:
        children[caller].add(callee)
    stack, seen = [pred_service], {pred_service}
    while stack:
        current = stack.pop()
        if true_service in children[current]:
            return True
        for child in children[current] - seen:
            stack.append(child)
            seen.add(child)
    return False
