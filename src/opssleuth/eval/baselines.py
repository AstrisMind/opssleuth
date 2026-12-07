"""Read-only metric baselines. Neither method accepts labels or injection timestamps."""
from collections import defaultdict

import numpy as np

from opssleuth.schemas import TimeWindow
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.telemetry.windows import MetricBucketWindows
from opssleuth.tools.core import TelemetryToolbox


def run_anomaly_top1_baseline(store: PrecomputedCaseStore, case_id: str, base_w: TimeWindow,
                              targ_w: TimeWindow) -> str | None:
    ranked = TelemetryToolbox(store, case_id).detect_anomalies(base_w, targ_w, top_k=1)
    rows = ranked.get("anomalies", [])
    return rows[0]["service"] if rows else None


def _ks(a, b):
    """Two-sample Kolmogorov-Smirnov distance, accounting for ties in either sample."""
    a, b = np.sort(a), np.sort(b)
    support = np.union1d(a, b)
    gap = a.searchsorted(support, "right") / len(a) - b.searchsorted(support, "right") / len(b)
    return float(np.max(np.abs(gap)))


def run_baro_style_baseline(store: PrecomputedCaseStore, case_id: str, base_w: TimeWindow,
                            targ_w: TimeWindow) -> str | None:
    """BARO-style distributional baseline, not a reproduction of the published algorithm.

    Each minute selected by the shared tool window policy contributes one mean per metric. Score a service
    by the mean of its three strongest available KS distances, break ties by name.
    """
    for window in (base_w, targ_w):
        store.check_window(case_id, window)
    table = store.get_case(case_id).metric_buckets

    windows = MetricBucketWindows(table)

    def series(w):
        selected = table[windows.mask(w)]
        return {key: col.to_numpy(dtype=float) for key, col in
                selected.groupby(["service", "metric"], observed=True)["mean"]}

    base, target = series(base_w), series(targ_w)
    effects = defaultdict(list)
    for pair in base.keys() & target.keys():
        a, b = base[pair], target[pair]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if a.size and b.size:
            effects[pair[0]].append(_ks(a, b))
    if not effects:
        return None
    return min(effects, key=lambda s: (-np.mean(sorted(effects[s], reverse=True)[:3]), s))
