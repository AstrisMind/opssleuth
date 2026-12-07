"""Default comparison windows derived solely from the available recording."""
import numpy as np

from opssleuth.schemas import TimeWindow


def default_windows(retention: TimeWindow) -> tuple[TimeWindow, TimeWindow]:
    start, end = retention.start_ts, retention.end_ts
    if end - start < 2:
        raise ValueError("two nonempty comparison windows require at least two seconds")
    mid = start + (360 if end - start > 360 else (end - start) // 2)
    return TimeWindow(start_ts=start, end_ts=mid), TimeWindow(start_ts=mid, end_ts=end)


class MetricBucketWindows:
    """Consistent midpoint/overlap selection per (service, metric), for tools and baselines."""
    def __init__(self, table):
        pairs = list(zip(table.service, table.metric))
        self.names = sorted(set(pairs))
        self.ids = {pair: i for i, pair in enumerate(self.names)}
        self.series = np.array([self.ids[pair] for pair in pairs], dtype=np.intp)
        self.lo = table.min_ts.to_numpy(dtype=np.int64)
        self.hi = table.max_ts.to_numpy(dtype=np.int64)
        self.mid = self.lo + (self.hi - self.lo) // 2

    def mask(self, window):
        central = (self.mid >= window.start_ts) & (self.mid < window.end_ts)
        overlaps = (self.hi >= window.start_ts) & (self.lo < window.end_ts)
        # Fall back independently: a busy metric must not hide another metric's only observation.
        has_midpoint = np.zeros(len(self.names), dtype=bool)
        has_midpoint[self.series[central]] = True
        return central | (overlaps & ~has_midpoint[self.series])
