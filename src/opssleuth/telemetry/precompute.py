"""Reduce each scrubbed recording to minute buckets without consulting any labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from drain3.drain import Drain
import pandas as pd

from opssleuth.schemas import TimeWindow

if TYPE_CHECKING:
    from opssleuth.data.rcaeval_loader import RawCaseTelemetry


@dataclass
class PrecomputedCase:
    case_id: str
    system: str
    retention_window: TimeWindow
    services: list[str]
    topology_edges: list[tuple[str, str]]
    metric_buckets: pd.DataFrame
    log_templates: pd.DataFrame | None
    trace_edges: pd.DataFrame | None


def _minutes(frame):
    return frame.assign(minute=(frame["ts"] // 60) * 60)


def _aggregate_metrics(metrics):
    # Nulls are unobserved, not zero; don't fill them into bucket statistics.
    long = metrics.melt(id_vars=["ts", "service"], var_name="metric", value_name="value")
    long = _minutes(long.dropna(subset=["ts", "service", "value"]))
    grouped = long.groupby(["minute", "service", "metric"], observed=True)
    table = grouped.agg(count=("value", "count"), mean=("value", "mean"),
                        max=("value", "max"), std=("value", "std"),
                        min_ts=("ts", "min"), max_ts=("ts", "max"))
    table["std"] = table["std"].fillna(0.)  # singleton sample
    table["p95"] = grouped["value"].quantile(.95)
    return table.reset_index()


def _aggregate_logs(logs):
    if logs is None or logs.empty:
        return None
    rows = []
    valid = logs.dropna(subset=["ts", "service", "level", "message"])
    for key, frame in _minutes(valid).groupby(["minute", "service", "level"], observed=True):
        drain = Drain()
        samples = {}
        for ts, message in frame.sort_values("ts", kind="stable")[["ts", "message"]].itertuples(
                index=False, name=None):
            cluster, _ = drain.add_log_message(message)
            first = samples.setdefault(cluster.cluster_id, [message, ts, ts])
            first[2] = ts
        # Templates may generalize while ingesting. Emit the final cluster once, with its count.
        for cluster in drain.clusters:
            sample, earliest, latest = samples[cluster.cluster_id]
            rows.append((*key, cluster.cluster_id, cluster.get_template(), cluster.size,
                         sample, earliest, latest))
    return pd.DataFrame(rows, columns=["minute", "service", "level", "template_id", "template",
                                       "count", "sample", "min_ts", "max_ts"]) if rows else None


def _aggregate_traces(traces):
    if traces is None or traces.empty:
        return None
    valid = traces.dropna(subset=["ts", "caller", "callee"])
    valid = valid.loc[valid["caller"].ne(valid["callee"])]
    if valid.empty:
        return None
    grouped = _minutes(valid).groupby(["minute", "caller", "callee"], observed=True)
    table = grouped.agg(count=("ts", "size"), error_count=("error", "sum"),
                        known_status_count=("error", "count"), min_ts=("ts", "min"),
                        max_ts=("ts", "max"))
    table["p95_ms"] = grouped["duration_ms"].quantile(.95)
    return table.reset_index()


def precompute_case(scrubbed: RawCaseTelemetry) -> PrecomputedCase:
    """Each summary carries inclusive observed min/max seconds, not padded minute bounds.

    The tool layer uses these bounds for midpoint selection or overlap fallback.
    The hard case boundary remains half-open and independent of bucket alignment.
    """
    metrics = _aggregate_metrics(scrubbed.metrics)
    logs = _aggregate_logs(scrubbed.logs)
    traces = _aggregate_traces(scrubbed.traces)
    tables = [t for t in (metrics, logs, traces) if t is not None and not t.empty]
    if not tables:
        raise ValueError("case contains no observed telemetry")
    window = TimeWindow(start_ts=int(min(t.min_ts.min() for t in tables)),
                        end_ts=int(max(t.max_ts.max() for t in tables)) + 1)
    services = sorted({s for t in tables for col in ("service", "caller", "callee")
                       if col in t for s in t[col].unique()})
    edges = [] if traces is None else sorted(set(zip(traces.caller, traces.callee)))
    return PrecomputedCase(scrubbed.case_id, scrubbed.system, window, services, edges,
                           metrics, logs, traces)
