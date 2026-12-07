"""Query only the in-memory minute summaries for one case; no raw data or labels."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from itertools import islice
from math import isfinite
from typing import Literal

import numpy as np
from pydantic import ValidationError

from opssleuth.schemas import ReportPayload, TimeWindow
from opssleuth.telemetry.store import PrecomputedCaseStore, RetentionWindowError
from .truncation import TRUNCATED, enforce_token_budget, fits


def _number(value):
    return round(float(value), 6) if value is not None and isfinite(value) else None


def _overlaps(row, window):
    return row.max_ts >= window.start_ts and row.min_ts < window.end_ts


def _unavailable(reason):
    return {"status": "unavailable", "reason": reason}


class _MetricIndex:
    """Array reductions merge bucket counts, means and sample variances, without pandas in a call."""
    def __init__(self, table):
        pairs = list(zip(table.service, table.metric))
        self.names = sorted(set(pairs))
        self.ids = {pair: i for i, pair in enumerate(self.names)}
        self.series = np.array([self.ids[pair] for pair in pairs], dtype=np.intp)
        self.lo = table.min_ts.to_numpy(dtype=np.int64)
        self.hi = table.max_ts.to_numpy(dtype=np.int64)
        self.mid = self.lo + (self.hi - self.lo) // 2
        self.count = table["count"].to_numpy(dtype=np.float64)
        self.mean = table["mean"].to_numpy(dtype=np.float64)
        self.maximum = table["max"].to_numpy(dtype=np.float64)
        self.p95 = table.p95.to_numpy(dtype=np.float64)
        std = table["std"].to_numpy(dtype=np.float64)
        self.within_ss = (self.count - 1) * std**2

    def mask(self, window):
        central = (self.mid >= window.start_ts) & (self.mid < window.end_ts)
        overlaps = (self.hi >= window.start_ts) & (self.lo < window.end_ts)
        # Fall back independently: a busy metric must not hide another metric's only observation.
        has_midpoint = np.zeros(len(self.names), dtype=bool)
        has_midpoint[self.series[central]] = True
        return central | (overlaps & ~has_midpoint[self.series])

    def moments(self, window, *, variance=False):
        rows = self.mask(window)
        idx, weight, values = self.series[rows], self.count[rows], self.mean[rows]
        n = len(self.names)
        counts = np.bincount(idx, weights=weight, minlength=n)
        sums = np.bincount(idx, weights=weight * values, minlength=n)
        means = np.divide(sums, counts, out=np.full(n, np.nan), where=counts > 0)
        if not variance:
            return means
        ss = self.within_ss[rows] + weight * (values - means[idx])**2
        pooled = np.bincount(idx, weights=ss, minlength=n)
        std = np.sqrt(np.divide(pooled, counts - 1, out=np.zeros(n), where=counts > 1))
        return means, std

    def value(self, series, window, agg):
        rows = self.mask(window) & (self.series == series)
        if not rows.any():
            return None
        if agg == "max":
            return _number(self.maximum[rows].max())
        values = self.mean if agg == "mean" else self.p95
        return _number(np.average(values[rows], weights=self.count[rows]))


class TelemetryToolbox:
    def __init__(self, store: PrecomputedCaseStore, case_id: str, max_tokens: int = 350):
        # Even a truncated response must have room for a status and two complete log tags.
        if not 96 <= max_tokens <= 350:
            raise ValueError("max_tokens must be between 96 and 350")
        self.store, self.case_id, self.max_tokens = store, case_id, max_tokens
        self.case = store.get_case(case_id)
        self.metrics = _MetricIndex(self.case.metric_buckets)
        self.services = sorted(set(self.case.services))
        self.links = sorted(set(self.case.topology_edges))
        self.parents, self.children = defaultdict(set), defaultdict(set)
        for caller, callee in self.links:
            self.children[caller].add(callee)
            self.parents[callee].add(caller)
        self.logs = defaultdict(list)
        if self.case.log_templates is not None:
            for row in self.case.log_templates.itertuples(index=False):
                self.logs[row.service].append(row)
        self.edges = ([] if self.case.trace_edges is None else
                      list(self.case.trace_edges.itertuples(index=False)))

    def _outside(self, *windows):
        try:
            for window in windows:
                self.store.check_window(self.case_id, window)
        except RetentionWindowError:
            return {"status": "error", "code": "OUT_OF_RETENTION_WINDOW"}

    def _rows(self, key, rows):
        """Return a prefix of whole ranked rows with room for the truncation signal."""
        result = {"status": "ok", key: []}
        for row in rows:
            result[key].append(row)
            if not fits(result, self.max_tokens):
                result[key].pop()
                result["truncated"] = True
                while not fits(result, self.max_tokens):
                    result[key].pop()
                break
        return result

    def get_topology(self, service: str | None = None, offset: int = 0) -> dict:
        """Page through stable service records followed by edge records.

        A service query follows each direction separately for up to two hops.
        next_offset addresses this same filtered view, including isolated services.
        """
        if offset < 0:
            return {"status": "error", "code": "INVALID_OFFSET"}
        services, edges = self.services, self.links
        if service is not None:
            nodes = {service} if service in services else set()
            selected = set()
            for incoming, adjacency in ((True, self.parents), (False, self.children)):
                frontier = nodes & {service}
                for _ in range(2):
                    following = set()
                    for node in frontier:
                        for peer in adjacency.get(node, ()):
                            selected.add((peer, node) if incoming else (node, peer))
                            following.add(peer)
                    nodes.update(following)
                    frontier = following
            services, edges = sorted(nodes), sorted(selected)

        size = len(services) + len(edges)
        result = {"status": "ok", "services": [], "edges": [],
                  "total_services": len(services), "total_edges": len(edges)}
        for i in range(offset, size):
            if i < len(services):
                items, row = result["services"], services[i]
            else:
                caller, callee = edges[i-len(services)]
                items, row = result["edges"], {"caller": caller, "callee": callee}
            items.append(row)
            if i + 1 < size:
                result.update(truncated=True, next_offset=i + 1)
            else:
                result.pop("truncated", None)
                result.pop("next_offset", None)
            if not fits(result, self.max_tokens):
                items.pop()
                if i == offset:
                    # Even an otherwise empty page cannot carry this single identifier.
                    # Report it explicitly rather than silently skipping or looping forever.
                    return {"status": "error", "code": "TOPOLOGY_ITEM_EXCEEDS_BUDGET",
                            "next_offset": i + 1}
                result.update(truncated=True, next_offset=i)
                break
        return result

    def detect_anomalies(self, baseline_window: TimeWindow, target_window: TimeWindow,
                         scope: list[str] | None = None, top_k: int = 8) -> dict:
        if error := self._outside(baseline_window, target_window):
            return error
        idx = self.metrics
        if not idx.names:
            return _unavailable("metrics_not_collected")
        base, spread = idx.moments(baseline_window, variance=True)
        target = idx.moments(target_window)
        scores = (target - base) / (spread + 1e-6)
        valid = np.isfinite(scores)
        if scope is not None:
            scope_set = set(scope)
            valid &= np.array([s in scope_set for s, _ in idx.names])
        ids = np.flatnonzero(valid)
        # Descending absolute effect detects both increases and drops; keep the signed score.
        ranked = ids[np.argsort(-np.abs(scores[ids]), kind="stable")][:max(top_k, 0)]
        return self._rows("anomalies", (
            {"service": idx.names[i][0], "metric": idx.names[i][1], "score": _number(scores[i]),
             "base_val": _number(base[i]), "target_val": _number(target[i])} for i in ranked))

    def query_metrics(self, service: str, metric: str, baseline_window: TimeWindow,
                      target_window: TimeWindow, agg: Literal["mean", "p95", "max"] = "p95") -> dict:
        """Window mean/max are exact over included buckets; p95 is a count-weighted mean of minute p95s."""
        if error := self._outside(baseline_window, target_window):
            return error
        if agg not in ("mean", "p95", "max"):
            return {"status": "error", "code": "INVALID_AGG"}
        if not self.metrics.names:
            return _unavailable("metrics_not_collected")
        series = self.metrics.ids.get((service, metric))
        result = {"status": "ok", "service": service, "metric": metric, "agg": agg,
                  "base_val": self.metrics.value(series, baseline_window, agg) if series is not None else None,
                  "target_val": self.metrics.value(series, target_window, agg) if series is not None else None}
        if agg == "p95":
            result["method"] = "count_weighted_minute_p95"
        if not fits(result, self.max_tokens):
            result.pop("service")
            result.pop("metric")
            result.pop("method", None)
            result["truncated"] = True
        return result if fits(result, self.max_tokens) else {"status": "ok", "truncated": True}

    def search_logs(self, service: str, window: TimeWindow, level: str | None = None,
                    pattern: str | None = None, top_k: int = 8) -> dict:
        if error := self._outside(window):
            return error
        if not self.logs:
            return _unavailable("logs_not_collected")
        needle = pattern.casefold() if pattern else ""
        groups = {}
        for row in self.logs.get(service, ()):
            if not _overlaps(row, window) or (level and row.level.casefold() != level.casefold()):
                continue
            body = (row.template + " " + row.sample).casefold()
            if needle and needle not in body:
                continue
            key = (row.level, row.template)
            severe = row.level.upper() in {"FATAL", "ERROR", "EXCEPTION"} or "exception" in body
            rank = 0 if severe else 1 if row.level.upper() in {"WARN", "WARNING"} else 2
            entry = groups.setdefault(key, [rank, 0, row.sample])
            if rank < entry[0]:
                entry[0], entry[2] = rank, row.sample
            entry[1] += row.count

        ordered = sorted(groups.items(), key=lambda item: (item[1][0], -item[1][1], item[0]))
        def lines():
            for (severity, template), (_, count, sample) in islice(ordered, max(0, top_k)):
                yield f"{severity} x{count}: {template}" + (f" | {sample}" if sample != template else "")

        def envelope(body):
            return {"status": "ok", "content": "<telemetry_data>" + escape(body, quote=False) + "</telemetry_data>"}

        body = ""
        for line in lines():
            candidate = (body + "\n" if body else "") + line
            # Cut raw text first; HTML entities and the closing tag must always remain complete.
            candidate = enforce_token_budget(candidate, self.max_tokens)
            if fits(envelope(candidate), self.max_tokens):
                body = candidate
                continue
            lo, hi = 0, len(candidate)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fits(envelope(candidate[:mid] + TRUNCATED), self.max_tokens):
                    lo = mid
                else:
                    hi = mid - 1
            body = candidate[:lo] + TRUNCATED
            break
        return envelope(body)

    def query_traces(self, baseline_window: TimeWindow, target_window: TimeWindow,
                     service: str | None = None, top_k: int = 10) -> dict:
        if error := self._outside(baseline_window, target_window):
            return error
        if not self.edges:
            return _unavailable("traces_not_collected")
        def summarize(window):
            central, overlapping = {}, {}
            for row in self.edges:
                if (service is not None and service not in (row.caller, row.callee)) or not _overlaps(row, window):
                    continue
                mid = (row.min_ts + row.max_ts) // 2
                which = central if window.start_ts <= mid < window.end_ts else overlapping
                acc = which.setdefault((row.caller, row.callee), [0, 0, 0., 0])
                acc[0] += row.error_count
                acc[1] += row.known_status_count
                if isfinite(row.p95_ms):
                    acc[2] += row.p95_ms * row.count
                    acc[3] += row.count
            return {key: (errors / known if known else None, latency / n if n else None)
                    for key, (errors, known, latency, n) in (overlapping | central).items()}

        base, target = summarize(baseline_window), summarize(target_window)
        rows = []
        for caller, callee in sorted(base.keys() | target.keys()):
            old = base.get((caller, callee), (None, None))
            new = target.get((caller, callee), (None, None))
            err, delay = (_number(y - x) if x is not None and y is not None else None
                          for x, y in zip(old, new))
            rows.append({"caller": caller, "callee": callee, "error_rate_delta": err,
                         "p95_ms_delta": delay})
        rows.sort(key=lambda r: (-abs(r["error_rate_delta"] or 0.), -abs(r["p95_ms_delta"] or 0.)))
        return self._rows("edges", islice(rows, max(0, top_k)))

    def submit_report(self, payload: dict) -> dict:
        try:
            report = ReportPayload.model_validate(payload)
        except ValidationError as exc:
            errors = ({"field": list(e["loc"]), "type": e["type"]}
                      for e in exc.errors(include_input=False, include_url=False, include_context=False))
            result = self._rows("errors", errors)
            result["status"] = "validation_error"
            while not fits(result, self.max_tokens):
                result["errors"].pop()
                result["truncated"] = True
            return result
        result = {"status": "accepted", "report": report.model_dump(mode="json")}
        # The caller submitted the full report; don't echo a partial report as if it were valid.
        return result if fits(result, self.max_tokens) else {"status": "accepted", "truncated": True}
