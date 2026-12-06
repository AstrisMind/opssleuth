"""Seeded, bijective service renaming on a copy of a precomputed case."""
from dataclasses import replace
import random
import re

from .precompute import PrecomputedCase


class ServiceAnonymizer:
    @staticmethod
    def anonymize(case: PrecomputedCase, seed: int) -> tuple[PrecomputedCase, dict[str, str]]:
        names = sorted(case.services)
        random.Random(seed).shuffle(names)
        mapping = {name: f"svc_{i:02d}" for i, name in enumerate(names, 1)}

        def renamed(table, *cols):
            if table is None:
                return None
            return table.assign(**{c: table[c].map(mapping.__getitem__) for c in cols})

        metrics = renamed(case.metric_buckets, "service")
        traces = renamed(case.trace_edges, "caller", "callee")
        logs = renamed(case.log_templates, "service")
        if logs is not None and mapping:
            alternatives = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
            # Single pass, longest first: db in ts-db is never substituted twice.
            # DNS dots, ports and URL punctuation are separators, word characters are not.
            regex = re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)")
            for col in ("template", "sample"):
                logs[col] = logs[col].str.replace(regex, lambda m: mapping[m.group()], regex=True)
        edges = sorted((mapping[a], mapping[b]) for a, b in case.topology_edges)
        return replace(case, services=sorted(mapping.values()), topology_edges=edges,
                       metric_buckets=metrics, trace_edges=traces, log_templates=logs), mapping
