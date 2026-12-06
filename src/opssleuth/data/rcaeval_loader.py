"""Offline adapters for the RCAEval HF export and the local Parquet/CSV layout."""
from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import pandas as pd

from opssleuth.schemas import CaseGroundTruth


@dataclass
class RawCaseTelemetry:
    case_id: str
    system: str
    metrics: pd.DataFrame
    logs: pd.DataFrame | None
    traces: pd.DataFrame | None


_SYSTEMS = {"ob": "online_boutique", "ss": "sock_shop", "tt": "train_ticket"}
_HF = re.compile(r"(re[23])(ob|ss|tt)_(.+)_([^_]+)_(\d+)", re.I)
# Reserved annotations are not measurements, even if an export stores them as numbers.
_LABEL = re.compile(r"(^|_)(root_cause|ground_truth|label|labels|inject_ts|inject_time|"
                    r"fault_type|fault_group|fault_description|anomaly_label|is_anomaly|"
                    r"repetition|case_id|dataset)(_|$)", re.I)


def iter_case_paths(raw_dir: Path, datasets: tuple[str, ...]) -> Iterator[tuple[Path, CaseGroundTruth]]:
    """Read case metadata separately; split construction need not open telemetry."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(raw_dir)
    for case in sorted(raw_dir.iterdir()):
        if not case.is_dir():
            continue
        match = _HF.fullmatch(case.name)
        if match:
            suite, short, service, fault, run = match.groups()
            suite = suite.upper()
            if suite in datasets:
                yield case, _truth(case, suite, _SYSTEMS[short.lower()], service, fault, run)
        elif case.name in datasets:
            for path in sorted(case.glob("*/*/*/*")):
                if path.is_dir():
                    system, service, fault, run = path.relative_to(case).parts
                    yield path, _truth(path, case.name, system, service, fault, run)


def _truth(path, suite, system, service, fault, run):
    # Never expose the source directory name (it encodes the answer) to callers of tools.
    identity = "/".join((suite, system, service, fault, run)).encode()
    return CaseGroundTruth(
        case_id=hashlib.sha256(identity).hexdigest(), dataset=suite, system=system,
        root_cause_service=service, fault_type=fault, fault_group=f"{system}::{service}::{fault}",
        inject_ts=int((path / "inject_time.txt").read_text().strip()),
    )


def _table(case, name):
    for ext, reader in (("parquet", pd.read_parquet), ("csv", pd.read_csv)):
        path = case / f"{name}.{ext}"
        if path.is_file():
            return reader(path)
    return None


def _metrics(frame):
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["ts", "service"])
    numeric = [c for c in frame.select_dtypes(include="number")
               if c.lower() not in {"ts", "time", "timestamp", "fault", "system"} and not _LABEL.search(c)]
    if "service" in frame:
        return frame[["ts", "service", *numeric]].copy()
    # HF wide names: service_metric. Preserve NaN (unobserved), never forward-fill.
    by_service = {}
    for col in numeric:
        service, sep, metric = col.partition("_")
        if sep:
            by_service.setdefault(service, {})[col] = metric
    blocks = [frame[["time", *cols]].rename(columns={"time": "ts", **cols}).assign(service=svc)
              for svc, cols in by_service.items()]
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=["ts", "service"])


def _logs(frame):
    if frame is None or frame.empty:
        return None
    if "container_name" in frame:
        frame = frame.rename(columns={"container_name": "service"})
        frame["ts"] = frame["time"] if "time" in frame else frame["timestamp"] // 10**9
    if "level" not in frame:
        level = frame["message"].str.extract(r"(?i)\b(FATAL|ERROR|WARN(?:ING)?|DEBUG|INFO)\b",
                                             expand=False).str.upper().replace("WARNING", "WARN")
        exception = frame["message"].str.contains("exception", case=False, na=False)
        frame["level"] = level.fillna(pd.Series("INFO", index=frame.index).mask(exception, "ERROR"))
    return frame[["ts", "service", "level", "message"]].copy()


def _traces(frame):
    if frame is None or frame.empty:
        return None
    cols = ["ts", "caller", "callee", "duration_ms", "error"]
    if "caller" in frame:
        return frame[cols].copy()
    parents = frame[["traceID", "spanID", "serviceName"]].drop_duplicates().rename(
        columns={"spanID": "parentSpanID", "serviceName": "caller"})
    edges = frame.merge(parents, on=["traceID", "parentSpanID"], validate="many_to_one")
    edges = edges.rename(columns={"time": "ts", "serviceName": "callee"})
    edges["duration_ms"] = edges["duration"] / 1000
    edges["error"] = pd.to_numeric(edges["statusCode"], errors="coerce").ne(0).where(
        edges["statusCode"].notna())
    return edges[cols]


def iter_cases(raw_dir: Path, datasets: tuple[str, ...]) -> Iterator[tuple[RawCaseTelemetry, CaseGroundTruth]]:
    for path, gt in iter_case_paths(raw_dir, datasets):
        yield RawCaseTelemetry(gt.case_id, gt.system, _metrics(_table(path, "metrics")),
                               _logs(_table(path, "logs")), _traces(_table(path, "traces"))), gt


def load_rcaeval_cases(raw_dir: Path, datasets: tuple[str, ...] = ("RE2", "RE3")) -> tuple[list[RawCaseTelemetry], list[CaseGroundTruth]]:
    telemetry, labels = [], []
    for raw, gt in iter_cases(raw_dir, datasets):
        telemetry.append(raw)
        labels.append(gt)
    return telemetry, labels
