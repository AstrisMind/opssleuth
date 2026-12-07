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


# HF traces also carry a display-only time (e.g. "21:24"). Prefer epoch fields.
_TIME_COLUMNS = ("ts", "startTime", "startTimeMillis", "timestamp", "time")


def _to_unix_seconds(series):
    """Normalize epoch s/ms/us/ns independently, without rounding ns through a float."""
    values = pd.to_numeric(series, errors="raise")
    magnitude = values.abs()
    divisor = pd.Series(1, index=series.index, dtype="int64")
    for threshold, scale in ((10**11, 10**3), (10**14, 10**6), (10**17, 10**9)):
        divisor = divisor.mask(magnitude >= threshold, scale)
    return (values // divisor).astype("Int64")


def _with_ts(frame):
    col = next((c for c in _TIME_COLUMNS if c in frame), None)
    if col is None:
        raise ValueError("telemetry table lacks a timestamp column")
    return frame.drop(columns=[c for c in _TIME_COLUMNS if c in frame]).assign(
        ts=_to_unix_seconds(frame[col]))


def _metrics(frame):
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["ts", "service"])
    frame = _with_ts(frame)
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
    blocks = [frame[["ts", *cols]].rename(columns=cols).assign(service=svc)
              for svc, cols in by_service.items()]
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=["ts", "service"])


def _logs(frame):
    if frame is None or frame.empty:
        return None
    frame = _with_ts(frame)
    if "container_name" in frame:
        frame = frame.rename(columns={"container_name": "service"})
    if "level" not in frame:
        level = frame["message"].str.extract(r"(?i)\b(FATAL|ERROR|WARN(?:ING)?|DEBUG|INFO)\b",
                                             expand=False).str.upper().replace("WARNING", "WARN")
        exception = frame["message"].str.contains("exception", case=False, na=False)
        frame["level"] = level.fillna(pd.Series("INFO", index=frame.index).mask(exception, "ERROR"))
    return frame[["ts", "service", "level", "message"]].copy()


def _traces(frame):
    if frame is None or frame.empty:
        return None
    frame = _with_ts(frame)
    cols = ["ts", "caller", "callee", "duration_ms", "error"]
    if "caller" in frame:
        return frame.loc[frame["caller"].ne(frame["callee"]), cols].copy()
    parents = frame[["traceID", "spanID", "serviceName"]].drop_duplicates(subset=["traceID", "spanID"]).rename(
        columns={"spanID": "parentSpanID", "serviceName": "caller"})
    edges = frame.merge(parents, on=["traceID", "parentSpanID"], validate="many_to_one")
    edges = edges.rename(columns={"serviceName": "callee"})
    edges["duration_ms"] = edges["duration"] / 1000
    codes = edges["statusCode"]
    numeric = pd.to_numeric(codes, errors="coerce").astype("Float64")
    textual = codes.astype("string").str.strip().str.upper().map({"OK": False, "ERROR": True})
    edges["error"] = numeric.ne(0).fillna(textual).astype("boolean")
    return edges.loc[edges["caller"].ne(edges["callee"]), cols]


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
