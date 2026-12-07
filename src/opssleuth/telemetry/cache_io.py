"""Indexed offline cache: choose IDs before opening either data file.

Only load trusted local pickles produced by precompute_cache.py. Each index
entry is [byte offset, byte length, SHA256] for a separately encoded record.
"""
from collections.abc import Iterable
from hashlib import sha256
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

from opssleuth.schemas import CaseGroundTruth
from .precompute import PrecomputedCase
from .store import INDEXED_MAGIC, PrecomputedCaseStore


def _append(stream, data):
    offset = stream.tell()
    stream.write(data)
    return [offset, len(data), sha256(data).hexdigest()]


def write_indexed_cache(records: Iterable[tuple[PrecomputedCase, CaseGroundTruth]], out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True, parents=True)
    index = {}
    with TemporaryDirectory(dir=out_dir) as work:
        root = Path(work)
        with (root / "telemetry_store.pkl").open("wb") as telemetry, (root / "ground_truth.jsonl").open("wb") as gt_file:
            telemetry.write(INDEXED_MAGIC)
            for pc, gt in records:
                if pc.case_id != gt.case_id or pc.case_id in index:
                    raise ValueError("mismatched or duplicate case ID")
                data = pickle.dumps(pc, protocol=pickle.HIGHEST_PROTOCOL)
                telemetry.write(len(data).to_bytes(8, "big"))
                index[pc.case_id] = {
                    "telemetry": _append(telemetry, data),
                    "ground_truth": _append(gt_file, (gt.model_dump_json() + "\n").encode("utf-8")),
                }
        if not index:
            raise ValueError("cannot write an empty case cache")
        (root / "cache_index.json").write_text(json.dumps({"version": 1, "cases": index},
                                                         sort_keys=True) + "\n", encoding="utf-8")
        # Replace the index last; interrupted or mixed generations fail checksums.
        for name in ("telemetry_store.pkl", "ground_truth.jsonl", "cache_index.json"):
            (root / name).replace(out_dir / name)


def _read_record(stream, ref):
    offset, length, digest = ref
    if not isinstance(offset, int) or not isinstance(length, int) or offset < 0 or length <= 0:
        raise ValueError("invalid cache index offset/length")
    stream.seek(offset)
    data = stream.read(length)
    if len(data) != length or sha256(data).hexdigest() != digest:
        raise ValueError("cache record checksum mismatch")
    return data


def read_subset(cache_dir: Path, ids: Iterable[str]) -> tuple[PrecomputedCaseStore, dict[str, CaseGroundTruth]]:
    selected = list(ids)
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate requested case ID")
    index = json.loads((cache_dir / "cache_index.json").read_bytes())
    if index.get("version") != 1:
        raise ValueError("unsupported cache index version")
    entries = index["cases"]
    if any(k not in entries for k in selected):
        raise ValueError("requested case missing from indexed cache")
    cases, gts = {}, {}
    with (cache_dir / "telemetry_store.pkl").open("rb") as telemetry, (cache_dir / "ground_truth.jsonl").open("rb") as labels:
        if telemetry.read(len(INDEXED_MAGIC)) != INDEXED_MAGIC:
            raise ValueError("missing indexed telemetry header")
        for cid in selected:
            pc = pickle.loads(_read_record(telemetry, entries[cid]["telemetry"]))
            gt = CaseGroundTruth.model_validate_json(_read_record(labels, entries[cid]["ground_truth"]))
            if not isinstance(pc, PrecomputedCase) or pc.case_id != cid or gt.case_id != cid:
                raise ValueError("cache record ID mismatch")
            cases[cid], gts[cid] = pc, gt
    return PrecomputedCaseStore(cases), gts
