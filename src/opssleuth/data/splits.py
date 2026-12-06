"""Seeded case splits and integrity checks for the sealed evaluation manifest."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import TypeVar

from opssleuth.schemas import CaseGroundTruth, SplitManifest


_PARTS = {"train", "dev", "test_id", "test_cross_system"}
K = TypeVar("K")
V = TypeVar("V")


def _carve(buckets: dict[K, list[V]], ratio: float, rng: random.Random,
           reserve: int) -> list[V]:
    """Largest-remainder allocation across strata; never take reserved training units."""
    capacities = {k: max(0, len(items) - reserve) for k, items in buckets.items()}
    ideal = {k: ratio * len(items) for k, items in buckets.items()}
    counts = {k: min(int(ideal[k]), cap) for k, cap in capacities.items()}
    target = min(round(sum(map(len, buckets.values())) * ratio), sum(capacities.values()))
    # Stable input order + seeded ties makes even singleton strata reproducible.
    order = sorted(buckets)
    rng.shuffle(order)
    while sum(counts.values()) < target:
        eligible = (k for k in order if counts[k] < capacities[k])
        k = max(eligible, key=lambda key: ideal[key] - counts[key])
        counts[k] += 1
    return [buckets[k].pop() for k in order for _ in range(counts[k])]


def _digest(seed, kind, splits):
    payload = {"seed": seed, "split_kind_id": kind, "splits": splits}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_split_manifest(ground_truths: list[CaseGroundTruth], seed: int = 42,
                         test_id_ratio: float = 0.2, dev_ratio: float = 0.18,
                         min_groups_for_group_split: int = 10) -> SplitManifest:
    if not (0 <= test_id_ratio < 1 and 0 <= dev_ratio < 1 and min_groups_for_group_split >= 1):
        raise ValueError("invalid split ratios or minimum group count")
    if not ground_truths or len({g.case_id for g in ground_truths}) != len(ground_truths):
        raise ValueError("expected nonempty ground truth with unique case IDs")
    rng = random.Random(seed)
    splits = {part: [] for part in sorted(_PARTS)}
    groups = defaultdict(list)
    for gt in sorted(ground_truths, key=lambda g: g.case_id):
        if gt.system == "train_ticket":
            splits["test_cross_system"].append(gt.case_id)
        elif gt.system in {"online_boutique", "sock_shop"}:
            groups[(gt.system, gt.root_cause_service, gt.fault_type)].append(gt)
        else:
            raise ValueError(f"unknown system: {gt.system}")

    if len(groups) >= min_groups_for_group_split:
        kind = "group_split"
        # Each fault recipe is indivisible, even if it occurs in more than one suite.
        strata = defaultdict(list)
        for group, runs in sorted(groups.items()):
            suites = tuple(sorted({g.dataset for g in runs}))
            strata[(group[0], suites)].append(group)
        for bucket in strata.values():
            rng.shuffle(bucket)
        for part, ratio in (("test_id", test_id_ratio), ("dev", dev_ratio)):
            for group in _carve(strata, ratio, rng, reserve=0):
                splits[part].extend(g.case_id for g in groups[group])
        splits["train"] = [g.case_id for bucket in strata.values() for group in bucket
                           for g in groups[group]]
    else:
        kind = "held_out_run"
        buckets = {group: [g.case_id for g in runs] for group, runs in sorted(groups.items())}
        for bucket in buckets.values():
            rng.shuffle(bucket)
        for part, ratio in (("test_id", test_id_ratio), ("dev", dev_ratio)):
            splits[part] = _carve(buckets, ratio, rng, reserve=1)
        splits["train"] = [cid for bucket in buckets.values() for cid in bucket]
    for ids in splits.values():
        ids.sort()
    return SplitManifest(seed=seed, sealed=True, split_kind_id=kind,
                         sha256=_digest(seed, kind, splits), splits=splits)


def _verify(manifest: SplitManifest) -> None:
    if not manifest.sealed or set(manifest.splits) != _PARTS:
        raise ValueError("expected a sealed manifest with all four splits")
    if _digest(manifest.seed, manifest.split_kind_id, manifest.splits) != manifest.sha256:
        raise ValueError("manifest SHA256 mismatch")
    ids = [cid for part in manifest.splits.values() for cid in part]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ID or cross-split overlap")


def save_split_manifest(manifest: SplitManifest, path: Path) -> None:
    _verify(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as out:
            out.write(manifest.model_dump_json(indent=2) + "\n")
    except FileExistsError:
        if load_and_verify_manifest(path) != manifest:
            raise ValueError("refusing to replace an existing sealed manifest") from None


def load_and_verify_manifest(path: Path) -> SplitManifest:
    manifest = SplitManifest.model_validate_json(path.read_bytes())
    _verify(manifest)
    return manifest
