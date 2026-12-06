from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.splits import build_split_manifest, load_and_verify_manifest, save_split_manifest


def test_train_ticket_strictly_isolated_and_zero_case_overlap(synthetic_rcaeval_dir, tmp_path):
    _, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    manifest = build_split_manifest(gts, seed=42)
    gt_by_id = {g.case_id: g for g in gts}

    all_ids = [cid for ids in manifest.splits.values() for cid in ids]
    assert len(all_ids) == len(set(all_ids)) == len(gts)

    tt_ids = {g.case_id for g in gts if g.system == "train_ticket"}
    assert set(manifest.splits["test_cross_system"]) == tt_ids
    for split_name in ("train", "dev", "test_id"):
        assert not (set(manifest.splits[split_name]) & tt_ids)

    # If group_split chosen, no fault_group may span train and test_id
    if manifest.split_kind_id == "group_split":
        train_groups = {gt_by_id[c].fault_group for c in manifest.splits["train"]}
        test_id_groups = {gt_by_id[c].fault_group for c in manifest.splits["test_id"]}
        assert not (train_groups & test_id_groups)

    out = tmp_path / "manifest.json"
    save_split_manifest(manifest, out)
    reloaded = load_and_verify_manifest(out)
    assert reloaded == manifest
    assert reloaded.sealed is True


def test_low_group_count_falls_back_to_held_out_run_label(synthetic_rcaeval_dir):
    _, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    manifest = build_split_manifest(gts, seed=42, min_groups_for_group_split=999)
    assert manifest.split_kind_id == "held_out_run"


def test_splits_are_deterministic_stratified_and_disjoint_by_group():
    from opssleuth.schemas import CaseGroundTruth

    cases = [
        CaseGroundTruth(case_id=f"{system}-{group}-{rep}", dataset="RE2", system=system,
                        root_cause_service=f"s{group}", fault_type="cpu",
                        fault_group=f"{system}::s{group}::cpu", inject_ts=10)
        for system in ("online_boutique", "sock_shop")
        for group in range(10) for rep in range(3)
    ]
    m = build_split_manifest(cases)
    assert m == build_split_manifest(cases[::-1])
    assert m != build_split_manifest(cases, seed=1)
    assert m.split_kind_id == "group_split"
    by_id = {g.case_id: g for g in cases}
    seen = set()
    for part in ("test_id", "dev", "train"):
        items = [by_id[c] for c in m.splits[part]]
        assert {g.system for g in items} == {"online_boutique", "sock_shop"}
        groups = {g.fault_group for g in items}
        assert not (seen & groups)
        seen |= groups
    assert len(m.splits["test_id"]) == 12
    fallback = build_split_manifest(cases, min_groups_for_group_split=999)
    assert {by_id[c].fault_group for c in fallback.splits["train"]} == seen
    assert fallback.splits["dev"] and fallback.splits["test_id"]


def test_manifest_rejects_tamper_rehashed_overlap_and_unsealed(synthetic_rcaeval_dir, tmp_path):
    import hashlib
    import json
    import pytest

    _, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    m = build_split_manifest(gts)
    path = tmp_path / "manifest.json"
    save_split_manifest(m, path)
    data = json.loads(path.read_text())
    data["seed"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA256"):
        load_and_verify_manifest(path)
    data["splits"]["dev"].append(data["splits"]["train"][0])
    fields = {k: data[k] for k in ("seed", "split_kind_id", "splits")}
    data["sha256"] = hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="overlap|duplicate"):
        load_and_verify_manifest(path)
    data = m.model_dump()
    data["sealed"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seal"):
        load_and_verify_manifest(path)
