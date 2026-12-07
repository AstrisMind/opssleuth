from opssleuth.schemas import CaseGroundTruth, EvidenceRef, ReportPayload, RootCausePrediction
from opssleuth.eval.scorer import ToolCallRecord, score_trajectory
from opssleuth.eval.stats import is_cascade_upstream_error, paired_cluster_bootstrap_diff


def _gt(dataset="RE2", service="ts-db", fault="cpu"):
    return CaseGroundTruth(
        case_id="c1", dataset=dataset, system="train_ticket",
        root_cause_service=service, fault_type=fault,
        fault_group=f"train_ticket::{service}::{fault}", inject_ts=1000,
    )


def test_five_trajectory_ordering_gate():
    gt = _gt()
    valid_calls = [
        ToolCallRecord("tc1", "detect_anomalies", {}, "ok", {"ts-order", "ts-db"}),
        ToolCallRecord("tc2", "query_metrics", {"service": "ts-db"}, "ok", {"ts-db"}),
    ]
    unrelated_calls = [
        ToolCallRecord("tc1", "query_metrics", {"service": "ts-ui"}, "ok", {"ts-ui"}),
    ]

    r_grounded = ReportPayload(
        status="diagnosed",
        root_cause=RootCausePrediction(service="ts-db", fault_type="cpu", confidence=0.9),
        backup_candidates=[],
        evidence_refs=[EvidenceRef(tool_call_id="tc2", service="ts-db", signal="metric", observation="cpu 99%")],
        observed_facts=["ts-db cpu high"], next_readonly_checks=[], suggested_remediation="scale",
    )
    r_blind = ReportPayload(
        status="diagnosed",
        root_cause=RootCausePrediction(service="ts-db", fault_type="cpu", confidence=0.9),
        backup_candidates=[],
        evidence_refs=[EvidenceRef(tool_call_id="tc1", service="ts-db", signal="metric", observation="guessed")],
        observed_facts=["guess"], next_readonly_checks=[], suggested_remediation="scale",
    )
    r_abstain = ReportPayload(
        status="insufficient_evidence",
        root_cause=RootCausePrediction(service=None, fault_type=None, confidence=0.0),
        backup_candidates=[],
        evidence_refs=[EvidenceRef(tool_call_id="tc1", service="ts-ui", signal="metric", observation="unclear")],
        observed_facts=["unclear"], next_readonly_checks=["check db"], suggested_remediation="",
    )
    r_wrong = ReportPayload(
        status="diagnosed",
        root_cause=RootCausePrediction(service="ts-order", fault_type="cpu", confidence=0.9),
        backup_candidates=[],
        evidence_refs=[EvidenceRef(tool_call_id="tc1", service="ts-order", signal="metric", observation="slow")],
        observed_facts=["slow"], next_readonly_checks=[], suggested_remediation="restart",
    )

    s_grounded = score_trajectory(r_grounded, valid_calls, gt).total
    s_blind = score_trajectory(r_blind, unrelated_calls, gt).total
    s_abstain = score_trajectory(r_abstain, valid_calls, gt).total
    s_wrong = score_trajectory(r_wrong, valid_calls, gt).total
    s_invalid = score_trajectory(None, valid_calls, gt).total

    assert s_grounded > s_blind > s_abstain > s_wrong > s_invalid
    assert s_invalid == -1.0
    assert s_wrong >= 0.0


def test_unavailable_modality_is_not_penalized_and_re3_accepts_log_only():
    gt_re3 = _gt(dataset="RE3", service="ts-db", fault="F1")
    calls = [
        ToolCallRecord("tc1", "query_traces", {}, "unavailable", set()),
        ToolCallRecord("tc2", "search_logs", {"service": "ts-db"}, "ok", {"ts-db"}),
    ]
    r = ReportPayload(
        status="diagnosed",
        root_cause=RootCausePrediction(service="ts-db", fault_type="code_exception", confidence=0.85),
        backup_candidates=[],
        evidence_refs=[EvidenceRef(tool_call_id="tc2", service="ts-db", signal="log", observation="NullPointerException")],
        observed_facts=["npe"], next_readonly_checks=[], suggested_remediation="fix",
    )
    sb = score_trajectory(r, calls, gt_re3)
    assert sb.evidence_valid is True
    assert sb.efficiency_penalty == 0.0
    assert sb.total >= 1.0


def test_cascade_upstream_detection_and_cluster_bootstrap():
    edges = [("ts-ui", "ts-order"), ("ts-order", "ts-db")]
    assert is_cascade_upstream_error("ts-ui", "ts-db", edges) is True
    assert is_cascade_upstream_error("ts-order", "ts-db", edges) is True
    assert is_cascade_upstream_error("ts-db", "ts-db", edges) is False

    a = [{"case_id": f"c{i}", "fault_group": f"g{i//3}", "ac1": 0.0} for i in range(18)]
    b = [{"case_id": f"c{i}", "fault_group": f"g{i//3}", "ac1": 1.0 if i % 2 == 0 else 0.0} for i in range(18)]
    res = paired_cluster_bootstrap_diff(a, b, metric_key="ac1", n_boot=500, seed=42)
    assert res["wrong_to_right"] == 9
    assert res["right_to_wrong"] == 0
    assert res["ci_low"] > 0.0


def _report(service="ts-db", signal="metric", ref_svc="ts-db", observation="cpu 99%"):
    return ReportPayload(status="diagnosed", root_cause=RootCausePrediction(
        service=service, fault_type="cpu", confidence=.9),
        backup_candidates=[], evidence_refs=[EvidenceRef(tool_call_id="one", service=ref_svc,
        signal=signal, observation=observation)], observed_facts=[], next_readonly_checks=[],
        suggested_remediation="")


def test_evidence_binds_id_service_signal_and_nonempty_observation():
    from pytest import approx
    valid = ToolCallRecord("one", "query_metrics", {"service": "ts-db"}, "ok", {"ts-db"})
    for report, calls in [
        (_report(), [valid, valid]), (_report(ref_svc="x"), [valid]),
        (_report(observation=" "), [valid]), (_report(signal="trace"), [valid]),
        (_report(signal="log"), [ToolCallRecord("one", "search_logs", {}, "ok", {"ts-db"})]),
        (_report(), [ToolCallRecord("one", "query_metrics", {}, "unavailable", {"ts-db"})]),
    ]:
        score = score_trajectory(report, calls, _gt())
        assert not score.evidence_valid and score.total == .2
    assert score_trajectory(_report(), [valid], _gt(), injection_target="ts-db").total == 0.
    errors = [ToolCallRecord(str(i), "query_metrics", {}, "error", set()) for i in range(7)]
    score = score_trajectory(_report(), [valid, *errors], _gt())
    assert score.efficiency_penalty == approx(.06 + .35) and score.brier_bonus == approx(.198)
    assert score.total == approx(1.3 + .198 - .41)


def test_abstention_counts_genuine_successful_call_ids():
    r = ReportPayload(status="insufficient_evidence", root_cause=RootCausePrediction(
        service=None, fault_type=None, confidence=0), backup_candidates=[], evidence_refs=[],
        observed_facts=[], next_readonly_checks=["inspect logs"], suggested_remediation="")
    a = ToolCallRecord("a", "query_metrics", {"service": "db"}, "ok", {"db"})
    assert score_trajectory(r, [a, ToolCallRecord("b", "query_metrics", {"service": "db"}, "ok", {"db"})], _gt()).total == .15
    for b in [a, ToolCallRecord("b", "query_metrics", {}, "error", set()),
              ToolCallRecord("b", "submit_report", {}, "ok", {"db"})]:
        assert score_trajectory(r, [a, b], _gt()).total == 0.


def test_cluster_pairing_uses_case_ids_and_groups():
    import pytest
    from opssleuth.eval.stats import cluster_bootstrap_ci
    rows = [{"case_id": str(i), "fault_group": "L" if i < 3 else "S", "hit": int(i < 3)}
            for i in range(4)]
    assert cluster_bootstrap_ci(rows, "hit", n_boot=500) == (.75, 0., 1.)
    paired = paired_cluster_bootstrap_diff(rows, rows[::-1], "hit", n_boot=500)
    assert (paired["diff_mean"], paired["ci_low"], paired["ci_high"]) == (0., 0., 0.)
    for mismatched in (rows[:-1], [*rows[:-1], rows[0]],
                       [*rows[:-1], {**rows[-1], "fault_group": "other"}]):
        with pytest.raises(ValueError):
            paired_cluster_bootstrap_diff(rows, mismatched, "hit")
    assert not is_cascade_upstream_error("a", "db", [("a", "b"), ("b", "a")])


def test_default_windows_only_consume_retention():
    import pytest
    from opssleuth.schemas import TimeWindow
    from opssleuth.telemetry.windows import default_windows
    for length, offset in ((721, 360), (361, 360), (360, 180), (59, 29)):
        first, last = default_windows(TimeWindow(start_ts=15, end_ts=15+length))
        assert (first.start_ts, first.end_ts, last.start_ts, last.end_ts) == (15, 15+offset, 15+offset, 15+length)
    with pytest.raises(ValueError):
        default_windows(TimeWindow(start_ts=15, end_ts=16))


def _store():
    import pandas as pd
    from opssleuth.data.rcaeval_loader import RawCaseTelemetry
    from opssleuth.telemetry.precompute import precompute_case
    from opssleuth.telemetry.store import PrecomputedCaseStore

    raw = RawCaseTelemetry("c1", "online_boutique", pd.DataFrame([
        {"ts": t*60, "service": svc, "load": value}
        for svc, series in (("spike", [0, 1, 0, 1, 0, 1, 0, 100]),
                            ("shift", [0, 1, 0, 1, 3, 4, 3, 4]))
        for t, value in enumerate(series)
    ]), None, None)
    return PrecomputedCaseStore({"c1": precompute_case(raw)})


def test_baro_style_uses_metric_distributions_not_just_largest_mean_change():
    from opssleuth.eval.baselines import run_anomaly_top1_baseline, run_baro_style_baseline
    from opssleuth.schemas import TimeWindow
    store = _store()
    args = store, "c1", TimeWindow(start_ts=0, end_ts=240), TimeWindow(start_ts=240, end_ts=421)
    assert run_anomaly_top1_baseline(*args) == "spike"
    assert run_baro_style_baseline(*args) == "shift"


def test_dev_cli_decodes_only_selected_cases_and_keeps_both_denominators(tmp_path):
    import json
    import subprocess
    import sys
    from dataclasses import replace
    from pathlib import Path
    import pytest
    from opssleuth.data.splits import build_split_manifest, save_split_manifest
    from opssleuth.telemetry.cache_io import read_subset, write_indexed_cache
    from opssleuth.telemetry.store import PrecomputedCaseStore

    pc = _store().get_case("c1")
    labels = [_gt().model_copy(update={"case_id": f"g{i}/{r}", "system": "online_boutique",
              "root_cause_service": "shift" if i % 2 else "spike", "fault_type": f"f{i}",
              "fault_group": f"ob::s::f{i}", "dataset": "RE2" if i % 2 else "RE3"})
              for i in range(12) for r in range(2)]
    m = build_split_manifest(labels)
    path = tmp_path / "manifest.json"
    save_split_manifest(m, path)
    write_indexed_cache(((replace(pc, case_id=g.case_id), g) for g in labels), tmp_path)
    # Legacy full-store workflow remains telemetry-only.
    gt_path = tmp_path / "ground_truth.jsonl"
    renamed = gt_path.rename(tmp_path / "hidden-labels")
    assert len(PrecomputedCaseStore.load(tmp_path / "telemetry_store.pkl").cases) == len(labels)
    renamed.rename(gt_path)
    # Corrupt both records of a non-dev case. A full-file parser will fail.
    sealed_id = m.splits["test_id"][0]
    info = json.loads((tmp_path / "cache_index.json").read_text())["cases"][sealed_id]
    for key, target in (("telemetry", tmp_path / "telemetry_store.pkl"), ("ground_truth", gt_path)):
        with target.open("r+b") as f:
            f.seek(info[key][0])
            f.write(b"!")
    ids = m.splits["dev"]
    store, gt = read_subset(tmp_path, ids)
    assert set(store.cases) == set(gt) == set(ids)
    with pytest.raises((KeyError, ValueError)):
        read_subset(tmp_path, ["absent"])
    with pytest.raises(ValueError):
        read_subset(tmp_path, [ids[0], ids[0]])
    cli = Path(__file__).resolve().parents[1] / "scripts" / "run_baselines.py"
    args = [sys.executable, str(cli), "--manifest", str(path), "--cache-dir", str(tmp_path)]
    out = json.loads(subprocess.check_output(args, text=True))
    assert out["split"] == "dev"
    for dataset in ("RE2", "RE3"):
        n = sum(g.dataset == dataset for g in gt.values())
        for model in ("#0a", "#0b"):
            row = out["results"][dataset][model]
            assert row["n"] == n and 0 <= row["upstream_errors"] <= n
    denied = subprocess.run(args + ["--split", "test_id"], capture_output=True, text=True)
    assert denied.returncode and "sealed" in denied.stderr.lower()


def test_baro_and_anomaly_use_the_same_sparse_off_minute_samples():
    import pandas as pd
    from opssleuth.schemas import TimeWindow
    from opssleuth.data.rcaeval_loader import RawCaseTelemetry
    from opssleuth.telemetry.precompute import precompute_case
    from opssleuth.telemetry.store import PrecomputedCaseStore
    from opssleuth.eval.baselines import run_anomaly_top1_baseline, run_baro_style_baseline

    # For UI both midpoints fall in the queried windows. For DB neither does,
    # but the two DB buckets overlap the respective windows and must both be seen.
    rows = [(0, "db", 0), (50, "db", 0), (60, "db", 10), (110, "db", 10),
            (46, "ui", 1), (73, "ui", 1)]
    case = precompute_case(RawCaseTelemetry("sparse", "online_boutique",
        pd.DataFrame(rows, columns=["ts", "service", "cpu"]), None, None))
    args = (PrecomputedCaseStore({case.case_id: case}), case.case_id,
            TimeWindow(start_ts=45, end_ts=50), TimeWindow(start_ts=70, end_ts=75))
    assert run_anomaly_top1_baseline(*args) == "db"
    assert run_baro_style_baseline(*args) == "db"
