import pytest
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.schemas import TimeWindow
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.telemetry.anonymizer import ServiceAnonymizer
from opssleuth.telemetry.store import PrecomputedCaseStore, RetentionWindowError


def test_precompute_builds_directed_topology_and_prioritizes_error_logs(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt_map = {g.case_id: g for g in gts}
    tt_raw = next(r for r in raws if r.system == "train_ticket")
    scrubbed, _ = audit_and_scrub_case(tt_raw, gt_map[tt_raw.case_id])

    pc = precompute_case(scrubbed)
    assert ("ts-ui", "ts-order") in pc.topology_edges
    assert ("ts-order", "ts-db") in pc.topology_edges
    assert pc.log_templates is not None
    # Error templates must exist even alongside noisy INFO logs
    levels = set(pc.log_templates["level"].str.upper())
    assert "ERROR" in levels


def test_anonymizer_replaces_service_names_everywhere_including_log_bodies(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt_map = {g.case_id: g for g in gts}
    tt_raw = next(r for r in raws if r.system == "train_ticket")
    scrubbed, _ = audit_and_scrub_case(tt_raw, gt_map[tt_raw.case_id])
    pc = precompute_case(scrubbed)

    anon_pc, mapping = ServiceAnonymizer.anonymize(pc, seed=123)
    assert all(v.startswith("svc_") for v in mapping.values())
    assert len(set(mapping.values())) == len(mapping)
    # Zero real service names may remain in services, topology, metrics, traces, or log text
    real_names = set(pc.services)
    assert not (set(anon_pc.services) & real_names)
    for caller, callee in anon_pc.topology_edges:
        assert caller not in real_names and callee not in real_names
    if anon_pc.log_templates is not None:
        all_text = " ".join(
            anon_pc.log_templates["template"].astype(str).tolist()
            + anon_pc.log_templates["sample"].astype(str).tolist()
        )
        for name in real_names:
            assert name not in all_text


def test_retention_window_error_does_not_leak_actual_timestamps(synthetic_rcaeval_dir):
    raws, gts = load_rcaeval_cases(synthetic_rcaeval_dir)
    gt_map = {g.case_id: g for g in gts}
    pc = precompute_case(audit_and_scrub_case(raws[0], gt_map[raws[0].case_id])[0])
    store = PrecomputedCaseStore({pc.case_id: pc})

    too_early = TimeWindow(start_ts=pc.retention_window.start_ts - 600, end_ts=pc.retention_window.start_ts + 60)
    with pytest.raises(RetentionWindowError) as exc:
        store.check_window(pc.case_id, too_early)
    msg = str(exc.value)
    assert "OUT_OF_RETENTION_WINDOW" in msg
    assert str(pc.retention_window.start_ts) not in msg
    assert str(pc.retention_window.end_ts) not in msg


def _small_case():
    from opssleuth.data.rcaeval_loader import RawCaseTelemetry
    import pandas as pd

    return RawCaseTelemetry(
        "tiny", "sock_shop",
        pd.DataFrame({"ts": [63, 89, 125], "service": ["ts-db", "ts-db", "db"],
                      "cpu": [2., 6., 3.], "absent": [float("nan")] * 3}),
        pd.DataFrame({"ts": [63, 70, 77], "service": ["db"] * 3, "level": ["ERROR"] * 3,
                      "message": ["dial ts-db.prod:80 db 10", "dial ts-db.prod:80 db 20",
                                  "unrelated debugger failure"]}),
        pd.DataFrame({"ts": [65, 66, 68], "caller": ["db"] * 3, "callee": ["ts-db"] * 3,
                      "duration_ms": [10., 20., 40.], "error": [True, False, None]}),
    )


def test_minute_summaries_have_counts_observation_bounds_and_final_templates():
    pc = precompute_case(_small_case())
    metric = pc.metric_buckets.set_index(["minute", "service", "metric"]).loc[60, "ts-db", "cpu"]
    assert set(pc.metric_buckets.metric) == {"cpu"}
    assert (metric["count"], metric.min_ts, metric.max_ts) == (2, 63, 89)
    assert (metric["mean"], metric["max"]) == (4, 6)
    assert metric["p95"] == pytest.approx(5.8)
    assert metric["std"] == pytest.approx(8 ** .5)
    edge, = pc.trace_edges.itertuples(index=False)
    assert (edge.minute, edge.caller, edge.callee, edge.count, edge.known_status_count,
            edge.error_count, edge.min_ts, edge.max_ts) == (60, "db", "ts-db", 3, 2, 1, 65, 68)
    assert edge.p95_ms == pytest.approx(38.)
    cluster = pc.log_templates.loc[pc.log_templates["count"] == 2].iloc[0]
    assert "<*>" in cluster.template and cluster["sample"] == "dial ts-db.prod:80 db 10"
    assert (cluster.minute, cluster.min_ts, cluster.max_ts, cluster.level) == (60, 63, 70, "ERROR")


def test_anonymizer_is_seeded_bijective_and_preserves_hostname_boundaries():
    pc = precompute_case(_small_case())
    anon, mapping = ServiceAnonymizer.anonymize(pc, seed=7)
    assert set(mapping) == {"db", "ts-db"} and set(mapping.values()) == {"svc_01", "svc_02"}
    assert mapping == ServiceAnonymizer.anonymize(pc, seed=7)[1]
    assert set(anon.metric_buckets.service) == set(mapping.values())
    assert set(anon.log_templates.service) == {mapping["db"]}
    assert list(anon.trace_edges[["caller", "callee"]].itertuples(index=False, name=None)) == [
        (mapping["db"], mapping["ts-db"])]
    log = anon.log_templates.loc[anon.log_templates["count"] == 2].iloc[0]
    assert f"{mapping['ts-db']}.prod:80 {mapping['db']}" in log["sample"]
    assert "ts-db" not in log.template and "ts-db" not in log["sample"]
    assert "debugger" in " ".join(anon.log_templates["sample"])
    assert "ts-db.prod" in " ".join(pc.log_templates["sample"])


def test_retention_is_half_open_and_empty_modalities_are_explicit():
    from dataclasses import replace

    raw = _small_case()
    pc = precompute_case(replace(raw, traces=raw.traces.iloc[:0], logs=raw.logs.iloc[:0]))
    assert pc.log_templates is None and pc.trace_edges is None and pc.topology_edges == []
    store = PrecomputedCaseStore({pc.case_id: pc})
    assert pc.retention_window == TimeWindow(start_ts=63, end_ts=126)
    assert store.check_window("tiny", TimeWindow(start_ts=125, end_ts=126)) is None
    with pytest.raises(RetentionWindowError) as exc:
        store.check_window("tiny", TimeWindow(start_ts=125, end_ts=127))
    assert str(exc.value) == "OUT_OF_RETENTION_WINDOW"


def test_cli_persists_two_physically_separate_artifacts(synthetic_rcaeval_dir, tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys

    out = tmp_path / "separate"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "precompute_cache.py"
    subprocess.run([sys.executable, str(cli), "--raw-dir", str(synthetic_rcaeval_dir),
                    "--out-dir", str(out)], check=True)
    telemetry = out / "telemetry_store.pkl"
    gt_path = out / "ground_truth.jsonl"
    labels = [json.loads(line) for line in gt_path.read_text().splitlines()]
    gt_path.unlink()  # Runtime load must work from the telemetry artifact alone.
    store = PrecomputedCaseStore.load(telemetry)
    assert set(store.cases) == {g["case_id"] for g in labels}
    assert all("root_cause_service" in g and "inject_ts" in g for g in labels)
    for name in (b"root_cause_service", b"inject_ts", b"fault_type", b"fault_group"):
        assert name not in telemetry.read_bytes()


def test_logs_only_works_without_any_metric_columns():
    from dataclasses import replace

    raw = _small_case()
    pc = precompute_case(replace(raw, metrics=raw.metrics[["ts", "service"]].iloc[:0], traces=None))
    assert pc.metric_buckets.empty and "p95" in pc.metric_buckets
    assert pc.log_templates is not None and pc.trace_edges is None
    assert pc.services == ["db"]
