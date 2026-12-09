import json
import subprocess
import sys
from pathlib import Path

import pytest
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.audit import audit_and_scrub_case
from opssleuth.data.splits import build_split_manifest,save_split_manifest
from opssleuth.telemetry.cache_io import write_indexed_cache
from opssleuth.telemetry.precompute import precompute_case
from opssleuth.training import grpo_train as gt


def data(tmp_path,source):
    raw,labels=load_rcaeval_cases(source)
    m=build_split_manifest(labels)
    path=tmp_path/"manifest"
    save_split_manifest(m,path)
    return m,path,raw,{g.case_id:g for g in labels}


def test_seeds_and_integrity(tmp_path,synthetic_rcaeval_dir):
    m,path,*_=data(tmp_path,synthetic_rcaeval_dir)
    ids=m.splits["train"][:2]
    selected=tmp_path/"selection"
    spec=dict(version=1,split="train",manifest_sha256=m.sha256,selected_case_ids=ids)
    selected.write_text(json.dumps(spec))
    rows=gt.build_grpo_dataset_rows(path,selected,num_epochs=2,seed=7)
    assert len(rows)==4 and len({r["seed"] for r in rows})==4
    assert rows==gt.build_grpo_dataset_rows(path,selected,num_epochs=2,seed=7)
    assert {r["case_id"] for r in rows}==set(ids)
    for update in [{"manifest_sha256":"wrong"},{"selected_case_ids":m.splits["dev"]},{"split":"dev"}]:
        selected.write_text(json.dumps(spec|update))
        with pytest.raises(ValueError):
            gt.build_grpo_dataset_rows(path,selected)


def test_metrics_gates_and_deadline(tmp_path):
    tracker=gt.StepMetricsTracker(tmp_path/"metrics.jsonl")
    row=dict(case_id="x",seed=1,reward=1.,format_ok=True,service_hit=True,evidence_valid=True,
             abstained=False,trajectory_tokens=130,tool_calls=2,max_tool_content_tokens=30,
             token_id_parity=True,tool_tokens_masked=True)
    step=tracker.record(1,[row,row,row|dict(seed=2),row|dict(seed=2,reward=0.,service_hit=False)],2)
    assert step["mean_reward"]==.75 and step["service_hit_rate"]==.75 and step["zero_variance_group_ratio"]==.5
    assert json.loads(tracker.path.read_bytes())==step
    for update in [dict(trajectory_tokens=6000),dict(max_tool_content_tokens=351),dict(tool_tokens_masked=False),
                   dict(token_id_parity=False)]:
        with pytest.raises(ValueError):
            tracker.record(2,[row|update],1)
    assert gt.wall_time_exceeded(60,1) and not gt.wall_time_exceeded(59,1)


def test_cli_dry_run_train_subset(tmp_path,synthetic_rcaeval_dir):
    m,path,raw,gts=data(tmp_path,synthetic_rcaeval_dir)
    ids=m.splits["train"][:2]
    write_indexed_cache(((precompute_case(audit_and_scrub_case(r,gts[r.case_id])[0]),gts[r.case_id])
                         for r in raw if r.case_id in ids),tmp_path/"cache")
    sel=tmp_path/"selection"
    sel.write_text(json.dumps(dict(version=1,split="train",manifest_sha256=m.sha256,selected_case_ids=ids)))
    cmd=[sys.executable,"scripts/train_grpo.py","--dry-run","--synthetic-tokenizer","--manifest",str(path),
         "--cache-dir",str(tmp_path/"cache"),"--selected-cases",str(sel),"--out-dir",str(tmp_path/"out")]
    subprocess.run(cmd,cwd=Path(__file__).resolve().parents[1],check=True)
    report=json.loads((tmp_path/"out/grpo_dry_run_report.json").read_text())
    assert report["distinct_cases"]==2 and report["gpu_update_steps"]==0 and report["max_trajectory_tokens"]<6000


def test_unpublished_env_tool_cannot_supply_reward():
    # Native TRL can roll back an overlong suffix after the environment has executed it.
    # A missing result must not earn reward or count as observed evidence.
    wire={"role":"tool","name":"submit_report","content":'{"status":"accepted"}'}
    gt.check_visible_tool_results([wire],[wire|{"tool_call_id":"tc1"}])
    with pytest.raises(ValueError,match="unpublished"):
        gt.check_visible_tool_results([], [wire])
    with pytest.raises(ValueError,match="unpublished"):
        gt.check_visible_tool_results([wire|{"content":"different"}], [wire])
