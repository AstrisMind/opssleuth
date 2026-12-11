"""Train-only grounded teacher sampling. A durable receipt joins the two output journals."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
from threading import Event, Lock

from opssleuth.agents.single_agent import _Budget, local_qwen_tokenizer, run_single_agent_episode
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.runner import (_atomic_json, _client_identity, _writer_lock, BudgetExceededError,
                                   UnknownSpendError)
from opssleuth.eval.scorer import score_trajectory
from opssleuth.training.episode import SYSTEM
from opssleuth.training.production_schemas import production_schemas
from opssleuth.training.prompt_formatter import PromptFormatter


def normalized(messages):
    clean = PromptFormatter(SYSTEM, production_schemas()).from_langgraph_messages(messages)
    system = {"role": "system", "content": SYSTEM}
    if not clean or clean[0] != system:
        clean.insert(0, system)
    if any(m["role"] == "system" for m in clean[1:]):
        raise ValueError("unexpected system message")
    return clean


def check_sft_acceptance(run, gt, max_tokens=6000, tokenizer=None):
    if run.report is None:
        return False, "no_report"
    if run.report.status != "diagnosed":
        return False, "abstention"
    if run.thinking_leaks:
        return False, "thinking_leak"
    if any(c.status == "error" for c in run.tool_calls):
        return False, "tool_error"
    score = score_trajectory(run.report, run.tool_calls, gt)
    for ok, reason in [(score.format_ok, "invalid_format"), (score.service_hit, "wrong_service"),
                       (score.evidence_valid, "missing_grounded_evidence")]:
        if not ok:
            return False, reason
    if not any(c.status == "ok" and c.tool_name in {"detect_anomalies","query_metrics","search_logs","query_traces"}
               and gt.root_cause_service in c.services_mentioned for c in run.tool_calls):
        return False, "unqueried_root_cause"
    messages = normalized(run.messages)
    try:
        if not any(m["role"] == "assistant" for m in messages) or (
                _Budget(production_schemas(), tokenizer).check(messages) >= min(6000, max_tokens)):
            return False, "over_budget"
    except ValueError:
        return False, "over_budget"
    return True, "accepted"


def _read(path):
    rows = {}
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete sampling journal; reconcile before resume")
                row = json.loads(line)
                key = row["case_id"], row["attempt"]
                if key in rows:
                    raise ValueError("duplicate sampling journal entry")
                rows[key] = row
    return rows


def _append(path, rows, row):
    key = row["case_id"], row["attempt"]
    if key in rows:
        if rows[key] != row:
            raise ValueError("sampling receipt differs from journal")
        return
    with path.open("ab") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
    rows[key] = row


def _coverage(ids, rows):
    ok = [r for r in rows if r["accepted"]]
    covered = {r["case_id"] for r in ok}
    n = len(rows)
    def rate(count):
        return count / n if n else 0.
    return dict(n_train_cases=len(ids), total_attempts=n, accepted_trajectories=len(ok),
                covered_cases=len(covered), case_coverage_rate=len(covered)/len(ids),
                teacher_top1_rate=rate(sum(r["service_hit"] for r in rows)),
                grounded_evidence_rate=rate(sum(r["evidence_valid"] for r in rows)),
                zero_tool_error_rate=rate(sum(r["tool_error_count"] == 0 for r in rows)),
                acceptance_rate=rate(len(ok)), total_cost_rmb=fsum(r["cost_rmb"] for r in rows),
                rejection_reasons=dict(Counter(r["reason"] for r in rows if not r["accepted"])),
                uncovered_case_ids=sorted(set(ids)-covered))


def sample_sft_trajectories(store, labels, train_case_ids, client_factory, out_dir, target_per_case=2,
                            max_attempts_per_case=6, max_total_accepted=600, seed_base=100,
                            max_cost_rmb=80., resume=True, run_config=None, *,
                            manifest_path=Path("splits/manifest.json"), workers=1):
    manifest = load_and_verify_manifest(manifest_path)
    ids = sorted(train_case_ids)
    if (not ids or len(set(ids)) != len(ids) or not set(ids) <= set(manifest.splits["train"])
            or any(labels[c].case_id != c for c in ids)):
        raise ValueError("expected unique train cases with matching labels")
    if (not isfinite(max_cost_rmb) or max_cost_rmb < 0 or min(target_per_case, max_attempts_per_case) < 1
            or (max_total_accepted is not None and max_total_accepted < 1)
            or type(workers) is not int or workers < 1):
        raise ValueError("invalid sampling limits")
    tok = local_qwen_tokenizer()
    clients = {k: client_factory(seed_base+k) for k in range(max_attempts_per_case)}
    identities = [_client_identity(c) for c in clients.values()]
    mock = all(i["mode"] == "mock" for i in identities)
    config = dict(version=1, split="train", manifest_sha256=manifest.sha256, case_ids=ids,
                  seed_base=seed_base, target_per_case=target_per_case, max_attempts_per_case=max_attempts_per_case,
                  max_total_accepted=max_total_accepted, clients=identities, parameters=run_config or {},
                  tokenizer="native" if tok is not None else "estimated_tokens_with_margin")
    fingerprint = sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    cfg, pending, attempts, accepted = (out/n for n in ("run_config.json","pending.json","attempts.jsonl","accepted.jsonl"))
    with _writer_lock(out):
        if cfg.exists():
            if not resume or json.loads(cfg.read_bytes()) != config:
                raise ValueError("sampling config mismatch or resume disabled")
        elif any(p.exists() for p in (pending, attempts, accepted)):
            raise ValueError("missing sampling config")
        else:
            _atomic_json(cfg, config)
        attempts.touch(exist_ok=True)
        accepted.touch(exist_ok=True)
        logs, examples = _read(attempts), _read(accepted)

        def validate(key, row):
            if (key[0] not in ids or not 0 <= key[1] < max_attempts_per_case or
                    row["run_fingerprint"] != fingerprint or row["seed"] != seed_base + key[1]):
                raise ValueError("journal outside sampling config")

        def finish(receipt):
            key = receipt["case_id"], receipt["attempt"]
            row = receipt["row"]
            validate(key, row)
            if (row["case_id"], row["attempt"]) != key:
                raise ValueError("receipt key mismatch")
            example = receipt["example"]
            if row["accepted"] != (example is not None):
                raise ValueError("receipt missing accepted trajectory")
            if example is not None:
                if (example["case_id"], example["attempt"]) != key:
                    raise ValueError("accepted key mismatch")
                validate(key, example)
                _append(accepted, examples, example)
            _append(attempts, logs, row)
            if not row["cost_complete"] or row["unknown_usage_attempts"]:
                raise UnknownSpendError("incomplete provider usage; reconcile before resume")
            pending.unlink()

        for journal in (logs, examples):
            for key, row in journal.items():
                validate(key, row)
        if pending.exists():
            receipt = json.loads(pending.read_bytes())
            if receipt["run_fingerprint"] != fingerprint:
                raise ValueError("pending config mismatch")
            if "row" in receipt:
                finish(receipt)
            elif "in_flight" in receipt:
                unresolved = [item for item in receipt["in_flight"]
                              if (item["case_id"], item["attempt"]) not in logs]
                if unresolved and not mock:
                    raise UnknownSpendError("unresolved provider request; reconcile before resume")
                pending.unlink()
            elif not mock:
                raise UnknownSpendError("unresolved provider request; reconcile before resume")
            else:
                pending.unlink()
        if any(not r["cost_complete"] or r["unknown_usage_attempts"] for r in logs.values()):
            raise UnknownSpendError("unresolved provider usage")
        if {k for k,v in logs.items() if v["accepted"]} != examples.keys():
            raise ValueError("inconsistent sampling journals")
        if workers == 1:
            for cid in ids:
                gt = labels[cid]
                for k, client in clients.items():
                    if (sum(key[0] == cid for key in examples) >= target_per_case or
                            (max_total_accepted is not None and len(examples) >= max_total_accepted)):
                        break
                    if (cid,k) in logs:
                        continue
                    spent = fsum(r["cost_rmb"] for r in logs.values())
                    if spent >= max_cost_rmb:
                        raise BudgetExceededError(f"spent {spent} RMB; stopped before next attempt")
                    intent = dict(case_id=cid, attempt=k, seed=seed_base+k, run_fingerprint=fingerprint)
                    _atomic_json(pending, intent)
                    try:
                        run = run_single_agent_episode(store, cid, client)
                        if run.case_id != cid or not isfinite(run.cost_rmb) or run.cost_rmb < 0:
                            raise ValueError("invalid episode identity or cost")
                        ok, why = check_sft_acceptance(run, gt, tokenizer=tok)
                        score = score_trajectory(run.report, run.tool_calls, gt)
                        common = dict(**intent, dataset=gt.dataset, system=gt.system, fault_type=gt.fault_type,
                                      fault_group=gt.fault_group)
                        row = dict(**common, accepted=ok, reason=why, service_hit=score.service_hit,
                                   evidence_valid=score.evidence_valid, tool_error_count=sum(c.status=="error" for c in run.tool_calls),
                                   thinking_leaks=run.thinking_leaks, prompt_tokens=run.prompt_tokens,
                                   completion_tokens=run.completion_tokens, cost_rmb=run.cost_rmb,
                                   cost_complete=run.metadata.get("cost_complete", True),
                                   unknown_usage_attempts=run.metadata.get("unknown_usage_attempts", 0))
                        ex = dict(**common, messages=normalized(run.messages), tool_call_count=len(run.tool_calls),
                                  score_total=score.total) if ok else None
                        receipt = dict(**intent, row=row, example=ex)
                        _atomic_json(pending, receipt)
                    except Exception as exc:
                        if mock:
                            raise
                        raise UnknownSpendError("provider request requires reconciliation") from exc
                    finish(receipt)
        else:
            lock = Lock()
            stop = Event()
            in_flight = {}
            first_error = []

            def _sync_pending():
                if in_flight:
                    _atomic_json(pending, {"run_fingerprint": fingerprint, "in_flight": list(in_flight.values())})
                elif pending.exists():
                    pending.unlink()

            def _run_case(cid):
                gt = labels[cid]
                for k, client in clients.items():
                    if stop.is_set():
                        return
                    intent = dict(case_id=cid, attempt=k, seed=seed_base+k, run_fingerprint=fingerprint)
                    with lock:
                        if stop.is_set():
                            return
                        if (sum(key[0] == cid for key in examples) >= target_per_case or
                                (max_total_accepted is not None and len(examples) >= max_total_accepted)):
                            return
                        if (cid, k) in logs:
                            continue
                        spent = fsum(r["cost_rmb"] for r in logs.values())
                        if spent >= max_cost_rmb:
                            first_error.append(BudgetExceededError(f"spent {spent} RMB; stopped before next attempt"))
                            stop.set()
                            return
                        in_flight[cid, k] = intent
                        _sync_pending()
                    try:
                        run = run_single_agent_episode(store, cid, client)
                        if run.case_id != cid or not isfinite(run.cost_rmb) or run.cost_rmb < 0:
                            raise ValueError("invalid episode identity or cost")
                    except Exception as exc:
                        with lock:
                            first_error.append(exc if mock else UnknownSpendError("provider request requires reconciliation"))
                            stop.set()
                        return
                    with lock:
                        ok, why = check_sft_acceptance(run, gt, tokenizer=tok)
                        score = score_trajectory(run.report, run.tool_calls, gt)
                        common = dict(**intent, dataset=gt.dataset, system=gt.system, fault_type=gt.fault_type,
                                      fault_group=gt.fault_group)
                        row = dict(**common, accepted=ok, reason=why, service_hit=score.service_hit,
                                   evidence_valid=score.evidence_valid, tool_error_count=sum(c.status=="error" for c in run.tool_calls),
                                   thinking_leaks=run.thinking_leaks, prompt_tokens=run.prompt_tokens,
                                   completion_tokens=run.completion_tokens, cost_rmb=run.cost_rmb,
                                   cost_complete=run.metadata.get("cost_complete", True),
                                   unknown_usage_attempts=run.metadata.get("unknown_usage_attempts", 0))
                        if ok and (max_total_accepted is None or len(examples) < max_total_accepted):
                            ex = dict(**common, messages=normalized(run.messages), tool_call_count=len(run.tool_calls),
                                      score_total=score.total)
                            _append(accepted, examples, ex)
                        elif ok:
                            row["accepted"] = False
                            row["reason"] = "global_cap_reached"
                        _append(attempts, logs, row)
                        in_flight.pop((cid, k), None)
                        _sync_pending()
                        if not row["cost_complete"] or row["unknown_usage_attempts"]:
                            first_error.append(UnknownSpendError("incomplete provider usage; reconcile before resume"))
                            stop.set()
                            return

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_run_case, ids))
            if first_error:
                raise first_error[0]
        report = {"overall": _coverage(ids, list(logs.values()))}
        for name, field in [("by_dataset", lambda g:g.dataset), ("by_fault_type", lambda g:f"{g.dataset}::{g.fault_type}")]:
            groups = {}
            for cid in ids:
                groups.setdefault(field(labels[cid]), set()).add(cid)
            report[name] = {g:_coverage(cs, [r for r in logs.values() if r["case_id"] in cs]) for g,cs in groups.items()}
        _atomic_json(out/"coverage_report.json", report)
        return report
