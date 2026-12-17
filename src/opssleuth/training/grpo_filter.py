"""Measure grounded hits for independent samples from one frozen #5 policy."""
import json
import os
from hashlib import sha256
from math import fsum, isfinite
from pathlib import Path
from statistics import fmean, pstdev

from opssleuth.agents.single_agent import run_single_agent_episode
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.runner import BudgetExceededError, UnknownSpendError, _atomic_json, _client_identity, _writer_lock
from opssleuth.eval.scorer import score_trajectory
from opssleuth.training.sft_sampling import _append, _read


def _summary(cases):
    return dict(n_train_cases=len(cases), n_selected=sum(c["selected"] for c in cases),
                selected_ratio=fmean(c["selected"] for c in cases),
                zero_variance_ratio=fmean(c["is_zero_variance"] for c in cases),
                mean_hit_rate=fmean(c["hit_rate"] for c in cases))


def filter_grpo_cases(store, labels, train_case_ids, client_factory, out_dir, *, manifest_path=Path("splits/manifest.json"),
                      checkpoint_id=None, k_samples=8, min_hits=1, max_hits=6, seed=0, max_cost_rmb=80.,
                      resume=True, allow_empty=False, run_config=None):
    m = load_and_verify_manifest(manifest_path)
    ids = sorted(train_case_ids)
    if (not ids or len(set(ids)) != len(ids) or not set(ids) <= set(m.splits["train"])
            or any(labels[c].case_id != c for c in ids)):
        raise ValueError("expected unique train cases with matching labels")
    if not (0 <= min_hits <= max_hits <= k_samples and k_samples > 0 and isfinite(max_cost_rmb) and max_cost_rmb >= 0):
        raise ValueError("invalid filter bounds or budget")
    clients = [client_factory(seed+i) for i in range(k_samples)]
    identities = [_client_identity(c) for c in clients]
    mock = all(c["mode"]=="mock" for c in identities)
    config = dict(version=1, split="train", manifest_sha256=m.sha256, checkpoint_id=checkpoint_id,
                  k_samples=k_samples, min_hits=min_hits, max_hits=max_hits, seed=seed, clients=identities,
                  case_ids=ids, parameters=run_config or {})
    fp = sha256(json.dumps(config,sort_keys=True,allow_nan=False).encode()).hexdigest()
    out=Path(out_dir)
    out.mkdir(exist_ok=True,parents=True)
    cfg,pending,journal,result=(out/n for n in ("run_config.json","pending.json","rollouts.jsonl","grpo_selected_cases.json"))
    with _writer_lock(out):
        if cfg.exists():
            if not resume or json.loads(cfg.read_bytes()) != config:
                raise ValueError("filter config mismatch or resume disabled")
        elif any(p.exists() for p in (pending,journal,result)):
            raise ValueError("missing filter config")
        else:
            _atomic_json(cfg,config)
        rows=_read(journal)
        for (cid,i),r in rows.items():
            if (cid not in ids or not 0 <= i < k_samples or r["sample_idx"]!=i or r["seed"]!=seed+i
                    or r["run_fingerprint"]!=fp):
                raise ValueError("journal does not match config")
            if not r["cost_complete"] or r["unknown_usage_attempts"]:
                raise UnknownSpendError("unknown provider usage")
        if pending.exists():
            intent=json.loads(pending.read_bytes())
            if intent["run_fingerprint"]!=fp:
                raise ValueError("pending config mismatch")
            if (intent["case_id"],intent["sample_idx"]) not in rows and not mock:
                raise UnknownSpendError("unresolved provider request; reconcile before retry")
            pending.unlink()
        spent=fsum(r["cost_rmb"] for r in rows.values())
        workers=max(1,int(os.environ.get("GRPO_FILTER_WORKERS","1")))
        if workers==1:
            for cid in ids:
                for i,client in enumerate(clients):
                    if (cid,i) in rows:
                        continue
                    if spent >= max_cost_rmb:
                        raise BudgetExceededError(f"spent {spent} RMB; stopped before next sample")
                    intent=dict(case_id=cid, attempt=i, sample_idx=i, seed=seed+i, run_fingerprint=fp)
                    _atomic_json(pending,intent)
                    try:
                        run=run_single_agent_episode(store,cid,client)
                        if run.case_id!=cid or not isfinite(run.cost_rmb) or run.cost_rmb<0:
                            raise ValueError("invalid episode identity or cost")
                        score=score_trajectory(run.report,run.tool_calls,labels[cid])
                        row=dict(**intent, hit=score.service_hit and score.evidence_valid, reward=score.total,
                                 cost_rmb=run.cost_rmb, cost_complete=run.metadata.get("cost_complete",True),
                                 unknown_usage_attempts=run.metadata.get("unknown_usage_attempts",0))
                        _append(journal,rows,row)
                    except Exception as exc:
                        if mock:
                            raise
                        raise UnknownSpendError("provider request requires reconciliation") from exc
                    if not row["cost_complete"] or row["unknown_usage_attempts"]:
                        raise UnknownSpendError("unknown provider usage")
                    pending.unlink()
                    spent=fsum((spent,run.cost_rmb))
        else:
            from concurrent.futures import ThreadPoolExecutor
            from threading import Lock
            lock=Lock()
            tasks=[(cid,i,client) for cid in ids for i,client in enumerate(clients) if (cid,i) not in rows]

            def _run_sample(task):
                nonlocal spent
                cid,i,client=task
                intent=dict(case_id=cid, attempt=i, sample_idx=i, seed=seed+i, run_fingerprint=fp)
                run=run_single_agent_episode(store,cid,client)
                if run.case_id!=cid or not isfinite(run.cost_rmb) or run.cost_rmb<0:
                    raise ValueError("invalid episode identity or cost")
                score=score_trajectory(run.report,run.tool_calls,labels[cid])
                row=dict(**intent, hit=score.service_hit and score.evidence_valid, reward=score.total,
                         cost_rmb=run.cost_rmb, cost_complete=run.metadata.get("cost_complete",True),
                         unknown_usage_attempts=run.metadata.get("unknown_usage_attempts",0))
                if not row["cost_complete"] or row["unknown_usage_attempts"]:
                    raise UnknownSpendError("unknown provider usage")
                with lock:
                    _append(journal,rows,row)
                    spent=fsum((spent,run.cost_rmb))

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for fut in [pool.submit(_run_sample,t) for t in tasks]:
                    fut.result()
        per={}
        for cid in ids:
            samples=[rows[cid,i] for i in range(k_samples)]
            hits=sum(r["hit"] for r in samples)
            rewards=[r["reward"] for r in samples]
            per[cid]=dict(n_hits=hits,k_samples=k_samples,hit_rate=hits/k_samples,rewards=rewards,
                          reward_std=pstdev(rewards), is_zero_variance=len(set(round(v,6) for v in rewards))==1,
                          selected=min_hits<=hits<=max_hits,dataset=labels[cid].dataset,fault_type=labels[cid].fault_type)
        summary=_summary(list(per.values()))
        for name,field in [("by_dataset",lambda c:c["dataset"]),("by_fault_type",lambda c:f"{c['dataset']}::{c['fault_type']}")]:
            groups={}
            for c in per.values():
                groups.setdefault(field(c),[]).append(c)
            summary[name]={k:_summary(v) for k,v in groups.items()}
        report={k:config[k] for k in ("version","split","manifest_sha256","checkpoint_id","k_samples","min_hits","max_hits")}
        report.update(mode="mock" if mock else "policy",selected_case_ids=[c for c in ids if per[c]["selected"]],
                      dropped_too_hard_ids=[c for c in ids if per[c]["n_hits"]<min_hits],
                      dropped_too_easy_ids=[c for c in ids if per[c]["n_hits"]>max_hits],
                      summary=summary,per_case=per,total_cost_rmb=spent)
        _atomic_json(result,report)
        if not report["selected_case_ids"] and not allow_empty:
            raise ValueError("zero cases passed difficulty filter; inspect SFT checkpoint")
        return report
