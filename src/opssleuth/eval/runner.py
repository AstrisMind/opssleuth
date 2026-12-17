"""Resumable single-writer evaluation; durable episode intent protects against duplicate charges."""
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
from statistics import fmean
from typing import get_args

import numpy as np

from opssleuth.agents.fixed_sop import run_fixed_sop_episode
from opssleuth.agents.llm_client import ChatModelClient, OpenAICompatChatClient, ScriptedChatClient
from opssleuth.agents.multi_agent import run_multi_agent_episode
from opssleuth.agents.single_agent import run_single_agent_episode
from opssleuth.eval.baselines import run_anomaly_top1_baseline
from opssleuth.eval.stats import cluster_bootstrap_ci, is_cascade_upstream_error, paired_cluster_bootstrap_diff
from opssleuth.observability.langfuse_tracer import LangfuseTracer
from opssleuth.observability.replay import (
    FailureCategory, append_episode_jsonl, build_episode_record, load_episodes_jsonl,
)
from opssleuth.schemas import CaseGroundTruth
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.telemetry.windows import default_windows


class BudgetExceededError(RuntimeError):
    """The known cumulative spend has reached the between-episode stopping threshold."""


class UnknownSpendError(RuntimeError):
    """A potentially billed attempt must be reconciled before sending more requests."""


def _atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


@contextmanager
def _writer_lock(out):
    """OS releases this lock if a process dies, unlike a stale PID or sentinel file."""
    with (out / ".writer.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"another writer holds the evaluation directory: {out}") from exc
        yield


def _client_identity(client):
    info = {"class": f"{type(client).__module__}.{type(client).__qualname__}"}
    if isinstance(client, OpenAICompatChatClient):
        info.update(mode="live", model=client.model, endpoint_sha256=sha256(client.base_url.encode()).hexdigest(),
                    prompt_price=client.price_per_1m_prompt_rmb, completion_price=client.price_per_1m_completion_rmb,
                    temperature=client.temperature, seed=client.seed)
    elif isinstance(client, ScriptedChatClient):
        fn = client.script_fn
        info.update(mode="mock", script=f"{fn.__module__}.{fn.__qualname__}")
    else:
        info["mode"] = "custom"
    return info


def _summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.case_id].append(r)
    agents, baseline = [], []
    for cid, seeds in groups.items():
        paired = dict(case_id=cid, fault_group=seeds[0].fault_group)
        agents.append(dict(**paired, ac1=fmean(r.ac1 for r in seeds)))
        baseline.append(dict(**paired, ac1=seeds[0].metadata["baseline_ac1"]))
    mean, lo, hi = cluster_bootstrap_ci(agents, "ac1")
    answered = [r for r in rows if r.status == "diagnosed"]
    re2 = [r for r in rows if r.dataset == "RE2"]
    total = fsum(r.cost_rmb for r in rows)
    counts = Counter(r.failure_category for r in rows)
    latency = np.quantile([r.latency_ms for r in rows], [.5, .95]).tolist()
    return {"n_cases": len(groups), "n_episodes": len(rows), "ac1": mean, "ac1_ci95": [lo, hi],
            "ac3": fmean(r.ac3 for r in rows),
            "re2_fault_type_acc": fmean(r.fault_type_hit for r in re2) if re2 else None,
            "coverage_rate": len(answered) / len(rows),
            "answered_ac1": fmean(r.ac1 for r in answered) if answered else None,
            "abstention_rate": fmean(r.status == "insufficient_evidence" for r in rows),
            "abstention_accuracy": None,  # RCAEval has no adjudicated should-abstain labels.
            "cascade_upstream_error_rate": fmean(r.cascade_upstream_error for r in rows),
            "failure_breakdown": {k: counts[k] for k in get_args(FailureCategory)},
            "mean_tool_calls": fmean(r.tool_call_count for r in rows),
            "prompt_tokens": sum(r.prompt_tokens for r in rows),
            "completion_tokens": sum(r.completion_tokens for r in rows),
            "mean_total_tokens": fmean(r.prompt_tokens + r.completion_tokens for r in rows),
            "total_cost_rmb": total, "mean_cost_rmb": total / len(rows),
            "latency_p50_ms": latency[0], "latency_p95_ms": latency[1],
            "thinking_leaks": sum(r.thinking_leaks for r in rows),
            "paired_vs_0a": paired_cluster_bootstrap_diff(baseline, agents, "ac1")}


def _unknown(cid, seed, out):
    return UnknownSpendError(f"unknown spend for case_id={cid}, seed={seed}; inspect provider billing and "
                             f"reconcile the journal in {out} before retrying")


def _incomplete(row):
    return row.metadata.get("cost_complete", True) is not True or bool(row.metadata.get("unknown_usage_attempts"))


def evaluate_experiment(experiment_id: str, store: PrecomputedCaseStore, labels: dict[str, CaseGroundTruth],
                        case_ids: list[str], client_factory: Callable[[int], ChatModelClient],
                        out_dir: Path, seeds: tuple[int, ...] = (0,), max_cost_rmb: float = 30.,
                        resume: bool = True, tracer: LangfuseTracer | None = None, *, run_config: dict | None = None):
    """Use run_config for custom model/checkpoint identity or data provenance. Never pass secrets.

    max_cost_rmb is checked before each new episode; one episode can exceed the threshold.
    Refuse existing results with resume=False. Use a new directory for a new experiment.
    """
    methods = {"#1": run_fixed_sop_episode, "#2": run_single_agent_episode,
               "#3": run_multi_agent_episode, "#4": run_single_agent_episode,
               "#5": run_single_agent_episode, "#6": run_single_agent_episode}
    if experiment_id not in methods or not isfinite(max_cost_rmb) or max_cost_rmb < 0:
        raise ValueError("invalid experiment or cost limit")
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("expected nonempty unique integer seeds")
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("expected nonempty unique case IDs")
    ids = sorted(case_ids)
    if any(cid not in labels or labels[cid].case_id != cid or store.get_case(cid).case_id != cid for cid in ids):
        raise ValueError("missing/mismatched evaluation case")
    clients = {s: client_factory(s) for s in seeds}  # Construction sends no provider requests.
    identities = {str(s): _client_identity(clients[s]) for s in seeds}
    modes = {v["mode"] for v in identities.values()}
    if len(modes) != 1:
        raise ValueError("mixed client modes in one experiment")
    mode = modes.pop()
    config = dict(version=1, experiment_id=experiment_id, seeds=sorted(seeds), case_ids=ids, clients=identities,
                  parameters=run_config or {})
    config = json.loads(json.dumps(config, allow_nan=False, sort_keys=True))
    fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    out = Path(out_dir)
    out.mkdir(exist_ok=True, parents=True)
    cfg, journal, pending, summary_file = (out / name for name in (
        "run_config.json", "trajectories.jsonl", "pending.json", "summary.json"))
    with _writer_lock(out):
        if cfg.exists():
            if not resume or json.loads(cfg.read_bytes()) != config:
                raise ValueError("run config mismatch or resume disabled; use a fresh output directory")
        elif journal.exists() or pending.exists() or summary_file.exists():
            raise ValueError("existing results without run config; use a fresh output directory")
        else:
            _atomic_json(cfg, config)
        rows = load_episodes_jsonl(journal)
        keys = {(cid, s) for cid in ids for s in seeds}
        done = set()
        for row in rows:
            key = row.case_id, row.seed
            if (row.experiment_id != experiment_id or key not in keys or key in done
                    or row.metadata.get("run_fingerprint") != fingerprint):
                raise ValueError("trajectory does not match run config")
            if _incomplete(row):
                raise _unknown(*key, out)
            done.add(key)
        if pending.exists():
            p = json.loads(pending.read_bytes())
            key = p["case_id"], p["seed"]
            if key not in keys:
                raise ValueError("pending episode does not match run config")
            if key not in done and mode != "mock":
                raise _unknown(*key, out)
            pending.unlink()

        workers = max(1, int(os.environ.get("EVAL_WORKERS", "1")))
        if workers == 1:
            for cid in ids:
                todo = [s for s in seeds if (cid, s) not in done]
                if not todo:
                    continue
                pc = store.get_case(cid)
                pred = run_anomaly_top1_baseline(store, cid, *default_windows(pc.retention_window))
                gt = labels[cid]  # Labels join only downstream of the baseline; models never receive them.
                for s in todo:
                    spend = fsum(r.cost_rmb for r in rows)
                    if spend >= max_cost_rmb:
                        raise BudgetExceededError(f"spent {spend} RMB (limit {max_cost_rmb}); stopped before {cid}, seed={s}")
                    _atomic_json(pending, {"case_id": cid, "seed": s})
                    try:
                        run = methods[experiment_id](store, cid, clients[s])
                        run.metadata.update(run_fingerprint=fingerprint, mode=mode, baseline_pred=pred,
                                            baseline_ac1=int(pred == gt.root_cause_service),
                                            baseline_upstream_error=is_cascade_upstream_error(
                                                pred, gt.root_cause_service, pc.topology_edges))
                        row = build_episode_record(experiment_id, s, run, gt, pc.topology_edges)
                        append_episode_jsonl(journal, row)
                    except Exception as exc:
                        if mode == "mock":
                            raise
                        raise _unknown(cid, s, out) from exc
                    rows.append(row)
                    if _incomplete(row):
                        raise _unknown(cid, s, out)
                    pending.unlink()
                    if tracer is not None:
                        tracer.log_episode(row)
        else:
            from concurrent.futures import ThreadPoolExecutor
            from threading import Lock
            lock = Lock()
            tasks = []
            for cid in ids:
                todo = [s for s in seeds if (cid, s) not in done]
                if not todo:
                    continue
                pc = store.get_case(cid)
                pred = run_anomaly_top1_baseline(store, cid, *default_windows(pc.retention_window))
                gt = labels[cid]
                for s in todo:
                    tasks.append((cid, s, pc, pred, gt))

            def _run_one(task):
                cid, s, pc, pred, gt = task
                run = methods[experiment_id](store, cid, clients[s])
                run.metadata.update(run_fingerprint=fingerprint, mode=mode, baseline_pred=pred,
                                    baseline_ac1=int(pred == gt.root_cause_service),
                                    baseline_upstream_error=is_cascade_upstream_error(
                                        pred, gt.root_cause_service, pc.topology_edges))
                row = build_episode_record(experiment_id, s, run, gt, pc.topology_edges)
                with lock:
                    append_episode_jsonl(journal, row)
                    rows.append(row)
                    if tracer is not None:
                        tracer.log_episode(row)
                if _incomplete(row):
                    raise _unknown(cid, s, out)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for fut in [pool.submit(_run_one, t) for t in tasks]:
                    fut.result()
        if tracer is not None:
            tracer.flush()
        datasets = sorted({r.dataset for r in rows})
        summary = {"experiment_id": experiment_id, "mode": mode, "split": config["parameters"].get("split"),
                   "seeds": sorted(seeds), "run_fingerprint": fingerprint,
                   "token_accounting": "offline estimates" if mode == "mock" else
                                       ("provider usage" if mode == "live" else "custom client usage"),
                   "abstention_accuracy_note": "Unavailable: ground truth does not identify when to abstain.",
                   "overall": _summarize(rows),
                   "by_dataset": {ds: _summarize([r for r in rows if r.dataset == ds]) for ds in datasets}}
        _atomic_json(summary_file, summary)
        return summary
