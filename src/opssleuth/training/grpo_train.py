"""Train-only multi-turn GRPO; CUDA and TRL are imported only on explicit GPU runs."""
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import groupby
import json
from math import isclose, isfinite
import os
from pathlib import Path
from statistics import fmean, pstdev
from time import monotonic

from opssleuth.agents.single_agent import local_qwen_tokenizer
from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.eval.mock_policy import _call, _report
from opssleuth.eval.runner import _atomic_json, _writer_lock
from opssleuth.eval.scorer import score_trajectory
from opssleuth.telemetry.cache_io import read_subset
from opssleuth.tools.truncation import estimate_tokens
from opssleuth.training.env import OpsSleuthRolloutEnv
from opssleuth.training.episode import SYSTEM
from opssleuth.training.gpu_smoke import _ToolResamplingGate, _check_gpu_hardware, _device_peak, _episode_tool_count
from opssleuth.training.production_schemas import production_schemas
from opssleuth.training.prompt_formatter import PromptFormatter
from opssleuth.training.sft_train import _model_tokenizer, merge_lora_adapter
from opssleuth.training.smoke import FixtureTokenizer, TRLTools, check_rollout_masks, tool_schemas


def build_grpo_dataset_rows(manifest_path, selected_cases=None, num_epochs=2, seed=42):
    manifest=load_and_verify_manifest(manifest_path)
    train=set(manifest.splits["train"])
    ids=sorted(train)
    if selected_cases is not None:
        spec=json.loads(Path(selected_cases).read_bytes())
        if (spec.get("version")!=1 or spec.get("split")!="train" or
                spec.get("manifest_sha256")!=manifest.sha256):
            raise ValueError("selection does not match verified train manifest")
        ids=sorted(spec["selected_case_ids"])
    if not ids or len(set(ids))!=len(ids) or not set(ids)<=train or len(ids)>100000 or num_epochs<1:
        raise ValueError("expected distinct nonempty train cases and positive epochs")
    return [dict(case_id=cid,seed=seed+ep*100000+i,epoch=ep,
                 prompt=[dict(role="system",content=SYSTEM),dict(role="user",content="")])
            for ep in range(num_epochs) for i,cid in enumerate(ids)]


def wall_time_exceeded(elapsed, max_wall_minutes):
    if not isfinite(max_wall_minutes) or max_wall_minutes<=0:
        raise ValueError("positive finite wall time required")
    return elapsed>=60*max_wall_minutes


class StepMetricsTracker:
    def __init__(self,path):
        self.path=Path(path)

    def record(self,step,rows,elapsed_sec,**extra):
        if not rows or not isfinite(elapsed_sec) or elapsed_sec<=0:
            raise ValueError("empty step or invalid elapsed time")
        groups=defaultdict(list)
        for r in rows:
            if (not 0<r["trajectory_tokens"]<6000 or not 0<=r["max_tool_content_tokens"]<=350
                    or not r["token_id_parity"] or not r["tool_tokens_masked"] or not isfinite(r["reward"])):
                raise ValueError("rollout token, loss-mask or reward gate failed")
            groups[r["case_id"],r["seed"]].append(r["reward"])
        def mean(key):
            return fmean(r[key] for r in rows)
        result=dict(step=step,n_episodes=len(rows),distinct_cases=len({r["case_id"] for r in rows}),
                    mean_reward=mean("reward"),reward_std=pstdev(r["reward"] for r in rows),
                    zero_variance_group_ratio=fmean(len({round(v,6) for v in group})==1 for group in groups.values()),
                    format_ok_rate=mean("format_ok"),service_hit_rate=mean("service_hit"),
                    evidence_valid_rate=mean("evidence_valid"),abstention_rate=mean("abstained"),
                    mean_trajectory_tokens=mean("trajectory_tokens"),max_trajectory_tokens=max(r["trajectory_tokens"] for r in rows),
                    mean_tool_calls=mean("tool_calls"),max_tool_calls=max(r["tool_calls"] for r in rows),
                    max_tool_content_tokens=max(r["max_tool_content_tokens"] for r in rows),token_id_parity=True,
                    tool_tokens_masked=True,elapsed_sec=elapsed_sec,trajectories_per_hour=3600*len(rows)/elapsed_sec,**extra)
        with self.path.open("a",encoding="utf-8") as dest:
            dest.write(json.dumps(result,allow_nan=False)+"\n")
            dest.flush()
            os.fsync(dest.fileno())
        return result


def _score_row(env, seed):
    score=score_trajectory(env.report,env.tool_calls,env.effective_gt)
    return dict(case_id=env.effective_gt.case_id,seed=seed,reward=score.total,format_ok=score.format_ok,
                service_hit=score.service_hit,evidence_valid=score.evidence_valid,
                abstained=bool(env.report and env.report.status=="insufficient_evidence"))


def _dry(args,rows,store,labels,tracker):
    tok=FixtureTokenizer(compact_schemas=True) if args.synthetic_tokenizer else local_qwen_tokenizer()
    if tok is None:
        raise ValueError("local Qwen tokenizer unavailable; select --synthetic-tokenizer for fixture checks")
    fmt=PromptFormatter(SYSTEM,production_schemas())
    start=monotonic()
    samples=[]
    for row in rows:
        for i in range(args.num_generations):
            env=OpsSleuthRolloutEnv(store,labels,anonymize_prob=.5)
            env.reset(row["case_id"],seed=row["seed"])
            env.apply_turn(_call("detect_anomalies",top_k=1))
            last=env.messages[-1]
            ranked=json.loads(last["content"]).get("anomalies",[])
            env.apply_turn(_report(ranked[0] if ranked and i%2==0 else None,last["tool_call_id"]))
            ids,mask=env.token_trajectory(fmt,tok)
            native=tok.apply_chat_template([{"role":"system","content":SYSTEM},*fmt.from_langgraph_messages(env.messages)],
                    tools=production_schemas(),tokenize=True,enable_thinking=False,add_generation_prompt=False,return_dict=False)
            masked=True
            sizes=[]
            for j,m in enumerate(env.messages):
                if m["role"]=="tool":
                    lo=len(fmt.format_messages(env.messages[:j],tok))
                    hi=len(fmt.format_messages(env.messages[:j+1],tok))
                    masked &= hi>lo and not any(mask[lo:hi])
                    sizes.append(estimate_tokens(m["content"]) if args.synthetic_tokenizer else
                                 len(tok.encode(m["content"],add_special_tokens=False)))
            if not env.terminated or not any(mask):
                raise ValueError("incomplete dry rollout")
            samples.append(dict(**_score_row(env,row["seed"]),trajectory_tokens=len(ids),
                           token_id_parity=ids==list(native),tool_tokens_masked=masked,
                           max_tool_content_tokens=max(sizes),tool_calls=len(env.tool_calls)))
    metrics=tracker.record(0,samples,monotonic()-start)
    return dict(**metrics,mode="dry-run",split="train",gpu_update_steps=0,
                tokenizer="fixture" if args.synthetic_tokenizer else "native_qwen3")


def check_visible_tool_results(messages, env_messages):
    """Native TRL may discard an executed suffix. Never score unpublished env evidence.

    Extra native errors (invalid calls, or calls after termination) need not have
    a corresponding environment entry.
    """
    visible=iter((m.get("name"),m["content"]) for m in messages if m["role"]=="tool")
    for m in env_messages:
        if m["role"]=="tool" and (m.get("name"),m["content"]) not in visible:
            raise ValueError("unpublished environment tool result")


def _gpu(args,rows,store,labels,tracker):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    if version("trl")!="1.19.0":
        raise RuntimeError("expected TRL 1.19.0")
    if int(os.getenv("WORLD_SIZE","1"))!=1 or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("single BF16 GPU required")
    props=torch.cuda.get_device_properties(0)
    _check_gpu_hardware(props.name,props.total_memory,args.allow_any_24gb_gpu)
    tok=_model_tokenizer(args.model,args.trl_templates_dir)
    def factory():
        return TRLTools(OpsSleuthRolloutEnv(store,labels,anonymize_prob=.5,max_turns=8))
    schemas=production_schemas()
    if tool_schemas(factory(),True)!=schemas:
        raise ValueError("native GRPO tools differ from serving schemas")
    fmt=PromptFormatter(SYSTEM,schemas)
    g=args.num_generations
    collected=[]
    steps=[]
    total=0
    start=last_step=monotonic()

    class CheckedTrainer(_ToolResamplingGate,GRPOTrainer):
        def _generate(self,prompts):
            self._turn=0
            expected=[fmt.format_messages(p,tok,add_generation_prompt=True) for p in prompts]
            if any(len(p)+self.max_completion_length>=6000 for p in expected):
                raise ValueError("generation could exceed context budget")
            batch=super()._generate(prompts)
            prompt_ids,ids,masks,completions=batch[:4]
            if expected!=prompt_ids:
                raise ValueError("native prompt ID mismatch")
            check_rollout_masks(ids,masks,completions)
            self.checked=[]
            for p,seq,mask,msgs,proxy in zip(prompt_ids,ids,masks,completions,self.environments,strict=True):
                check_visible_tool_results(msgs,proxy._env.messages)
                _episode_tool_count(msgs)  # enforces the eight-turn limit
                zero=[[token for token,_ in span] for bit,span in groupby(zip(seq,mask,strict=True),lambda t:t[1]) if bit==0]
                suffixes=[]
                lengths=[]
                for tool,span in groupby(msgs,lambda m:m["role"]=="tool"):
                    if tool:
                        messages=list(span)
                        suffixes.append(GRPOTrainer._get_tool_suffix_ids(self,messages))
                        lengths.extend(len(tok.encode(m["content"],add_special_tokens=False)) for m in messages)
                if zero!=suffixes or max(lengths,default=0)>350 or len(p)+len(seq)>=6000:
                    raise ValueError("native suffix mask or token budget mismatch")
                self.checked.append(dict(trajectory_tokens=len(p)+len(seq),tool_calls=sum(len(m.get('tool_calls') or []) for m in msgs),
                    max_tool_content_tokens=max(lengths,default=0),tool_tokens_masked=True,token_id_parity=True))
            return batch

        def _calculate_rewards(self,inputs,prompts,completions,completion_ids_list):
            values=super()._calculate_rewards(inputs,prompts,completions,completion_ids_list)
            if tuple(values.shape)!=(len(inputs),1):
                raise ValueError("expected one environment reward per completion")
            for row,proxy,check,num in zip(inputs,self.environments,self.checked,values[:,0].tolist(),strict=True):
                item=_score_row(proxy._env,row["seed"])
                if item["case_id"]!=row["case_id"] or not isclose(item["reward"],num,abs_tol=1e-6):
                    raise ValueError("environment and trainer reward disagree")
                collected.append(item|check)
            return values

    class Observe(TrainerCallback):
        def on_step_end(self,args_,state,control,**kwargs):
            nonlocal total,last_step
            now=monotonic()
            counts=Counter((r["case_id"],r["seed"]) for r in collected)
            if not counts or any(n%g for n in counts.values()):
                raise ValueError("incomplete generation group")
            # TRL owns entropy and KL calculations; missing measurements stay null.
            native=trainer._metrics["train"]
            def metric(key):
                return float(native[key][-1]) if native.get(key) else None
            steps.append(tracker.record(state.global_step,collected,now-last_step,entropy=metric("entropy"),
                kl=metric("kl"),peak_vram_mb=peak["bytes"]/2**20))
            total+=len(collected)
            collected.clear()
            last_step=now
            if wall_time_exceeded(now-start,args.max_wall_minutes):
                control.should_save=control.should_training_stop=True
            return control

    config=GRPOConfig(output_dir=str(args.out_dir/"trainer"),num_train_epochs=1,shuffle_dataset=False,
        per_device_train_batch_size=1,gradient_accumulation_steps=args.grad_accum or 4*g,generation_batch_size=g,
        num_generations=g,loss_type="dr_grpo",beta=args.beta,bf16=True,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},model_init_kwargs={"dtype":"bfloat16"},
        use_vllm=True,vllm_mode="colocate",vllm_enable_sleep_mode=True,vllm_gpu_memory_utilization=args.vllm_gpu_util,
        vllm_max_model_length=5999,max_completion_length=4096,max_tool_calling_iterations=8,
        chat_template_kwargs={"enable_thinking":False},learning_rate=args.lr,save_strategy="steps",
        save_steps=args.save_steps,logging_steps=1,report_to="none",remove_unused_columns=False,
        seed=args.seed,data_seed=args.seed)
    lora=LoraConfig(r=32,lora_alpha=64,target_modules="all-linear",bias="none",task_type="CAUSAL_LM")
    with _device_peak(torch) as peak:
        trainer=CheckedTrainer(model=args.model,processing_class=tok,args=config,peft_config=lora,
            train_dataset=Dataset.from_list(rows),environment_factory=factory,callbacks=[Observe()])
        trainer.train()
        trainer.save_model(str(args.out_dir/"final_adapter"))
        tok.save_pretrained(args.out_dir/"final_adapter")
    report=dict(mode="gpu",split="train",model=args.model,total_steps=trainer.state.global_step,
                total_trajectories=total,elapsed_seconds=monotonic()-start,peak_vram_mb=peak["bytes"]/2**20,
                final_metrics=steps[-1])
    if args.merge_out_dir:
        merge_lora_adapter(args.model,args.out_dir/"final_adapter",args.merge_out_dir,args.trl_templates_dir)
    return report


def run_grpo_train(args):
    wall_time_exceeded(0,args.max_wall_minutes)
    if args.gpu and (not args.model or args.synthetic_tokenizer):
        raise ValueError("GPU training requires a merged SFT checkpoint and its native tokenizer")
    if args.num_generations<2 or (args.grad_accum is not None and
            (args.grad_accum<args.num_generations or args.grad_accum%args.num_generations)):
        raise ValueError("gradient accumulation must contain complete generation groups")
    rows=build_grpo_dataset_rows(args.manifest,args.selected_cases,args.num_epochs,args.seed)
    if args.gpu and args.selected_cases and json.loads(args.selected_cases.read_bytes()).get("mode")=="mock":
        raise ValueError("GPU training requires a real SFT difficulty filter, not mock selection")
    if not args.gpu:
        rows=[r for r in rows if r["epoch"]==0][:10]
    store,labels=read_subset(args.cache_dir,sorted({r["case_id"] for r in rows}))
    out=args.out_dir
    out.mkdir(parents=True,exist_ok=True)
    with _writer_lock(out):
        tracker=StepMetricsTracker(out/"metrics.jsonl")
        if tracker.path.exists() or (out/"trainer").exists() or (out/"final_adapter").exists():
            raise ValueError("use a fresh GRPO output directory")
        report=(_gpu if args.gpu else _dry)(args,rows,store,labels,tracker)
        report.update(manifest_sha256=load_and_verify_manifest(args.manifest).sha256,
                      selected_checkpoint_id=json.loads(args.selected_cases.read_bytes()).get("checkpoint_id")
                      if args.selected_cases else None)
        _atomic_json(out/("grpo_train_report.json" if args.gpu else "grpo_dry_run_report.json"),report)
        return report
