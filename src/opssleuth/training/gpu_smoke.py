"""Opt-in, single-4090 GRPO smoke. No CUDA/accelerator imports on the CPU path."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from importlib.metadata import version
from itertools import groupby
from math import isfinite
import os
from threading import Event, Thread
from time import perf_counter

from .env import OpsSleuthRolloutEnv
from .prompt_formatter import PromptFormatter
from .smoke import SYSTEM, TRLTools, check_rollout_masks, inputs, tool_schemas


@contextmanager
def _device_peak(torch):
    """Sample whole-device usage, including vLLM. Allocator counters alone omit external CUDA memory."""
    device = torch.cuda.current_device()
    nvml = None
    try:
        import pynvml
        pynvml.nvmlInit()
        nvml = pynvml
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        handle = nvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        def used():
            return nvml.nvmlDeviceGetMemoryInfo(handle).used
        used()  # Driver/UUID compatibility probe before starting the thread.
        method = "NVML device.used"
    except Exception:  # Includes pynvml.NVMLError (not a RuntimeError).
        if nvml is not None:
            nvml.nvmlShutdown()
            nvml = None
        def used():
            free, total = torch.cuda.mem_get_info(device)
            return total - free
        method = "CUDA device total minus free"

    state = {"bytes": int(used()), "source": method, "poll_seconds": .05}
    errors, done = [], Event()
    def sample():
        try:
            while not done.wait(state["poll_seconds"]):
                state["bytes"] = max(state["bytes"], int(used()))
        except Exception as exc:
            errors.append(exc)
    thread = Thread(target=sample, daemon=True, name="device-vram-sampler")
    torch.cuda.reset_peak_memory_stats(device)
    thread.start()
    try:
        yield state
    finally:
        done.set()
        thread.join()
        try:
            state["bytes"] = max(state["bytes"], int(used()), torch.cuda.max_memory_reserved(device))
        finally:
            if nvml is not None:
                nvml.nvmlShutdown()
        if errors:
            raise RuntimeError("whole-device VRAM sampler failed") from errors[0]


def run_gpu(args, tokenizer) -> dict:
    """Train only on manifest-selected train rows; fail a gate rather than emit a success report."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    if version("trl") != "1.19.0":
        raise RuntimeError("GPU instrumentation expects TRL 1.19.0; revalidate the native rollout contract")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        raise RuntimeError("this single-device smoke requires exactly one visible CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    if "4090" not in props.name or not 23 <= props.total_memory / 2**30 <= 25:
        raise RuntimeError("hardware gate requires a 24 GiB RTX 4090")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required")
    if not 10 <= args.cases <= 20 or args.loss_type != "dr_grpo":
        raise ValueError("require 10–20 training cases and loss_type=dr_grpo")

    store, labels, source = inputs(args.cache_dir, args.manifest, args.cases, args.seed, False)
    def factory():
        return TRLTools(OpsSleuthRolloutEnv(store, labels, anonymize_prob=.5, max_turns=8))

    schemas = tool_schemas(factory(), True)
    formatter = PromptFormatter(SYSTEM, schemas)
    system_tokens = len(tokenizer.apply_chat_template([{"role":"system", "content":SYSTEM}], tools=schemas,
                        tokenize=True, return_dict=False, add_generation_prompt=False, enable_thinking=False))
    if system_tokens > 1200:
        raise ValueError(f"system and tool schemas consume {system_tokens} tokens (max 1200)")
    dataset = Dataset.from_list([{"case_id": cid, "seed": args.seed+i, "prompt": [
        {"role": "system", "content": SYSTEM}, {"role": "user", "content": ""}]}
        for i, cid in enumerate(sorted(store.cases))])
    n = 2 * len(dataset)
    lengths, rewards = [], defaultdict(list)
    actions = tool_tokens = largest_tool = 0
    coverage = Counter()

    class CheckedTrainer(GRPOTrainer):
        """Keep native 1.19 GRPO token sampling/masks, suppress a new model turn after termination."""
        def _get_tool_suffix_ids(self, tool_messages):
            suffix = super()._get_tool_suffix_ids(tool_messages)
            if any(m["name"] == "submit_report" for m in tool_messages):
                self._terminal_suffixes.add(tuple(suffix))
            return suffix

        def _generate_single_turn(self, prompt_ids, images, multimodal_fields, num_generations,
                                  has_tool_images=False):
            self._turn += 1
            if self._turn == 1:
                return super()._generate_single_turn(prompt_ids, images, multimodal_fields, num_generations)
            if images or multimodal_fields or has_tool_images or num_generations != 1:
                raise RuntimeError("unexpected modality or resampling in the text-only tool loop")
            # TRL appends its tokenized tool suffix without retokenizing the preceding prefix.
            # It normally asks for another action even after submit_report. Preserve the actual
            # tool suffix and let that sequence end with zero additional sampled action tokens.
            active = [i for i, ids in enumerate(prompt_ids) if self._turn <= 8
                      and not any(tuple(ids[-len(s):]) == s for s in self._terminal_suffixes)]
            self._terminal_suffixes.clear()
            outputs = [[] for _ in prompt_ids]
            probs = [[] for _ in prompt_ids]  # vLLM always returns completion log probabilities.
            sampling = [[] for _ in prompt_ids] if self._has_sampling_mask else None
            if active:
                new, logp, candidates = super()._generate_single_turn(
                    [prompt_ids[i] for i in active], None, {}, 1)
                if (candidates is not None) != self._has_sampling_mask:
                    raise RuntimeError("sampling mask mode changed during rollout")
                for j, i in enumerate(active):
                    outputs[i], probs[i] = new[j], logp[j]
                    if candidates is not None:
                        sampling[i] = candidates[j]
            return outputs, probs, sampling

        def _tool_call_loop(self, prompts, prompt_ids, completion_ids, completions, logprobs,
                            sampling_mask, images, multimodal_fields):
            self._has_sampling_mask = sampling_mask is not None
            return super()._tool_call_loop(prompts, prompt_ids, completion_ids, completions,
                                           logprobs, sampling_mask, images, multimodal_fields)

        def _generate(self, prompts):
            nonlocal actions, tool_tokens, largest_tool
            self._turn, self._terminal_suffixes = 0, set()
            expected = [formatter.format_messages(p, tokenizer, add_generation_prompt=True) for p in prompts]
            if any(len(ids) + self.max_completion_length >= 6000 for ids in expected):
                raise ValueError("generation budget could exceed the 6000-token trajectory gate")
            batch = super()._generate(prompts)
            prompt_ids, ids, masks, completions = batch[:4]
            if expected != prompt_ids:
                raise ValueError("actual GRPO prompt IDs differ from PromptFormatter")
            a, t = check_rollout_masks(ids, masks, completions)
            actions += a
            tool_tokens += t
            for p, seq, mask, messages, proxy in zip(prompt_ids, ids, masks, completions, self.environments, strict=True):
                lengths.append(len(p) + len(seq))
                if lengths[-1] >= 6000:
                    raise ValueError("actual trajectory exceeded the token gate")
                coverage[proxy._env.effective_gt.case_id] += 1
                turns = [m for m in messages if m.get("role") == "assistant"]
                if len(turns) > 8 or sum(len(m.get("tool_calls") or []) for m in turns) > 8:
                    raise ValueError("actual trajectory exceeded the eight-turn/action gate")

                # Compare every zero-masked token run to the tokenizer's native tool suffix;
                # all remaining tokens must be sampled actions (mask=1).
                expected_tools = []
                for is_tool, group in groupby(messages, key=lambda m: m.get("role") == "tool"):
                    if not is_tool:
                        continue
                    tool_group = list(group)
                    for m in tool_group:
                        size = len(tokenizer.encode(m["content"], add_special_tokens=False))
                        largest_tool = max(largest_tool, size)
                        if size > 350:
                            raise ValueError("actual tool response exceeded 350 tokenizer tokens")
                    expected_tools.append(super()._get_tool_suffix_ids(tool_group))
                zero_runs = [[i for i, _ in group] for bit, group in
                             groupby(zip(seq, mask, strict=True), key=lambda pair: pair[1]) if bit == 0]
                if zero_runs != expected_tools:
                    raise ValueError("GRPO zero-token spans differ from actual tool suffix IDs")
            return batch

        def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
            values = super()._calculate_rewards(inputs, prompts, completions, completion_ids_list)
            if tuple(values.shape) != (len(inputs), 1):
                raise RuntimeError("expected one environment reward per sampled completion")
            for row, value in zip(inputs, values[:, 0].detach().float().cpu().tolist(), strict=True):
                if not isfinite(value):
                    raise ValueError("non-finite environment reward")
                rewards[row["case_id"]].append(value)
            return values

    config = GRPOConfig(
        output_dir=str(args.out_dir / "trainer"), max_steps=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=n, generation_batch_size=n, num_generations=2,
        loss_type=args.loss_type, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        model_init_kwargs={"dtype": "bfloat16"}, beta=0., use_liger_kernel=args.use_liger,
        use_vllm=True, vllm_mode="colocate", vllm_max_model_length=5999,
        vllm_enable_sleep_mode=True, vllm_gpu_memory_utilization=.4,
        max_completion_length=4096, max_tool_calling_iterations=8,
        chat_template_kwargs={"enable_thinking": False}, remove_unused_columns=False,
        learning_rate=5e-6, weight_decay=0., seed=args.seed, data_seed=args.seed,
        report_to="none", save_strategy="no", logging_steps=1,
    )
    lora = LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", bias="none", task_type="CAUSAL_LM")
    with _device_peak(torch) as peak:
        trainer = CheckedTrainer(model=args.model, args=config, processing_class=tokenizer, peft_config=lora,
                                 train_dataset=dataset, environment_factory=factory)
        # The default PEFT initializer starts all LoRA B weights at zero. Verify an actual change,
        # not just TrainerState.global_step advancing through an all-zero-gradient batch.
        b_weights = [p for name, p in trainer.model.named_parameters() if ".lora_B." in name and p.requires_grad]
        if not b_weights or any(p.detach().count_nonzero().item() for p in b_weights):
            raise RuntimeError("unexpected initial LoRA B weights")
        torch.cuda.synchronize()
        begin = perf_counter()
        result = trainer.train()
        torch.cuda.synchronize()
        elapsed = perf_counter() - begin
        if (trainer.state.global_step != 1 or not isfinite(result.training_loss)
                or not any(p.detach().count_nonzero().item() for p in b_weights)):
            raise RuntimeError("did not observe one finite training step changing LoRA weights")
    if peak["bytes"] >= 23 * 2**30:
        raise RuntimeError(f"whole-device VRAM gate failed: {peak['bytes'] / 2**30:.3f} GiB")
    if (source != "train" or coverage != Counter({c: 2 for c in store.cases})
            or set(rewards) != set(coverage) or any(len(v) != 2 for v in rewards.values())
            or len(lengths) != n or not actions or not tool_tokens):
        raise RuntimeError("incomplete real-case groups, missing actions, or no observed masked tool outputs")
    rate = n * 3600 / elapsed
    gpu_cost = 6 * args.weekly_rollouts * args.hourly_rmb / rate
    return dict(mode="gpu", source=source, model=args.model, gpu=props.name, trl=version("trl"),
                episodes=n, distinct_cases=len(dataset), gpu_update_steps=1, lora_rank=32, loss_type=args.loss_type,
                lora_weights_changed=True, token_id_parity=True, action_tokens=actions, tool_tokens=tool_tokens,
                system_schema_tokens=system_tokens, max_tool_content_tokens=largest_tool,
                max_trajectory_tokens=max(lengths), mean_prompt_completion_tokens=sum(lengths)/n,
                training_loss=float(result.training_loss), training_seconds=elapsed, trajectories_per_hour=rate,
                mean_reward=sum(sum(v) for v in rewards.values())/n,
                zero_variance_group_ratio=sum(v[0] == v[1] for v in rewards.values())/len(rewards),
                peak_vram_mb=peak["bytes"]/2**20, peak_memory_source=peak["source"],
                peak_memory_poll_seconds=peak["poll_seconds"], peak_vram_note=(
                    "Whole-device sample plus PyTorch max reserved; short external allocator peaks between polls may be missed."),
                projected_gpu_cost_rmb=gpu_cost, assumptions={"weeks": 6, "rollouts_per_week": args.weekly_rollouts,
                    "rmb_per_gpu_hour": args.hourly_rmb,
                    "throughput_basis": "one timed training step incl. generation and optimization",
                    "excluded_costs": "model download/startup, teacher APIs, other experiments and idle rental"})
