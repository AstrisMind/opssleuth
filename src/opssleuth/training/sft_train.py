"""LoRA SFT and merge; importing this module never initializes CUDA."""
from importlib.util import find_spec
from math import isfinite
from pathlib import Path
from time import monotonic

from opssleuth.agents.single_agent import local_qwen_tokenizer
from opssleuth.eval.runner import _atomic_json
from opssleuth.training.episode import SYSTEM
from opssleuth.training.gpu_smoke import _check_gpu_hardware, _device_peak
from opssleuth.training.production_schemas import production_schemas
from opssleuth.training.prompt_formatter import PromptFormatter, set_qwen_training_template
from opssleuth.training.sft_dataset import SFTCollator, load_sft_examples
from opssleuth.training.smoke import FixtureTokenizer


def _templates(directory):
    if directory is not None:
        return Path(directory)
    spec = find_spec("trl")
    if spec and spec.origin:
        return Path(spec.origin).parent / "chat_templates"
    return Path(__file__).resolve().parents[3]/"data/cache/sdk-inspect/trl/chat_templates"


def _model_tokenizer(model, templates):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    return set_qwen_training_template(tok, _templates(templates))


def merge_lora_adapter(base_model: str, adapter_dir: Path, out_dir: Path,
                       trl_templates_dir: Path | None = None) -> Path:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError("merge requires an empty output directory")
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    tok = _model_tokenizer(base_model, trl_templates_dir)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload(safe_merge=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def run_sft(args):
    if not isfinite(args.max_wall_minutes) or args.max_wall_minutes <= 0:
        raise ValueError("max wall time must be positive")
    if args.gpu and args.synthetic_tokenizer:
        raise ValueError("synthetic tokenizer is for offline dry-runs only")
    if args.gpu:
        import torch
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("requires a single BF16 CUDA device")
        props = torch.cuda.get_device_properties(0)
        _check_gpu_hardware(props.name, props.total_memory, args.allow_any_24gb_gpu)
        tok = _model_tokenizer(args.base_model, args.trl_templates_dir)
    else:
        tok = FixtureTokenizer(compact_schemas=True) if args.synthetic_tokenizer else local_qwen_tokenizer()
        if tok is None:
            raise ValueError("local Qwen tokenizer unavailable; use --synthetic-tokenizer for fixtures")
    formatter = PromptFormatter(SYSTEM, production_schemas())
    examples, stats = load_sft_examples(args.accepted_jsonl, args.manifest, formatter, tok)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if not args.gpu:
        report = dict(mode="dry-run", split="train", tokenizer="fixture" if args.synthetic_tokenizer else "qwen3",
                      dataset=stats)
        _atomic_json(out/"sft_dry_run_report.json", report)
        return report

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments
    if (out/"final_adapter").exists() or any(out.glob("checkpoint-*")):
        raise ValueError("training requires a fresh checkpoint directory")
    start = monotonic()

    class Deadline(TrainerCallback):
        def check(self, args_, state, control, **kwargs):
            if monotonic()-start >= args.max_wall_minutes*60:
                control.should_training_stop = True
                control.should_save = True
            return control
        on_step_end = check

    pad = SFTCollator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    def collate(rows):
        return {k:torch.tensor(v,dtype=torch.long) for k,v in pad(rows).items()}

    with _device_peak(torch) as peak:
        base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16)
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(r=32,lora_alpha=64,lora_dropout=.05,
                               target_modules="all-linear",bias="none",task_type="CAUSAL_LM"))
        config = TrainingArguments(output_dir=str(out), bf16=True, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant":False}, per_device_train_batch_size=1,
            gradient_accumulation_steps=8, learning_rate=1e-4, lr_scheduler_type="cosine",
            warmup_steps=.05, num_train_epochs=3, save_strategy="epoch", logging_steps=5,
            report_to="none", remove_unused_columns=False)
        trainer = Trainer(model=model, args=config, train_dataset=Dataset.from_list(examples),
                          data_collator=collate, callbacks=[Deadline()])
        result = trainer.train()
        trainer.save_model(str(out/"final_adapter"))
        tok.save_pretrained(out/"final_adapter")
    report = dict(mode="gpu", epochs=trainer.state.epoch, steps=result.global_step,
                  final_loss=result.training_loss, peak_vram_mb=peak["bytes"]/2**20,
                  elapsed_seconds=monotonic()-start, dataset=stats)
    _atomic_json(out/"sft_train_report.json",report)
    if args.merge_out_dir:
        merge_lora_adapter(args.base_model,out/"final_adapter",args.merge_out_dir,args.trl_templates_dir)
    return report
