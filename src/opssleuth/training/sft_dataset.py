"""SFT datasets use the rollout's exact append-only token boundaries."""
import json
from pathlib import Path

from opssleuth.data.splits import load_and_verify_manifest
from opssleuth.training.prompt_formatter import action_token_spans


def tokenize_sft_example(messages, formatter, tokenizer):
    normalized = formatter.from_langgraph_messages(messages)
    ids, mask = action_token_spans(normalized, formatter, tokenizer)
    if len(ids) >= 6000 or not any(mask):
        raise ValueError("SFT requires supervised tokens and fewer than 6000 tokens")
    return dict(input_ids=ids, attention_mask=[1]*len(ids),
                labels=[token if action else -100 for token, action in zip(ids,mask,strict=True)])


def load_sft_examples(accepted_jsonl: Path, manifest_path: Path, formatter, tokenizer):
    train = set(load_and_verify_manifest(manifest_path).splits["train"])
    examples, cases = [], set()
    with accepted_jsonl.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["case_id"] not in train or row.get("split", "train") != "train":
                raise ValueError("refusing non-train SFT record")
            examples.append(tokenize_sft_example(row["messages"], formatter, tokenizer))
            cases.add(row["case_id"])
    if not examples:
        raise ValueError("no accepted SFT examples")
    lengths = [len(e["labels"]) for e in examples]
    actions = sum(token != -100 for e in examples for token in e["labels"])
    total = sum(lengths)
    return examples, dict(n_examples=len(examples), distinct_cases=len(cases), max_tokens=max(lengths),
                          mean_tokens=total/len(examples), total_action_tokens=actions,
                          total_masked_tokens=total-actions, action_token_ratio=actions/total)


class SFTCollator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, examples):
        width = max(len(e["input_ids"]) for e in examples)
        return {k:[e[k]+[pad]*(width-len(e[k])) for e in examples]
                for k,pad in (("input_ids",self.pad),("attention_mask",0),("labels",-100))}
