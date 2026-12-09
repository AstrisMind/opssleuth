import json
from pathlib import Path

import pytest
from opssleuth.agents.single_agent import local_qwen_tokenizer
from opssleuth.data.rcaeval_loader import load_rcaeval_cases
from opssleuth.data.splits import build_split_manifest, save_split_manifest
from opssleuth.training.episode import SYSTEM
from opssleuth.training.production_schemas import production_schemas
from opssleuth.training.prompt_formatter import PromptFormatter
from opssleuth.training.smoke import FixtureTokenizer
from opssleuth.training.sft_dataset import tokenize_sft_example, load_sft_examples, SFTCollator


def history():
    return [{"role":"system","content":SYSTEM},{"role":"user","content":"inspect"},
            {"role":"assistant","content":"","tool_calls":[
                {"id":name,"type":"function","function":{"name":name,"arguments":{}}}
                for name in ["get_topology","detect_anomalies"]]},
            *[{"role":"tool","name":name,"tool_call_id":name,"content":"tool output"}
              for name in ["get_topology","detect_anomalies"]],
            {"role":"assistant","content":"done"}]


@pytest.mark.parametrize("native", [False,True], ids=["fixture","qwen"])
def test_exact_multiturn_action_spans(native):
    tok = local_qwen_tokenizer() if native else FixtureTokenizer()
    if tok is None:
        pytest.skip("local Qwen tokenizer unavailable")
    fmt = PromptFormatter(SYSTEM,production_schemas() if native else [])
    h = history()
    ex = tokenize_sft_example(h, fmt, tok)
    ids = fmt.format_messages(h,tok)
    expected = [-100]*len(ids)
    for pos in (2,5):
        prefix=fmt.format_messages(h[:pos],tok,True)
        end=len(fmt.format_messages(h[:pos+1],tok))
        if native:
            assert tok.decode(prefix).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            while ids[end-1]!=tok.eos_token_id:
                end-=1
        expected[len(prefix):end]=ids[len(prefix):end]
    assert ex==dict(input_ids=ids,attention_mask=[1]*len(ids),labels=expected)
    if native:
        active=tok.decode([v for v in expected if v!=-100])
        assert "<tool_call>" in active and "<tool_response>" not in active and active.count("<|im_end|>")==2
    shorter=tokenize_sft_example(h[:3],fmt,tok)
    batch=SFTCollator(0)([shorter,ex])
    assert batch["labels"][0][len(shorter["labels"]):]==[-100]*(len(ids)-len(shorter["labels"]))


def test_budget_no_actions_and_rewriting():
    fmt=PromptFormatter(SYSTEM,[])
    h=history()
    with pytest.raises(ValueError):
        tokenize_sft_example(h[:2],fmt,FixtureTokenizer())
    with pytest.raises(ValueError):
        tokenize_sft_example(h+[{"role":"assistant","content":"x"*6000}],fmt,FixtureTokenizer())
    class Rewrites(FixtureTokenizer):
        def apply_chat_template(self,messages,**kw):
            return [len(messages),*super().apply_chat_template(messages,**kw)]
    with pytest.raises(ValueError,match="prefix"):
        tokenize_sft_example(h,fmt,Rewrites())


def test_only_train_before_tokenizing(tmp_path,synthetic_rcaeval_dir):
    _, labels=load_rcaeval_cases(synthetic_rcaeval_dir)
    manifest=build_split_manifest(labels)
    path=tmp_path/"manifest"
    save_split_manifest(manifest,path)
    journal=tmp_path/"examples"
    for split in ("dev","test_id","test_cross_system"):
        journal.write_text(json.dumps({"case_id":manifest.splits[split][0],"messages":[]})+"\n")
        with pytest.raises(ValueError,match="train"):
            load_sft_examples(journal,path,PromptFormatter(SYSTEM,[]),FixtureTokenizer())
