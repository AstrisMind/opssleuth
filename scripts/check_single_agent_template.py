"""Offline preflight for the tokenizer and effective template of a local #4 server."""
import argparse
from pathlib import Path

from opssleuth.agents.single_agent import check_serving_tokenizer, local_qwen_tokenizer


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--chat-template", type=Path, help="same file passed to the server at launch")
    args = p.parse_args()
    trained = local_qwen_tokenizer()
    if trained is None:
        p.error("install the pinned offline tokenizer and matching TRL template registry first")
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True, trust_remote_code=False)
    if args.chat_template:
        tok.chat_template = args.chat_template.read_text(encoding="utf-8")
    try:
        check_serving_tokenizer(tok, trained)
    except ValueError as error:
        p.error(str(error))
    print("Local Qwen tokenizer, training template and generation IDs match.")


if __name__ == "__main__":
    main()
