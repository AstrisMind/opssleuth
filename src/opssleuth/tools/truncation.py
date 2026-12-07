"""Offline, tokenizer-independent ceiling for byte-level BPE text tokenizers."""
import json


TRUNCATED = "\n...[truncated]"


def estimate_tokens(text: str) -> int:
    """Every ordinary Qwen text token consumes at least one UTF-8 byte."""
    return len(text.encode("utf-8"))


def enforce_token_budget(text: str, max_tokens: int = 350) -> str:
    if max_tokens < 0:
        raise ValueError("negative token budget")
    data = text.encode("utf-8")
    if len(data) <= max_tokens:
        return text
    if max_tokens < len(TRUNCATED):
        return TRUNCATED[:max_tokens]
    return data[:max_tokens - len(TRUNCATED)].decode("utf-8", errors="ignore") + TRUNCATED


def fits(result: dict, budget: int) -> bool:
    # Account for delimiters, spaces, control escapes and even ASCII-escaped non-ASCII.
    return len(json.dumps(result, ensure_ascii=True, allow_nan=False)) <= budget
