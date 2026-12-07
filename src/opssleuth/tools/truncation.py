"""Deterministic offline BPE estimate; no model tokenizer or network dependency."""
import json
from math import ceil

TRUNCATED = "\n...[truncated]"


def estimate_tokens(text: str) -> int:
    """Estimate 3.5 ASCII characters per token and one token per non-ASCII character."""
    size = len(text)
    ascii_chars = size if text.isascii() else sum(char.isascii() for char in text)
    return ceil(ascii_chars / 3.5) + (size - ascii_chars)


def enforce_token_budget(text: str, max_tokens: int = 350) -> str:
    if max_tokens < 0:
        raise ValueError("negative token budget")
    if estimate_tokens(text) <= max_tokens:
        return text
    if estimate_tokens(TRUNCATED) > max_tokens:
        return TRUNCATED[:int(3.5 * max_tokens)]
    lo, hi = 0, min(len(text), int(3.5 * max_tokens))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid] + TRUNCATED) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + TRUNCATED


def fits(result: dict, budget: int) -> bool:
    wire = json.dumps(result, ensure_ascii=False, allow_nan=False)
    return estimate_tokens(wire) <= budget
