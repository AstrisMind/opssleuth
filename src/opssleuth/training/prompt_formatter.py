"""One normalization and tokenization path for LangGraph messages and TRL examples."""
from collections.abc import Mapping
from copy import deepcopy
import json


class ContextBudgetExceeded(ValueError):
    """The next append would exceed the trajectory's context limit."""


class PromptFormatter:
    def __init__(self, system_prompt: str, tool_schemas: list[dict], enable_thinking: bool = False):
        if enable_thinking is not False:
            raise ValueError("thinking must be disabled at template rendering time")
        self.system_prompt = system_prompt
        self.tool_schemas = deepcopy(tool_schemas)
        self.enable_thinking = False

    @staticmethod
    def _message(message):
        if not isinstance(message, Mapping):
            message = message.model_dump()  # LangChain BaseMessage
        role = message.get("role") or message.get("type")
        role = {"human": "user", "ai": "assistant"}.get(role, role)
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("unrecognized message role")
        data = message.get("data", message)  # serialized LangChain message envelope
        out = {"role": role, "content": deepcopy(data.get("content") or "")}
        if role == "tool":
            for key in ("name", "tool_call_id"):
                if data.get(key) is not None:
                    out[key] = data[key]
        if role == "assistant":
            calls = data.get("tool_calls") or data.get("additional_kwargs", {}).get("tool_calls")
            if calls:
                out["tool_calls"] = []
                for call in calls:
                    function = call.get("function", call)
                    args = function.get("arguments", function.get("args", {}))
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be a JSON object")
                    # Native templates render argument order. Never sort sampled JSON, even inside windows.
                    args = json.loads(json.dumps(args, ensure_ascii=False, allow_nan=False))
                    normalized = {"type": "function",
                                  "function": {"name": function["name"], "arguments": args}}
                    if call.get("id") is not None:
                        normalized["id"] = call["id"]
                    out["tool_calls"].append(normalized)
        return out

    def from_langgraph_messages(self, lg_messages: list[dict]) -> list[dict]:
        return [self._message(m) for m in lg_messages]

    def _encode(self, messages, tokenizer, add_generation_prompt=False):
        encoded = tokenizer.apply_chat_template(messages, tools=self.tool_schemas, tokenize=True,
                                               add_generation_prompt=add_generation_prompt,
                                               enable_thinking=False)
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if not all(isinstance(i, int) for i in encoded):
            raise ValueError("expected one unbatched sequence of token ids")
        return list(encoded)

    def format_messages(self, messages: list[dict], tokenizer, add_generation_prompt: bool = False) -> list[int]:
        system = {"role": "system", "content": self.system_prompt}
        normalized = self.from_langgraph_messages(messages)
        if normalized and normalized[0] == system:
            normalized = normalized[1:]
        if any(m["role"] == "system" for m in normalized):
            raise ValueError("unexpected system message")
        if len(self._encode([system], tokenizer)) > 1200:
            raise ValueError("system prompt and tool schemas exceed 1200 tokens")
        ids = self._encode([system, *normalized], tokenizer, add_generation_prompt)
        if len(ids) >= 6000:
            raise ContextBudgetExceeded("trajectory must stay below 6000 tokens")
        return ids


def set_qwen_training_template(tok, directory):
    # Share TRL's matching prefix-preserving Qwen3 template between inference and training.
    # Only its formatting is selected here; thinking is always disabled natively at render time.
    for name in ("qwen3", "qwen3_v2"):
        original = (directory / f"{name}.jinja").read_text(encoding="utf-8")
        stable = (directory / f"{name}_training.jinja").read_text(encoding="utf-8")
        if tok.chat_template.strip() in {original.strip(), stable.strip()}:
            tok.chat_template = stable
            return tok
    raise ValueError("Qwen3 template not recognized by the locked TRL registry")


def action_token_spans(messages, formatter, tokenizer):
    """Render rollout and SFT action boundaries through the same append-only template."""
    ids, mask = [], []
    def extend(rendered, role):
        if rendered[:len(ids)] != ids:
            raise ValueError("chat template rewrote an earlier token prefix")
        mask.extend([role] * (len(rendered) - len(ids)))
        ids.extend(rendered[len(ids):])

    for pos, message in enumerate(messages):
        # Qwen wraps consecutive results in one user block. Only the complete
        # suffix is append-only; an intermediate tool would render a spurious EOS.
        if (message["role"] == "tool" and pos+1 < len(messages)
                and messages[pos+1]["role"] == "tool"):
            continue
        if message["role"] == "assistant":
            # The assistant header is supplied by the environment, not sampled by the policy.
            extend(formatter.format_messages(messages[:pos], tokenizer,
                                             add_generation_prompt=True), 0)
        rendered = formatter.format_messages(messages[:pos+1], tokenizer)
        assistant = message["role"] == "assistant"
        end = len(rendered)
        if assistant and getattr(tokenizer, "eos_token_id", None) is not None:
            # Qwen stops sampling at EOS. TRL supplies trailing template whitespace
            # in the next tool suffix; it must never count toward the policy loss.
            while end > len(ids) and not tokenizer.decode(rendered[end-1:end]).strip():
                end -= 1
            if not end or rendered[end-1] != tokenizer.eos_token_id:
                end = len(rendered)
        extend(rendered[:end], int(assistant))
        extend(rendered, 0)
    return ids, mask
