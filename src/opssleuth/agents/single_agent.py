"""LangGraph #2/#4, using the same label-free episode as training."""
from copy import copy, deepcopy
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from opssleuth.agents.fixed_sop import was_truncated
from opssleuth.agents.llm_client import AgentRunOutput, ChatModelClient
from opssleuth.schemas import TimeWindow
from opssleuth.telemetry.store import PrecomputedCaseStore
from opssleuth.tools.core import TelemetryToolbox
from opssleuth.tools.mcp_server import create_mcp_server, invoke_mcp_tool
from opssleuth.tools.truncation import estimate_tokens
from opssleuth.training.episode import SYSTEM, TelemetryEpisode, episode_windows
from opssleuth.training.production_schemas import production_schemas
from opssleuth.training.prompt_formatter import ContextBudgetExceeded, PromptFormatter, set_qwen_training_template


@lru_cache(maxsize=1)
def local_qwen_tokenizer():
    """Optional exact local gate; never fetch a model, a template, or tokenizer files."""
    cache = Path(__file__).resolve().parents[3] / "data/cache"
    tok_dir, templates = cache / "qwen3-tokenizer", cache / "sdk-inspect/trl/chat_templates"
    if not tok_dir.is_dir() or not templates.is_dir():
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True, trust_remote_code=False)
    return set_qwen_training_template(tok, templates)


def check_serving_tokenizer(candidate, trained):
    """Verify the local #4 server's tokenizer and effective template before launch."""
    if candidate.chat_template != trained.chat_template:
        raise ValueError("server chat template differs from the locked TRL training template")
    if candidate.backend_tokenizer.to_str() != trained.backend_tokenizer.to_str():
        raise ValueError("server tokenizer differs from the pinned Qwen3 training tokenizer")
    schemas = production_schemas()
    formatter = PromptFormatter(SYSTEM, schemas)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Investigate."},
                {"role": "assistant", "content": "Inspect.", "tool_calls": [
                    {"type": "function", "id": "tc1", "function": {"name": "get_topology", "arguments": {}}}]},
                {"role": "tool", "name": "get_topology", "tool_call_id": "tc1", "content": '{"status": "ok"}'}]
    actual = candidate.apply_chat_template(messages, tools=schemas, enable_thinking=False,
                                           tokenize=True, add_generation_prompt=True, return_dict=False)
    if list(actual) != formatter.format_messages(messages, trained, add_generation_prompt=True):
        raise ValueError("serving token IDs differ from training")


def _byte_bound(messages):
    """Upper bound on Qwen byte-BPE IDs after the system prefix (including framing).

    UTF-8 bytes bound the number of byte-BPE tokens. Counting the JSON envelope
    also covers escaped argument strings; 96 extra bytes/message and 64/call
    cover Qwen's role, disabled thinking, tool-response and tool-call delimiters.
    """
    return sum(96 + 64 * len(m.get("tool_calls", [])) +
               len(json.dumps(m, ensure_ascii=False, allow_nan=False).encode())
               for m in messages)


class _Budget:
    def __init__(self, schemas, tok):
        self.formatter = PromptFormatter(SYSTEM, schemas)
        self.tok = tok

    def check(self, messages, *, generate=False):
        if self.tok is not None:
            return len(self.formatter.format_messages(messages, self.tok, add_generation_prompt=generate))
        # 1,200 is the verified native upper bound for this fixed system/schema pair.
        size = 1200 + _byte_bound(messages[1:]) + (64 if generate else 0)
        if size >= 6000:
            raise ContextBudgetExceeded("trajectory exceeds the conservative 6000-token budget")
        return size


class _State(TypedDict, total=False):
    assistant: dict
    finished: bool
    assistant_length: int


def run_single_agent_episode(store: PrecomputedCaseStore, case_id: str, client: ChatModelClient,
                             base_w: TimeWindow | None = None, targ_w: TimeWindow | None = None,
                             max_turns: int = 8, tool_transport: Literal["direct", "mcp"] = "direct") -> AgentRunOutput:
    start = perf_counter()
    if tool_transport not in {"direct", "mcp"}:
        raise ValueError("unknown tool transport")
    base, target = episode_windows(store, case_id, base_w, targ_w)
    box = TelemetryToolbox(store, case_id)
    invoke = None
    if tool_transport == "mcp":
        server = create_mcp_server(store, case_id)
        def invoke(name, args):
            return invoke_mcp_tool(server, name, args)
    episode = TelemetryEpisode(box, base, target, max_turns, invoke)
    schemas = production_schemas()
    budget = _Budget(schemas, local_qwen_tokenizer())
    stats, unpublished = [], []
    budget_stop = False
    system = {"role": "system", "content": SYSTEM}
    def history():
        return [system, *episode.messages]

    def agent(state):
        messages = history()
        budget.check(messages, generate=True)
        result = client.generate(deepcopy(messages), deepcopy(schemas))
        stats.append(result.stats)
        if result.stats.prompt_tokens + result.stats.completion_tokens >= 6000:
            raise ContextBudgetExceeded("model generation exceeds the 6000-token trajectory budget")
        assistant = PromptFormatter._message(result.assistant_message)
        return {"assistant": assistant, "assistant_length": budget.check([*messages, assistant])}

    def tools(state):
        nonlocal episode
        # Stage the complete group. A rejected append must not publish a partial
        # action, tool evidence the model never saw, or a phantom accepted report.
        staged = copy(episode)
        staged.messages = episode.messages.copy()
        staged.tool_calls = episode.tool_calls.copy()
        staged.apply_turn(state["assistant"])
        suffix = staged.messages[len(episode.messages)+1:]
        if any(estimate_tokens(m["content"]) > 350 for m in suffix):
            raise ValueError("tool returned more than 350 estimated tokens")
        unpublished.extend({"tool_call_id": c.tool_call_id, "tool_name": c.tool_name, "status": c.status}
                           for c in staged.tool_calls[len(episode.tool_calls):])
        # The provider's current request includes its own template and tokenization.
        # Charge the unseen suffix too, including the terminal result(s).
        current = stats[-1]
        total_length = budget.check([system, *staged.messages])
        # With the native template the assistant EOS is followed by a newline
        # added by the environment, not sampled. Charge it with the tool suffix.
        suffix_length = (total_length - state["assistant_length"] + int(bool(suffix))
                         if budget.tok is not None else _byte_bound(suffix))
        if current.prompt_tokens + current.completion_tokens + suffix_length >= 6000:
            raise ContextBudgetExceeded("model generation and final tool suffix exceed the 6000-token budget")
        episode = staged
        unpublished.clear()
        return {"finished": episode.terminated}

    graph = StateGraph(_State)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_conditional_edges("tools", lambda state: END if state["finished"] else "agent")
    try:
        graph.compile().invoke({"finished": False})
    except ContextBudgetExceeded:
        budget_stop = True
    messages = history()
    metadata = {"any_truncated": any(was_truncated(json.loads(m["content"])) for m in messages
                                     if m["role"] == "tool"),
                "turns": episode.turns, "tool_transport": tool_transport,
                "budget_check": "native_qwen3" if budget.tok is not None else "qwen3_utf8_upper_bound"}
    if budget_stop:
        metadata.update(termination_reason="context_budget", unpublished_tool_calls=unpublished)
    metadata["llm_calls"] = len(stats)
    return AgentRunOutput(case_id, messages, episode.tool_calls, episode.report,
                          sum(s.prompt_tokens for s in stats), sum(s.completion_tokens for s in stats),
                          sum(s.cost_rmb for s in stats), (perf_counter()-start)*1000,
                          sum(s.thinking_leak_detected for s in stats), metadata)
