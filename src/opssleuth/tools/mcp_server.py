"""Expose the exact same bounded JSON payload as a single MCP text content block."""
import asyncio
from functools import wraps
from inspect import signature
import json

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools import Tool
from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
from mcp.types import TextContent

from opssleuth.telemetry.store import PrecomputedCaseStore
from .core import TelemetryToolbox


def _json_tool(method):
    @wraps(method)
    def call(*args, **kwargs):
        return json.dumps(method(*args, **kwargs), ensure_ascii=False, allow_nan=False)

    # Keep the Python tool's argument schema. Only the transport return type changes.
    call.__signature__ = signature(method, eval_str=True).replace(return_annotation=str)
    return call


class _JsonArguments(FuncMetadata):
    def pre_parse_json(self, data):
        # This client already sends typed JSON. A service named "null" or a
        # log pattern "[]" is text, never a second layer of serialized JSON.
        return data


def create_mcp_server(store: PrecomputedCaseStore, case_id: str) -> FastMCP:
    return mcp_server_for_toolbox(TelemetryToolbox(store, case_id))


def mcp_server_for_toolbox(toolbox: TelemetryToolbox) -> FastMCP:
    tools = []
    for method in (toolbox.get_topology, toolbox.detect_anomalies, toolbox.query_metrics,
                   toolbox.search_logs, toolbox.query_traces, toolbox.submit_report):
        tool = Tool.from_function(_json_tool(method), structured_output=False)
        tool.fn_metadata = _JsonArguments(**dict(tool.fn_metadata))
        tools.append(tool)
    return FastMCP("OpsSleuth", tools=tools)


def invoke_mcp_tool(server: FastMCP, name: str, arguments: dict) -> dict:
    """Synchronous parity driver; async consumers can await server.call_tool directly."""
    blocks = asyncio.run(server.call_tool(name, arguments))
    if len(blocks) != 1 or not isinstance(blocks[0], TextContent):
        raise ValueError("expected one JSON text content block")
    return json.loads(blocks[0].text)
