import asyncio
import pytest

from langchain_core.messages import ToolMessage

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from mcp_chatbot_with_langgraph_and_parallel_tool_calls import MCP_ChatBot


class DummyTool:
    def __init__(self, name: str, response: str):
        self.name = name
        self.response = response
        self.call_args = []

    async def ainvoke(self, args):
        self.call_args.append(args)
        await asyncio.sleep(0)
        return f"{self.response}::{args}"


class DummyMessage:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls


def build_chatbot(tool_mapping):
    chatbot = object.__new__(MCP_ChatBot)
    chatbot.tools_by_name = tool_mapping
    return chatbot


@pytest.mark.asyncio
async def test_tool_node_single_tool_call():
    tool = DummyTool("search_papers", "single_tool")
    chatbot = build_chatbot({"search_papers": tool})

    state = {
        "messages": [
            DummyMessage(
                [
                    {
                        "name": "search_papers",
                        "args": {"query": "MCP"},
                        "id": "call-1",
                    }
                ]
            )
        ],
        "llm_calls": 0,
    }

    result = await chatbot.tool_node(state)

    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    assert tool.call_args == [{"query": "MCP"}]


@pytest.mark.asyncio
async def test_tool_node_parallel_dual_tool_calls():
    search_qc = DummyTool("search_qc", "quantum")
    search_ml = DummyTool("search_ml", "ml")
    chatbot = build_chatbot(
        {
            "search_qc": search_qc,
            "search_ml": search_ml,
        }
    )

    state = {
        "messages": [
            DummyMessage(
                [
                    {"name": "search_qc", "args": {"query": "quantum"}, "id": "call-1"},
                    {"name": "search_ml", "args": {"query": "ml"}, "id": "call-2"},
                ]
            )
        ],
        "llm_calls": 0,
    }

    result = await chatbot.tool_node(state)

    assert len(result["messages"]) == 2
    assert all(isinstance(msg, ToolMessage) for msg in result["messages"])
    assert search_qc.call_args == [{"query": "quantum"}]
    assert search_ml.call_args == [{"query": "ml"}]


@pytest.mark.asyncio
async def test_tool_node_parallel_three_tool_calls():
    tools = {
        "extract_a": DummyTool("extract_a", "paper_a"),
        "extract_b": DummyTool("extract_b", "paper_b"),
        "extract_c": DummyTool("extract_c", "paper_c"),
    }
    chatbot = build_chatbot(tools)

    state = {
        "messages": [
            DummyMessage(
                [
                    {"name": "extract_a", "args": {"id": "2401.12345"}, "id": "call-1"},
                    {"name": "extract_b", "args": {"id": "2402.67890"}, "id": "call-2"},
                    {"name": "extract_c", "args": {"id": "2403.11111"}, "id": "call-3"},
                ]
            )
        ],
        "llm_calls": 0,
    }

    result = await chatbot.tool_node(state)

    assert len(result["messages"]) == 3
    assert all(isinstance(msg, ToolMessage) for msg in result["messages"])
    assert tools["extract_a"].call_args == [{"id": "2401.12345"}]
    assert tools["extract_b"].call_args == [{"id": "2402.67890"}]
    assert tools["extract_c"].call_args == [{"id": "2403.11111"}]

