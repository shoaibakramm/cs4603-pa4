"""Offline smoke test for the Document Analyst graph (Bonus A test target).

Runs with NO Databricks and NO network: build_graph() takes injectable llm /
retriever / tools, so we pass fakes and assert the whole graph wires up and a
combined retrieval+calculation query flows planner -> supervisor -> rag_agent
-> mcp_tools -> synthesizer, with the final answer on messages[-1].

Run:  uv run pytest -q
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─── Fakes (no network) ──────────────────────────────────────────────────────

class FakeResponse:
    """Mimics an LLM response object: has .content and .tool_calls."""

    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class FakeLLM:
    """A stand-in LLM that returns node-appropriate output based on the system
    prompt it receives. Also supports bind_tools() for the MCP node."""

    def __init__(self, force_tool_call=False):
        self._force_tool_call = force_tool_call

    def bind_tools(self, tools):
        # The MCP node binds tools then invokes; return an LLM that emits a
        # tool_call for the first tool.
        first = tools[0].name if tools else "calculate"
        return FakeLLM(force_tool_call=first)

    def invoke(self, messages):
        system = ""
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "system":
                system = m.get("content", "")
                break

        # MCP node path: this FakeLLM was produced by bind_tools -> emit a call.
        if self._force_tool_call:
            return FakeResponse(
                tool_calls=[{"name": self._force_tool_call, "args": {"expression": "1+1"}}]
            )

        s = system.lower()
        if "planning assistant" in s:
            # planner expects a JSON list of steps (one retrieval, one calc).
            return FakeResponse(
                content='["Retrieve the net revenue", "Calculate a 10% increase"]'
            )
        if "routing classifier" in s:
            # supervisor: route retrieval steps to rag, calc steps to mcp.
            # The user message holds the step text; inspect it.
            step = ""
            for m in messages:
                if isinstance(m, dict) and m.get("role") == "user":
                    step = m.get("content", "").lower()
            if any(k in step for k in ("calculate", "compute", "increase", "growth")):
                return FakeResponse(content="mcp_tools")
            return FakeResponse(content="rag_agent")
        if "excerpts" in s or "financial document analyst" in s:
            return FakeResponse(content="Net revenue is 100 [source: fake.pdf]")
        # synthesizer / default
        return FakeResponse(content="FINAL: revenue 100, +10% = 110 [source: fake.pdf]")


class FakeDoc:
    def __init__(self, page_content, metadata):
        self.page_content = page_content
        self.metadata = metadata


class FakeRetriever:
    def invoke(self, query):
        return [FakeDoc("Net revenue is 100.", {"source_uri": "fake.pdf"})]


class FakeTool:
    name = "calculate"

    async def ainvoke(self, args):
        # Mimic the MCP tool result shape the graph tolerates.
        return "1+1 = 2"


# ─── Tests ───────────────────────────────────────────────────────────────────

def test_graph_module_imports():
    """Minimal collection guard: the graph module must import cleanly."""
    from agent.graph import build_graph  # noqa: F401


def test_graph_runs_offline_combined_query():
    """Full offline run of a combined retrieval + calculation query."""
    from langchain_core.messages import HumanMessage

    from agent.graph import build_graph

    graph = build_graph(
        llm=FakeLLM(),
        retriever=FakeRetriever(),
        tools=[FakeTool()],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="What was revenue and a 10% increase?")]}
    )

    # A plan was produced.
    assert isinstance(result["plan"], list) and len(result["plan"]) >= 1
    # Both specialists ran -> two step results.
    assert len(result["step_results"]) == len(result["plan"])
    # Final answer surfaced on messages[-1].
    last = result["messages"][-1]
    assert getattr(last, "content", "")
    assert result["final_answer"]