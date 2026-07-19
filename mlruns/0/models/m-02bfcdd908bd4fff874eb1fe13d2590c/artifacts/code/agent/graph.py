"""Full Document Analyst graph (Tasks 1.5 + 1.7).

TODO:
  - `load_mcp_tools(server_path=None)`: connect the GIVEN MCP server over stdio
    (see langchain-mcp-adapters) and return its tools.
  - `make_mcp_node(tools, llm)`: execute one calculation step by letting the LLM
    call exactly one MCP tool, then append the result and increment the index.
  - `build_graph(llm=None, retriever=None, tools=None)`: assemble
    planner -> supervisor -> {rag_agent | mcp_tools} -> ... -> synthesizer.
    Inject dependencies so the graph can be unit-tested offline with fakes.
"""

from __future__ import annotations

import asyncio

from langgraph.graph import END, START, StateGraph

from agent.planner import make_planner
from agent.rag_agent import make_rag_agent
from agent.state import AnalystState
from agent.supervisor import MCP, RAG, SYNTH, make_supervisor, route_from_supervisor
from agent.synthesizer import make_synthesizer


def _run_async(coro):
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop running (e.g. plain script/terminal) — safe to use asyncio.run.
        return asyncio.run(coro)

    # A loop is already running (e.g. inside Jupyter) — run the coroutine on a
    # separate thread with its own event loop instead of nesting asyncio.run().
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()



def load_mcp_tools(server_path: str | None = None):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    if server_path is None:
        server_path = "tools/mcp_server.py"

    client = MultiServerMCPClient(
        {
            "analyst": {
                "command": "uv",
                "args": ["run", "python", server_path],
                "transport": "stdio",
            }
        }
    )

    return _run_async(client.get_tools())


def make_mcp_node(tools, llm):
    tool_map = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    def mcp_tools(state: AnalystState) -> dict:
        plan = state["plan"]
        idx = state["current_step_index"]
        current_step = plan[idx]
        prior_results = state["step_results"]

        context = "\n".join(
            f"Step {i + 1} result: {result}" for i, result in enumerate(prior_results)
        )

        response = llm_with_tools.invoke(
            [
                {
                    "role": "system",
                    "content": (
                        "You must call exactly one tool to perform the requested "
                        "calculation. Use the numeric values from the prior step "
                        "results below wherever the current step refers to them. "
                        "Do not answer in plain text."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Prior step results:\n{context}\n\nCurrent step: {current_step}",
                },
            ]
        )

        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            result_text = f"No tool call produced for step: {current_step}"
        else:
            call = tool_calls[0]
            tool = tool_map.get(call["name"])
            if tool is None:
                result_text = f"Unknown tool requested: {call['name']}"
            else:
                raw_result = _run_async(tool.ainvoke(call["args"]))
                if isinstance(raw_result, list) and raw_result and isinstance(raw_result[0], dict):
                    result_text = raw_result[0].get("text", str(raw_result))
                else:
                    result_text = str(raw_result)

        step_results = state["step_results"] + [str(result_text)]
        return {
            "step_results": step_results,
            "current_step_index": idx + 1,
        }

    return mcp_tools


def build_graph(llm=None, retriever=None, tools=None):
    if llm is None:
        from config import get_chat_llm

        llm = get_chat_llm()
    if retriever is None:
        from rag.store import get_retriever

        retriever = get_retriever()
    if tools is None:
        tools = load_mcp_tools()

    planner = make_planner(llm)
    supervisor = make_supervisor(llm)
    rag_agent = make_rag_agent(retriever, llm)
    mcp_tools = make_mcp_node(tools, llm)
    synthesizer = make_synthesizer(llm)

    builder = StateGraph(AnalystState)
    builder.add_node("planner", planner)
    builder.add_node("supervisor", supervisor)
    builder.add_node("rag_agent", rag_agent)
    builder.add_node("mcp_tools", mcp_tools)
    builder.add_node("synthesizer", synthesizer)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "supervisor")
    builder.add_conditional_edges("supervisor", route_from_supervisor)
    builder.add_edge("rag_agent", "supervisor")
    builder.add_edge("mcp_tools", "supervisor")
    builder.add_edge("synthesizer", END)

    return builder.compile()