"""Supervisor node + routing edge (Task 1.3).

TODO:
  - `make_supervisor(llm)`: if current_step_index >= len(plan) -> next_agent =
    'synthesizer'; else classify the current step to 'rag_agent' or 'mcp_tools'.
  - `route_from_supervisor(state)`: return state["next_agent"] for the
    conditional edge.
"""

from __future__ import annotations

from agent.state import AnalystState

RAG = "rag_agent"
MCP = "mcp_tools"
SYNTH = "synthesizer"

ROUTING_PROMPT = """You are a routing classifier for a document-analysis agent.
You will be given a single step from a larger plan. Decide whether this step
requires:
  - "rag_agent": looking up or retrieving a fact, figure, or statement from a
    document (e.g. "retrieve X", "find X", "look up X")
  - "mcp_tools": performing a numerical calculation using facts already known
    (e.g. "calculate", "compute", "compare", "convert", "percentage change",
    "growth rate")

Respond with ONLY one word: either "rag_agent" or "mcp_tools". No other text.
"""


def _classify_step(llm, step: str) -> str:
    response = llm.invoke(
        [
            {"role": "system", "content": ROUTING_PROMPT},
            {"role": "user", "content": step},
        ]
    )
    answer = response.content.strip().lower()

    if RAG in answer:
        return RAG
    if MCP in answer:
        return MCP

    # Fallback: simple keyword heuristic if the LLM's answer doesn't match
    # either label cleanly.
    calc_keywords = ("calculate", "compute", "percentage", "growth", "compare", "convert")
    if any(kw in step.lower() for kw in calc_keywords):
        return MCP
    return RAG


def make_supervisor(llm):
    def supervisor(state: AnalystState) -> dict:
        plan = state["plan"]
        idx = state["current_step_index"]

        if idx >= len(plan):
            return {"next_agent": SYNTH}

        current_step = plan[idx]
        next_agent = _classify_step(llm, current_step)
        return {"next_agent": next_agent}

    return supervisor


def route_from_supervisor(state: AnalystState) -> str:
    return state["next_agent"]