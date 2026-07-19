"""Planner node (Task 1.2).

TODO: Implement `make_planner(llm)` returning a node that:
  - reads the user question from state["messages"],
  - asks the LLM (PLANNER_PROMPT) for a JSON list of 2-5 steps,
  - parses it robustly (fallback to a single step on parse failure),
  - returns {"plan": [...], "current_step_index": 0, "step_results": []}.
"""

from __future__ import annotations

import json

from agent.state import AnalystState

PLANNER_PROMPT = """You are a planning assistant for a document analyst agent.
Given a user's question about a company's annual report, break it down into
2 to 5 short, atomic steps needed to answer it.

Each step should be one of two kinds:
  - a retrieval step: looking up a specific fact or figure from the document
  - a computation step: performing a calculation using facts already retrieved
    (e.g. percentage change, growth projection, comparison, unit conversion)

Respond with ONLY a JSON list of strings, no other text. Example:
["Retrieve FY2023 net revenue", "Retrieve FY2022 net revenue", "Calculate the percentage change between FY2022 and FY2023 net revenue"]
"""


def make_planner(llm):
    def planner(state: AnalystState) -> dict:
        user_question = state["messages"][-1].content

        response = llm.invoke(
            [
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": user_question},
            ]
        )

        raw = response.content.strip()

        # Models sometimes wrap JSON in ```json ... ``` fences — strip those if present.
        if raw.startswith("```"):
            raw = raw.strip("`")
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            plan = json.loads(raw)
            if not isinstance(plan, list) or not all(isinstance(s, str) for s in plan):
                raise ValueError("Parsed plan is not a list of strings")
        except (json.JSONDecodeError, ValueError):
            # Fallback: treat the whole question as a single step.
            plan = [user_question]

        return {"plan": plan, "current_step_index": 0, "step_results": []}

    return planner