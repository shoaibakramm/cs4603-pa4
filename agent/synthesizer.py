"""Synthesizer node (Task 1.6).

TODO: Implement `make_synthesizer(llm)` returning a node that combines
step_results into one cited answer and writes it to BOTH `final_answer` AND
the `messages` channel as an AIMessage (required for the OpenAI-compatible
serving contract — see spec Task 1.6).
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent.state import AnalystState

SYNTHESIS_PROMPT = """You are a financial document analyst producing a final
answer for the user.

You will be given the original plan (a list of steps) and the result of each
step, in order. Some step results may say "not found in documents" — this
means that piece of information was unavailable.

Write a single, coherent, well-cited answer to the user's question:
  - Reference which step's result supports each part of your answer
    (e.g. "According to the FY2023 net revenue figure...")
  - If some steps returned "not found in documents," acknowledge the gap
    honestly rather than making up a number
  - Do not simply list the steps and results verbatim — synthesize them into
    a natural, direct answer
"""


def make_synthesizer(llm):
    def synthesizer(state: AnalystState) -> dict:
        plan = state["plan"]
        step_results = state["step_results"]

        steps_and_results = "\n".join(
            f"Step {i + 1}: {step}\nResult: {result}"
            for i, (step, result) in enumerate(zip(plan, step_results, strict=False))
        )

        original_question = state["messages"][0].content

        response = llm.invoke(
            [
                {"role": "system", "content": SYNTHESIS_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Original question: {original_question}\n\n"
                        f"Plan and results:\n{steps_and_results}"
                    ),
                },
            ]
        )

        final_answer = response.content.strip()

        return {
            "final_answer": final_answer,
            "messages": [AIMessage(content=final_answer)],
        }

    return synthesizer