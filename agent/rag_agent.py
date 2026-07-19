"""RAG agent node (Task 1.4) — retrieves from Databricks Vector Search.

TODO: Implement `make_rag_agent(retriever, llm)` returning a node that:
  - retrieves top-k chunks for the current step,
  - formats them with [source: file, p.N] citations,
  - extracts a single cited fact via the LLM (or 'not found in documents'),
  - appends the fact to step_results and increments current_step_index.
Reuse `rag/store.py::get_retriever()` so local and deployed retrieval match.
"""

from __future__ import annotations

from agent.state import AnalystState

EXTRACTION_PROMPT = """You are a financial document analyst. You are given a
specific step from a research plan, and a set of retrieved document excerpts.

Answer the step using ONLY the information in the excerpts below. Cite the
source_uri for any fact you use, in the form [source: <source_uri>].

If the excerpts do not contain the information needed to answer the step,
respond with exactly: not found in documents
"""


def format_docs(docs) -> str:
    """Format retrieved documents with source citations.

    Note: our index's metadata only exposes `chunk_id` and `source_uri`
    (no page number field exists in the underlying chunks table), so
    citations are of the form [source: <source_uri>] rather than
    [source: file, p.N].
    """
    if not docs:
        return "No documents retrieved."

    formatted = []
    for doc in docs:
        source = doc.metadata.get("source_uri", "unknown source")
        formatted.append(f"[source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def make_rag_agent(retriever, llm):
    def rag_agent(state: AnalystState) -> dict:
        plan = state["plan"]
        idx = state["current_step_index"]
        current_step = plan[idx]

        docs = retriever.invoke(current_step)

        if not docs:
            fact = "not found in documents"
        else:
            context = format_docs(docs)
            response = llm.invoke(
                [
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {
                        "role": "user",
                        "content": f"Step: {current_step}\n\nRetrieved excerpts:\n{context}",
                    },
                ]
            )
            fact = response.content.strip()

        step_results = state["step_results"] + [fact]
        return {
            "step_results": step_results,
            "current_step_index": idx + 1,
        }

    return rag_agent