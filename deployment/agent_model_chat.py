"""ChatAgent wrapper around the Document Analyst graph (Bonus B).

agents.deploy() requires the model's output to conform to the Agent Framework
chat schema (ChatAgentResponse), but our graph returns its full raw state. This
wraps the SAME compiled graph in MLflow's ChatAgent interface so the output is a
single assistant message, which agents.deploy() accepts. The graph itself is
unchanged.

Must import cleanly:  python -c "import deployment.agent_model_chat"
"""

from __future__ import annotations

import mlflow
import uuid
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import ChatAgentChunk, ChatAgentMessage, ChatAgentResponse

from agent.graph import build_graph, load_mcp_tools
from config import get_chat_llm, get_settings
from rag.store import get_retriever

# Validate env + build production clients at import time (same as Part 2).
_settings = get_settings()

def _build_llm():
    """LLM for the agents.deploy() path.

    agents.deploy() uses automatic auth and does NOT inject DATABRICKS_TOKEN,
    so ChatOpenAI(api_key=...) has no credential. ChatDatabricks uses the
    serving endpoint's automatic auth context instead. Falls back to the
    normal ChatOpenAI factory locally (where the token IS present).
    """
    settings = get_settings()
    if settings["token"]:
        # Local / Part 2 style: explicit token available.
        return get_chat_llm()
    # agents.deploy() serving container: use automatic auth.
    from databricks_langchain import ChatDatabricks
    return ChatDatabricks(endpoint=settings["model"], temperature=0.0)

_llm = _build_llm()
_retriever = get_retriever()
_tools = load_mcp_tools()

_graph = build_graph(llm=_llm, retriever=_retriever, tools=_tools)


class DocumentAnalystChatAgent(ChatAgent):
    """Adapts the LangGraph Document Analyst to the ChatAgent contract."""

    def predict(
        self,
        messages: list[ChatAgentMessage],
        context=None,
        custom_inputs=None,
    ) -> ChatAgentResponse:
        # Convert incoming ChatAgent messages -> the plain dicts our graph reads.
        graph_messages = [
            {"role": m.role, "content": m.content} for m in messages
        ]

        result = _graph.invoke({"messages": graph_messages})

        # Our synthesizer writes the answer to final_answer (and appends an
        # AIMessage). Return it as a single assistant message.
        answer = result.get("final_answer")
        if not answer and result.get("messages"):
            last = result["messages"][-1]
            answer = getattr(last, "content", None) or last.get("content", "")

        return ChatAgentResponse(
            messages=[
                ChatAgentMessage(
                    role="assistant",
                    content=answer or "",
                    id=str(uuid.uuid4()),
                )
            ]
        )


AGENT = DocumentAnalystChatAgent()
mlflow.models.set_model(AGENT)