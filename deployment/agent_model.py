"""MLflow models-from-code definition (Task 2.1).

TODO: Make this file self-contained so MLflow can serialise it:
  - validate DATABRICKS_HOST/TOKEN/MODEL at import time (clear error if missing),
  - rebuild the graph with production clients (LLM, Vector Search retriever,
    MCP tools),
  - end with `mlflow.models.set_model(graph)`.

Must import cleanly:  python -c "import deployment.agent_model"
"""

from __future__ import annotations

import mlflow

from agent.graph import build_graph, load_mcp_tools
from config import get_chat_llm, get_settings
from rag.store import get_retriever

# Validate required env vars at import time. config.get_settings() already
# raises a clear OSError naming the exact missing variable (via _require),
# so calling it here surfaces a readable error in serving logs instead of a
# cryptic DEPLOYMENT_FAILED with no explanation.
_settings = get_settings()

llm = get_chat_llm()
retriever = get_retriever()
tools = load_mcp_tools()

graph = build_graph(llm=llm, retriever=retriever, tools=tools)

mlflow.models.set_model(graph)