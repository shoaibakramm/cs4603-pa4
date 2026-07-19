"""Bonus B — deploy via the databricks-agents SDK (deployment/deploy_agents.py).

Logs + registers the model (same pattern as deploy.py), then calls
databricks.agents.deploy(...) to provision the serving endpoint AND the Review
App in one call, with automatic authentication (no secret scope). Prints the
endpoint name and the review URL.
"""

from __future__ import annotations

import os

import mlflow
from databricks import agents
from mlflow.models.resources import (
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
)

from config import get_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = "shoaibakram_document_analyst"


def main() -> None:
    settings = get_settings()
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment("/Shared/pa4_shoaibakram_document_analyst")

    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(
            name="agent",
            python_model=os.path.join(os.path.dirname(__file__), "agent_model_chat.py"),
            code_paths=[
                os.path.join(ROOT, "agent"),
                os.path.join(ROOT, "rag"),
                os.path.join(ROOT, "tools"),
                os.path.join(ROOT, "config.py"),
            ],
            pip_requirements=[
                "mlflow>=2.16.0",
                "langgraph>=0.2.0",
                "langchain>=0.3.0",
                "langchain-core>=0.3.0",
                "langchain-openai>=0.2.0",
                "databricks-langchain>=0.1.0",
                "databricks-vectorsearch>=0.40",
                "databricks-sdk>=0.23.0",
                "databricks-agents>=1.0.0",
                "mcp>=1.0.0",
                "langchain-mcp-adapters>=0.0.5",
                "python-dotenv>=1.0.0",
            ],
            input_example={
                "messages": [{"role": "user", "content": "What was the revenue?"}]
            },
            resources=[
                DatabricksVectorSearchIndex(index_name=settings["vs_index"]),
                DatabricksServingEndpoint(endpoint_name=settings["model"]),
            ],
        )

    uc_catalog = os.environ.get("UC_CATALOG", "cs4603")
    uc_schema = os.environ.get("UC_SCHEMA", "default")
    uc_name = f"{uc_catalog}.{uc_schema}.{MODEL_NAME}"

    registered = mlflow.register_model(model_info.model_uri, uc_name)
    print(f"Registered model: {uc_name}, version {registered.version}")

    # The one difference from Part 2: deploy via agents.deploy() instead of
    # building the endpoint by hand. Auth is automatic (no secret scope); we
    # still pass the non-secret Vector Search config the retriever needs.
    deployment = agents.deploy(
        model_name=uc_name,
        model_version=int(registered.version),
        scale_to_zero=True,
        environment_vars={
            "DATABRICKS_MODEL": settings["model"],
            "VECTOR_SEARCH_ENDPOINT": settings["vs_endpoint"],
            "VECTOR_SEARCH_INDEX": settings["vs_index"],
            "EMBEDDINGS_ENDPOINT": settings["embeddings"],
        },
    )

    print("Endpoint name:", deployment.endpoint_name)
    print("Review App URL:", deployment.review_app_url)


if __name__ == "__main__":
    main()