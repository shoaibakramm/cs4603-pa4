"""Log, register, and serve the Document Analyst (Tasks 2.2 + 2.3).

Run:  uv run python deployment/deploy.py

TODO:
  - `log_and_register()`: set registry uri to 'databricks-uc', log the model via
    `mlflow.langchain.log_model(lc_model="deployment/agent_model.py", name=...,
    code_paths=[...], pip_requirements=[...], input_example={...})`, then
    `mlflow.register_model(...)` into $UC_CATALOG.$UC_SCHEMA.<model>.
  - `create_or_update_endpoint(uc_name, version)`: create/update a Model Serving
    endpoint with `WorkspaceClient().serving_endpoints`, workload_size='Small',
    scale_to_zero_enabled=True, and environment_vars supplied as secret refs
    ({{secrets/cs4603-deploy/...}}). Wait for READY and print the URL.
"""

from __future__ import annotations

import os
import time
from databricks.sdk.service.serving import EndpointStateConfigUpdate


import mlflow
from mlflow.models.resources import (
    DatabricksServingEndpoint,
    DatabricksVectorSearchIndex,
)
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    EndpointStateReady,
    ServedEntityInput,
)

from config import get_settings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = "shoaibakram_document_analyst"
SECRET_SCOPE = "cs4603-deploy"


def log_and_register():
    settings = get_settings()
    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment("/Shared/pa4_shoaibakram_document_analyst")

    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            lc_model=os.path.join(os.path.dirname(__file__), "agent_model.py"),
            name="agent",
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

    return uc_name, registered.version


def create_or_update_endpoint(uc_name: str, version: str) -> str:
    settings = get_settings()
    w = WorkspaceClient(host=settings["host"], token=settings["token"])

    endpoint_name = os.environ.get("SERVING_ENDPOINT_NAME", "shoaibakram-document-analyst")

    served_entity = ServedEntityInput(
        entity_name=uc_name,
        entity_version=version,
        workload_size="Small",
        scale_to_zero_enabled=True,
        environment_vars={
            "DATABRICKS_HOST": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_HOST}}}}",
            "DATABRICKS_TOKEN": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_TOKEN}}}}",
            "DATABRICKS_MODEL": f"{{{{secrets/{SECRET_SCOPE}/DATABRICKS_MODEL}}}}",
            "VECTOR_SEARCH_ENDPOINT": settings["vs_endpoint"],
            "VECTOR_SEARCH_INDEX": settings["vs_index"],
            "EMBEDDINGS_ENDPOINT": settings["embeddings"],
        },
    )

    existing = [e.name for e in w.serving_endpoints.list()]

    if endpoint_name not in existing:
        print(f"Creating endpoint '{endpoint_name}'...")
        w.serving_endpoints.create(
            name=endpoint_name,
            config=EndpointCoreConfigInput(name=endpoint_name, served_entities=[served_entity]),
        )
    else:
        print(f"Updating endpoint '{endpoint_name}'...")
        w.serving_endpoints.update_config(
            name=endpoint_name,
            served_entities=[served_entity],
        )

    while True:
        status = w.serving_endpoints.get(endpoint_name)
        ready = status.state.ready if status.state else None
        cfg = status.state.config_update if status.state else None
        print(f"ready={ready} config_update={cfg}")
        if ready == EndpointStateReady.READY:
            break
        if cfg == EndpointStateConfigUpdate.UPDATE_FAILED:
            raise RuntimeError(f"'{endpoint_name}' UPDATE_FAILED — check service logs.")
        time.sleep(30)

    url = f"{settings['host']}/serving-endpoints/{endpoint_name}/invocations"
    print(f"Endpoint READY. URL: {url}")
    return url


if __name__ == "__main__":
    name, ver = log_and_register()
    create_or_update_endpoint(name, ver)