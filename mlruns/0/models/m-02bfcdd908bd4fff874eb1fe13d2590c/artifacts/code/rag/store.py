"""Vector Search retriever factory (Task 1.4 support / rag/store.py).

TODO: Implement `get_retriever(k=4)` that returns a LangChain retriever over the
Databricks Vector Search index built by `ingest.py`, using
`DatabricksVectorSearch` from `databricks_langchain`. Read endpoint/index names
from config.get_settings(). This exact retriever is reused by the deployed model.
"""

from __future__ import annotations

from config import get_settings

TEXT_COLUMN = "chunk_to_retrieve"
# Note: corrected from the skeleton's ["chunk_id", "source", "page"] — our
# chunks table (built in Task 0.3) has columns chunk_id, chunk_to_retrieve,
# chunk_to_embed, source_uri. There is no "source" or "page" column.
CITATION_COLUMNS = ["chunk_id", "source_uri"]


def get_vector_store():
    from databricks_langchain import DatabricksVectorSearch

    settings = get_settings()
    return DatabricksVectorSearch(
        endpoint=settings["vs_endpoint"],
        index_name=settings["vs_index"],
        columns=CITATION_COLUMNS,
    )

def get_retriever(k: int = 4):
    return get_vector_store().as_retriever(search_kwargs={"k": k})