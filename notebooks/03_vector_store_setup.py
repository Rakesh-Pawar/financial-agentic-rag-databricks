# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 03 · Vector Store Setup — Mosaic AI Vector Search
# MAGIC
# MAGIC **Purpose:** Create and populate the Databricks Vector Search endpoint and index.
# MAGIC
# MAGIC ## Architecture
# MAGIC ```
# MAGIC Silver Delta Table  (silver_chunked_documents)
# MAGIC         │
# MAGIC         │  Delta Sync (automatic, triggered or continuous)
# MAGIC         ▼
# MAGIC  ┌─────────────────────────────────────────────┐
# MAGIC  │   Mosaic AI Vector Search Endpoint           │
# MAGIC  │                                             │
# MAGIC  │   Index: silver_chunked_documents_vs_index  │
# MAGIC  │   Embedding: databricks-bge-large-en         │
# MAGIC  │   Metric: cosine similarity                  │
# MAGIC  │   Type: DELTA_SYNC (auto-updates from Delta) │
# MAGIC  └─────────────────────────────────────────────┘
# MAGIC         │
# MAGIC         │  similarity_search(query, k=8)
# MAGIC         ▼
# MAGIC     Retrieved Chunks → Agent Pipeline
# MAGIC ```
# MAGIC
# MAGIC ## Why Mosaic AI Vector Search?
# MAGIC - **Governed by Unity Catalog** – same permissions as your Delta tables
# MAGIC - **Delta Sync** – automatically stays in sync as new filings are ingested
# MAGIC - **No external infra** – fully managed inside Databricks
# MAGIC - **Hybrid search** – vector + keyword (BM25) in one call

# COMMAND ----------
# MAGIC %md ## Imports & Config

# COMMAND ----------

import time
from databricks.vector_search.client import VectorSearchClient
from databricks.sdk import WorkspaceClient
import mlflow

CATALOG     = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA      = spark.conf.get("fin_rag.schema",       "financial_rag")
FULL_SCHEMA = spark.conf.get("fin_rag.full_schema",  f"{CATALOG}.{SCHEMA}")

VS_ENDPOINT   = spark.conf.get("fin_rag.vs_endpoint", "fin-rag-vs-endpoint")
VS_INDEX_NAME = spark.conf.get("fin_rag.vs_index",
                "fin_rag_catalog.financial_rag.silver_chunked_documents_vs_index")
SOURCE_TABLE  = f"{FULL_SCHEMA}.silver_chunked_documents"
EMBED_ENDPOINT = spark.conf.get("fin_rag.embedding_endpoint", "databricks-bge-large-en")

# Primary key and text column the index will embed
PK_COL     = "chunk_id"
TEXT_COL   = "chunk_text"

vsc = VectorSearchClient(disable_notice=True)
w   = WorkspaceClient()

print(f"VS Endpoint : {VS_ENDPOINT}")
print(f"VS Index    : {VS_INDEX_NAME}")
print(f"Source table: {SOURCE_TABLE}")

# COMMAND ----------
# MAGIC %md ## Step 1 — Create Vector Search Endpoint

# COMMAND ----------

def create_vs_endpoint(endpoint_name: str):
    """Create VS endpoint if it doesn't exist; wait until ONLINE."""
    existing = [e.name for e in vsc.list_endpoints().get("endpoints", [])]

    if endpoint_name in existing:
        status = vsc.get_endpoint(endpoint_name)["endpoint_status"]["state"]
        print(f"ℹ️  Endpoint '{endpoint_name}' already exists — state: {status}")
        if status != "ONLINE":
            _wait_for_endpoint(endpoint_name)
        return

    print(f"Creating endpoint '{endpoint_name}' …")
    vsc.create_endpoint(name=endpoint_name, endpoint_type="STANDARD")
    _wait_for_endpoint(endpoint_name)


def _wait_for_endpoint(endpoint_name: str, timeout_mins: int = 20):
    start = time.time()
    while time.time() - start < timeout_mins * 60:
        state = vsc.get_endpoint(endpoint_name)["endpoint_status"]["state"]
        print(f"  … endpoint state: {state}")
        if state == "ONLINE":
            print(f"✅ Endpoint '{endpoint_name}' is ONLINE")
            return
        time.sleep(30)
    raise TimeoutError(f"Endpoint '{endpoint_name}' did not become ONLINE in {timeout_mins} min")


create_vs_endpoint(VS_ENDPOINT)

# COMMAND ----------
# MAGIC %md ## Step 2 — Create or Refresh the Delta Sync Index

# COMMAND ----------

def create_delta_sync_index(endpoint_name: str, index_name: str,
                             source_table: str, pk_col: str, text_col: str,
                             embed_endpoint: str):
    """
    Create a DELTA_SYNC index backed by the Silver table.
    The index auto-re-syncs whenever the source Delta table changes.
    """
    existing_indices = [
        i["name"] for i in vsc.list_indexes(endpoint_name).get("vector_indexes", [])
    ]

    if index_name in existing_indices:
        print(f"ℹ️  Index '{index_name}' already exists — triggering sync …")
        vsc.get_index(endpoint_name, index_name).sync()
        _wait_for_index(endpoint_name, index_name)
        return

    print(f"Creating index '{index_name}' …")

    # Metadata columns to store alongside the vector (filterable / returnable)
    columns_to_sync = [
        "chunk_id", "filing_id", "ticker", "company_name",
        "filing_type", "period_of_report", "section_name",
        "chunk_index", "chunk_text", "token_count",
    ]

    vsc.create_delta_sync_index(
        endpoint_name=endpoint_name,
        index_name=index_name,
        source_table_name=source_table,
        pipeline_type="TRIGGERED",           # use CONTINUOUS for real-time
        primary_key=pk_col,
        embedding_source_column=text_col,
        embedding_model_endpoint_name=embed_endpoint,
        # columns_to_sync=columns_to_sync,   # Uncomment to restrict columns
    )

    _wait_for_index(endpoint_name, index_name)


def _wait_for_index(endpoint_name: str, index_name: str, timeout_mins: int = 30):
    start = time.time()
    while time.time() - start < timeout_mins * 60:
        status = vsc.get_index(endpoint_name, index_name).describe()
        state  = status.get("status", {}).get("ready", False)
        detail = status.get("status", {}).get("message", "")
        print(f"  … index ready={state}  {detail}")
        if state:
            print(f"✅ Index '{index_name}' is READY")
            return
        time.sleep(30)
    raise TimeoutError(f"Index '{index_name}' not ready after {timeout_mins} min")


create_delta_sync_index(
    endpoint_name  = VS_ENDPOINT,
    index_name     = VS_INDEX_NAME,
    source_table   = SOURCE_TABLE,
    pk_col         = PK_COL,
    text_col       = TEXT_COL,
    embed_endpoint = EMBED_ENDPOINT,
)

# COMMAND ----------
# MAGIC %md ## Step 3 — Test Similarity Search

# COMMAND ----------

def similarity_search(query: str, k: int = 5, filters: dict = None):
    """
    Perform vector similarity search against the index.

    Args:
        query   : Natural language question
        k       : Number of results to return
        filters : Optional metadata filters, e.g. {"ticker": "AAPL"}
    """
    index = vsc.get_index(VS_ENDPOINT, VS_INDEX_NAME)
    kwargs = dict(
        query_text     = query,
        columns        = ["chunk_id", "ticker", "company_name", "filing_type",
                          "period_of_report", "section_name", "chunk_text"],
        num_results    = k,
    )
    if filters:
        kwargs["filters"] = filters

    results = index.similarity_search(**kwargs)
    return results.get("result", {}).get("data_array", [])


# ── Test queries ─────────────────────────────────────────────────────────────
print("── Test 1: Risk factors for Apple ───────────────────────────")
results = similarity_search("What are the main risk factors for Apple?", k=3,
                            filters={"ticker": "AAPL"})
for i, row in enumerate(results, 1):
    ticker  = row[1]
    ftype   = row[3]
    period  = row[4]
    section = row[5]
    preview = row[6][:250] if row[6] else ""
    score   = row[-1] if len(row) > 7 else "N/A"
    print(f"\n  [{i}] {ticker} | {ftype} | {period} | {section}")
    print(f"      Score : {score}")
    print(f"      Text  : {preview} …")

print("\n── Test 2: Revenue trends (all companies) ────────────────────")
results2 = similarity_search("total revenue and net income trends", k=3)
for i, row in enumerate(results2, 1):
    print(f"  [{i}] {row[1]} | {row[3]} | {row[4]} | score={row[-1]}")

# COMMAND ----------
# MAGIC %md ## Step 4 — Log Index Metadata to MLflow

# COMMAND ----------

mlflow.set_experiment("/Shared/financial_agentic_rag/03_vector_store_setup")

with mlflow.start_run(run_name="vector_index_creation"):
    index_desc = vsc.get_index(VS_ENDPOINT, VS_INDEX_NAME).describe()
    status     = index_desc.get("status", {})
    num_docs   = status.get("indexed_row_count", 0)

    mlflow.log_param("vs_endpoint",      VS_ENDPOINT)
    mlflow.log_param("vs_index",         VS_INDEX_NAME)
    mlflow.log_param("source_table",     SOURCE_TABLE)
    mlflow.log_param("embedding_model",  EMBED_ENDPOINT)
    mlflow.log_param("primary_key",      PK_COL)
    mlflow.log_param("text_column",      TEXT_COL)
    mlflow.log_metric("indexed_docs",    int(num_docs))

    print(f"\n✅ MLflow logged | indexed_docs={num_docs}")
    print(f"   Index status : {status}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Vector Store Setup Complete ✅
# MAGIC
# MAGIC | Item | Value |
# MAGIC |------|-------|
# MAGIC | Endpoint | `fin-rag-vs-endpoint` |
# MAGIC | Index | `silver_chunked_documents_vs_index` |
# MAGIC | Embedding model | `databricks-bge-large-en` (1024-dim) |
# MAGIC | Sync type | `DELTA_SYNC / TRIGGERED` |
# MAGIC | Indexed documents | see MLflow metric |
# MAGIC
# MAGIC **Next →** Run `04_agentic_rag_pipeline.py` to build the LangChain agent.
