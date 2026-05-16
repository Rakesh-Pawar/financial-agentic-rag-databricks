# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 00 · Environment Setup & Unity Catalog Bootstrap
# MAGIC
# MAGIC **Purpose:** One-time setup that every subsequent notebook depends on.
# MAGIC
# MAGIC | Step | What happens |
# MAGIC |------|-------------|
# MAGIC | 1 | Install Python dependencies into the cluster |
# MAGIC | 2 | Load master `config.yml` from the repo |
# MAGIC | 3 | Create Unity Catalog **catalog → schema → volumes** |
# MAGIC | 4 | Verify Databricks Foundation Model API connectivity |
# MAGIC | 5 | Persist config values as cluster-scoped Spark conf for reuse |
# MAGIC
# MAGIC **Run once per new workspace / cluster.**

# COMMAND ----------
# MAGIC %md ## 1 · Install Dependencies

# COMMAND ----------

# MAGIC %pip install -q \
# MAGIC     databricks-vectorsearch==0.40 \
# MAGIC     databricks-sdk==0.28.0 \
# MAGIC     langchain==0.3.0 \
# MAGIC     langchain-community==0.3.0 \
# MAGIC     langchain-databricks==0.1.0 \
# MAGIC     mlflow[databricks]==2.16.0 \
# MAGIC     pyyaml==6.0.1 \
# MAGIC     sec-edgar-downloader==5.0.2 \
# MAGIC     unstructured[pdf,html]==0.15.0 \
# MAGIC     tiktoken==0.7.0 \
# MAGIC     sentence-transformers==3.2.1 \
# MAGIC     flashrank==0.2.9 \
# MAGIC     pydantic==2.8.2 \
# MAGIC     tenacity==8.5.0 \
# MAGIC     pandas==2.2.2 \
# MAGIC     pyarrow==17.0.0

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------
# MAGIC %md ## 2 · Load Configuration

# COMMAND ----------

import yaml
import os
from pathlib import Path

# ── Locate config.yml (works both from Repo checkout and DBFS copy) ──────────
REPO_ROOT = Path("/Workspace/Repos")  # adjust if your repo path differs
CONFIG_PATH = REPO_ROOT / "financial-agentic-rag-databricks/config/config.yml"

if not CONFIG_PATH.exists():
    # Fallback: config uploaded to the Volume
    CONFIG_PATH = Path(
        "/Volumes/fin_rag_catalog/financial_rag/raw_filings/config.yml"
    )

with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

# Shortcuts used throughout all notebooks
CATALOG   = CFG["databricks"]["catalog"]
SCHEMA    = CFG["databricks"]["schema"]
VOLUME    = CFG["databricks"]["volume"]
FULL_SCHEMA = f"{CATALOG}.{SCHEMA}"

print(f"✅ Config loaded  |  catalog={CATALOG}  schema={SCHEMA}")
print(yaml.dump(CFG, default_flow_style=False)[:500], "...")

# COMMAND ----------
# MAGIC %md ## 3 · Create Unity Catalog Resources

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import (
    CatalogInfo, SchemaInfo, VolumeInfo, VolumeType
)

w = WorkspaceClient()  # uses the built-in PAT / OAuth from the cluster context

def safe_create(resource_type: str, create_fn, **kwargs):
    """Create a UC resource; skip gracefully if it already exists."""
    try:
        result = create_fn(**kwargs)
        print(f"  ✅ Created {resource_type}: {kwargs.get('name', '')}")
        return result
    except Exception as e:
        if "already exists" in str(e).lower():
            print(f"  ℹ️  {resource_type} already exists – skipping")
        else:
            raise

print("── Unity Catalog bootstrap ──────────────────────────────")

# 3a. Catalog
safe_create("Catalog", w.catalogs.create, name=CATALOG, comment="Financial Agentic RAG Project")

# 3b. Schema
safe_create("Schema", w.schemas.create, name=SCHEMA, catalog_name=CATALOG,
            comment="All tables, models, and indexes for the RAG pipeline")

# 3c. Volume  (for raw PDF/HTML filings)
safe_create("Volume", w.volumes.create,
            catalog_name=CATALOG, schema_name=SCHEMA,
            name=VOLUME, volume_type=VolumeType.MANAGED,
            comment="Raw SEC EDGAR filings (PDF / HTML)")

# 3d. Volume for MLflow artifacts
safe_create("Volume", w.volumes.create,
            catalog_name=CATALOG, schema_name=SCHEMA,
            name="mlflow_artifacts", volume_type=VolumeType.MANAGED,
            comment="MLflow artifact storage")

# 3e. Volume for checkpoints
safe_create("Volume", w.volumes.create,
            catalog_name=CATALOG, schema_name=SCHEMA,
            name="checkpoints", volume_type=VolumeType.MANAGED,
            comment="Streaming checkpoint location")

# COMMAND ----------
# MAGIC %md ## 4 · Grant Privileges (adapt to your users/groups)

# COMMAND ----------

# ── Uncomment and edit groups as needed ─────────────────────────────────────
# spark.sql(f"GRANT USE CATALOG ON CATALOG {CATALOG} TO `data-scientists`")
# spark.sql(f"GRANT USE SCHEMA ON SCHEMA {FULL_SCHEMA} TO `data-scientists`")
# spark.sql(f"GRANT SELECT, MODIFY ON SCHEMA {FULL_SCHEMA} TO `data-scientists`")

print("ℹ️  Privilege grants commented out – edit group names and uncomment.")

# COMMAND ----------
# MAGIC %md ## 5 · Verify Foundation Model API Connectivity

# COMMAND ----------

import mlflow.deployments

deploy_client = mlflow.deployments.get_deploy_client("databricks")

# -- Test embedding endpoint --
test_embed_payload = {
    "input": ["What is the revenue of Apple in Q4 2024?"]
}
try:
    embed_response = deploy_client.predict(
        endpoint=CFG["embedding"]["endpoint_name"],
        inputs=test_embed_payload,
    )
    vec = embed_response["data"][0]["embedding"]
    print(f"✅ Embedding endpoint OK  |  vector dim = {len(vec)}")
except Exception as e:
    print(f"❌ Embedding endpoint error: {e}")

# -- Test LLM endpoint --
test_llm_payload = {
    "messages": [
        {"role": "system", "content": "You are a financial analyst."},
        {"role": "user",   "content": "In one sentence, what is a 10-K filing?"},
    ],
    "max_tokens": 64,
}
try:
    llm_response = deploy_client.predict(
        endpoint=CFG["llm"]["endpoint_name"],
        inputs=test_llm_payload,
    )
    reply = llm_response["choices"][0]["message"]["content"]
    print(f"✅ LLM endpoint OK  |  reply: {reply}")
except Exception as e:
    print(f"❌ LLM endpoint error: {e}")

# COMMAND ----------
# MAGIC %md ## 6 · Set Cluster-Scoped Spark Config (shared across notebooks)

# COMMAND ----------

# Store key config values in Spark conf so any notebook on this cluster can
# read them without re-loading the YAML.
spark.conf.set("fin_rag.catalog",           CATALOG)
spark.conf.set("fin_rag.schema",            SCHEMA)
spark.conf.set("fin_rag.full_schema",       FULL_SCHEMA)
spark.conf.set("fin_rag.volume",            VOLUME)
spark.conf.set("fin_rag.embedding_endpoint",CFG["embedding"]["endpoint_name"])
spark.conf.set("fin_rag.llm_endpoint",      CFG["llm"]["endpoint_name"])
spark.conf.set("fin_rag.vs_endpoint",       CFG["vector_search"]["endpoint_name"])
spark.conf.set("fin_rag.vs_index",          CFG["vector_search"]["index_name"])

print("✅ Spark conf set – all notebooks can read fin_rag.* keys")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Setup Complete ✅
# MAGIC
# MAGIC | Resource | Value |
# MAGIC |----------|-------|
# MAGIC | Catalog  | `fin_rag_catalog` |
# MAGIC | Schema   | `financial_rag` |
# MAGIC | Volume   | `raw_filings` |
# MAGIC | Embedding API | `databricks-bge-large-en` |
# MAGIC | LLM API  | `databricks-meta-llama-3-1-70b-instruct` |
# MAGIC
# MAGIC **Next →** Run `01_data_ingestion.py`
