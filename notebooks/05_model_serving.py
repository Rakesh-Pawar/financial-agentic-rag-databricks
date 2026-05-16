# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 05 · Model Serving — Deploy REST Endpoint
# MAGIC
# MAGIC **Purpose:** Deploy the registered MLflow model as a scalable REST API
# MAGIC using Databricks Model Serving with:
# MAGIC - Auto-scaling (scale to zero when idle)
# MAGIC - Inference table logging (all requests/responses saved to Delta)
# MAGIC - A/B traffic splitting (champion vs. challenger)
# MAGIC - Built-in rate limiting & authentication via Databricks PAT

# COMMAND ----------
# MAGIC %md ## Imports & Config

# COMMAND ----------

import time
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput, ServedModelInput, ServedModelInputWorkloadSize,
    AutoCaptureConfigInput
)
import mlflow
from mlflow import MlflowClient

CATALOG          = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA           = spark.conf.get("fin_rag.schema",       "financial_rag")
FULL_SCHEMA      = spark.conf.get("fin_rag.full_schema",  f"{CATALOG}.{SCHEMA}")
REGISTERED_MODEL = f"{FULL_SCHEMA}.financial_agentic_rag_chain"
SERVING_ENDPOINT = "financial-agentic-rag-endpoint"

w      = WorkspaceClient()
client = MlflowClient()

print(f"Registered model : {REGISTERED_MODEL}")
print(f"Serving endpoint : {SERVING_ENDPOINT}")

# COMMAND ----------
# MAGIC %md ## Step 1 — Get Champion Model Version

# COMMAND ----------

champion_version = client.get_model_version_by_alias(
    name=REGISTERED_MODEL, alias="champion"
).version

print(f"✅ Champion version: {champion_version}")

# COMMAND ----------
# MAGIC %md ## Step 2 — Create or Update Model Serving Endpoint

# COMMAND ----------

def get_or_create_endpoint(endpoint_name: str, model_name: str, model_version: str):
    """
    Idempotent: creates the endpoint on first call; updates served model version
    on subsequent calls. Waits until endpoint is IN_SERVICE.
    """
    # ── Inference table: every request/response logged to Delta ──────────────
    auto_capture = AutoCaptureConfigInput(
        catalog_name = CATALOG,
        schema_name  = SCHEMA,
        table_name_prefix = "rag_inference",
        enabled      = True,
    )

    # ── Served model config ───────────────────────────────────────────────────
    served_model = ServedModelInput(
        model_name            = model_name,
        model_version         = model_version,
        workload_size         = ServedModelInputWorkloadSize.SMALL,
        scale_to_zero_enabled = True,
        name                  = "champion",
    )

    endpoint_config = EndpointCoreConfigInput(served_models=[served_model])

    # ── Check if endpoint exists ──────────────────────────────────────────────
    existing = [e.name for e in w.serving_endpoints.list()]

    if endpoint_name in existing:
        print(f"ℹ️  Endpoint '{endpoint_name}' exists — updating to version {model_version} …")
        w.serving_endpoints.update_config(
            name   = endpoint_name,
            served_models = [served_model],
        )
    else:
        print(f"Creating endpoint '{endpoint_name}' …")
        w.serving_endpoints.create(
            name          = endpoint_name,
            config        = endpoint_config,
            auto_capture_config = auto_capture,
        )

    # ── Wait for IN_SERVICE ───────────────────────────────────────────────────
    _wait_for_endpoint(endpoint_name)


def _wait_for_endpoint(endpoint_name: str, timeout_mins: int = 25):
    start = time.time()
    while time.time() - start < timeout_mins * 60:
        ep     = w.serving_endpoints.get(endpoint_name)
        state  = ep.state.ready.value if ep.state and ep.state.ready else "UNKNOWN"
        config = ep.state.config_update.value if ep.state and ep.state.config_update else ""
        print(f"  … state={state}  config_update={config}")
        if state == "READY":
            print(f"✅ Endpoint '{endpoint_name}' is READY")
            return
        time.sleep(30)
    raise TimeoutError(f"Endpoint '{endpoint_name}' not ready after {timeout_mins} min")


get_or_create_endpoint(
    endpoint_name = SERVING_ENDPOINT,
    model_name    = REGISTERED_MODEL,
    model_version = champion_version,
)

# COMMAND ----------
# MAGIC %md ## Step 3 — Smoke Test the REST Endpoint

# COMMAND ----------

import requests
import json

# Get workspace URL and PAT from environment
WORKSPACE_URL = spark.conf.get("spark.databricks.workspaceUrl", "")
if not WORKSPACE_URL.startswith("http"):
    WORKSPACE_URL = f"https://{WORKSPACE_URL}"

TOKEN = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

endpoint_url = f"{WORKSPACE_URL}/serving-endpoints/{SERVING_ENDPOINT}/invocations"

def query_endpoint(question: str) -> dict:
    """Send a question to the deployed serving endpoint."""
    payload = {
        "dataframe_records": [
            {
                "messages": [{"role": "user", "content": question}]
            }
        ]
    }
    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type":  "application/json",
    }
    resp = requests.post(endpoint_url, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()
    return resp.json()


print(f"Endpoint URL: {endpoint_url}\n")

# ── Run test queries ──────────────────────────────────────────────────────────
test_queries = [
    "What were Apple's key risk factors in the latest 10-K?",
    "Compare EBITDA margins between Microsoft and Google.",
    "What is JPMorgan's exposure to credit risk?",
]

for q in test_queries:
    print(f"\n❓ {q}")
    try:
        result = query_endpoint(q)
        predictions = result.get("predictions", [{}])
        answer = predictions[0].get("answer", "No answer returned") if predictions else str(result)
        print(f"📋 {answer[:400]} …")
    except Exception as e:
        print(f"❌ Error: {e}")

# COMMAND ----------
# MAGIC %md ## Step 4 — (Optional) A/B Testing — Add Challenger Model

# COMMAND ----------

# Uncomment this block when you have a challenger version to A/B test
# challenger_version = "2"
#
# w.serving_endpoints.update_config(
#     name = SERVING_ENDPOINT,
#     served_models = [
#         ServedModelInput(
#             model_name=REGISTERED_MODEL, model_version=champion_version,
#             workload_size=ServedModelInputWorkloadSize.SMALL,
#             scale_to_zero_enabled=True, name="champion",
#             traffic_percentage=80,
#         ),
#         ServedModelInput(
#             model_name=REGISTERED_MODEL, model_version=challenger_version,
#             workload_size=ServedModelInputWorkloadSize.SMALL,
#             scale_to_zero_enabled=True, name="challenger",
#             traffic_percentage=20,
#         ),
#     ]
# )
# print("✅ A/B test configured: 80% champion / 20% challenger")

print("ℹ️  A/B testing block is commented out — uncomment when a challenger version is ready.")

# COMMAND ----------
# MAGIC %md ## Step 5 — View Inference Logs

# COMMAND ----------

# After some queries, the inference table captures every request/response
try:
    inference_table = f"{FULL_SCHEMA}.rag_inference_request"
    display(
        spark.table(inference_table)
        .orderBy("timestamp", ascending=False)
        .limit(10)
    )
except Exception:
    print("ℹ️  Inference table not yet populated — make some API calls first.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Model Serving Complete ✅
# MAGIC
# MAGIC | Item | Value |
# MAGIC |------|-------|
# MAGIC | Endpoint URL | `{WORKSPACE_URL}/serving-endpoints/financial-agentic-rag-endpoint/invocations` |
# MAGIC | Authentication | Databricks PAT (`Authorization: Bearer <token>`) |
# MAGIC | Input format | `{"dataframe_records": [{"messages": [{"role":"user","content":"..."}]}]}` |
# MAGIC | Scale to zero | ✅ Enabled |
# MAGIC | Inference logging | ✅ Delta table `rag_inference_request` |
# MAGIC
# MAGIC **Next →** Run `06_evaluation.py` to measure RAG quality.
