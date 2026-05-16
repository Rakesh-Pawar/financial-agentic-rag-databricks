# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 07 · Workflow Orchestration — Automated Pipeline
# MAGIC
# MAGIC **Creates a Databricks Workflow (DAG) that runs the full pipeline:**
# MAGIC
# MAGIC ```
# MAGIC [Trigger: Daily 02:00 UTC]
# MAGIC        │
# MAGIC        ▼
# MAGIC  ┌─────────────────────┐
# MAGIC  │ Task 1              │
# MAGIC  │ sec_edgar_ingestion │  ← notebook 01
# MAGIC  └──────────┬──────────┘
# MAGIC             │ on_success
# MAGIC        ┌────▼────────────────┐
# MAGIC        │ Task 2              │
# MAGIC        │ data_processing     │  ← notebook 02
# MAGIC        └────┬────────────────┘
# MAGIC             │ on_success
# MAGIC        ┌────▼────────────────┐
# MAGIC        │ Task 3              │
# MAGIC        │ vector_index_sync   │  ← notebook 03 (sync only)
# MAGIC        └────┬────────────────┘
# MAGIC             │ on_success
# MAGIC        ┌────▼────────────────┐
# MAGIC        │ Task 4              │
# MAGIC        │ rag_evaluation      │  ← notebook 06
# MAGIC        └────┬────────────────┘
# MAGIC             │ on_success
# MAGIC        ┌────▼────────────────┐
# MAGIC        │ Task 5              │
# MAGIC        │ model_promotion     │  ← promotes if eval passes
# MAGIC        └─────────────────────┘
# MAGIC ```

# COMMAND ----------
# MAGIC %md ## Imports & Config

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()

CATALOG     = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA      = spark.conf.get("fin_rag.schema",       "financial_rag")
FULL_SCHEMA = spark.conf.get("fin_rag.full_schema",  f"{CATALOG}.{SCHEMA}")

# ── Resolve current cluster ID ────────────────────────────────────────────────
CLUSTER_ID = spark.conf.get("spark.databricks.clusterUsageTags.clusterId", "")
print(f"Current cluster: {CLUSTER_ID}")

# ── Repo path where notebooks live ───────────────────────────────────────────
REPO_BASE = "/Workspace/Repos/your-username/financial-agentic-rag-databricks/notebooks"
print(f"Notebooks repo: {REPO_BASE}")

# COMMAND ----------
# MAGIC %md ## Define the Workflow

# COMMAND ----------

WORKFLOW_NAME = "financial-agentic-rag-daily-pipeline"

# ── Cluster specification (shared job cluster, not interactive) ───────────────
job_cluster_spec = jobs.JobCluster(
    job_cluster_key = "rag_pipeline_cluster",
    new_cluster     = jobs.BaseClusterInfo(
        spark_version    = "15.4.x-scala2.12",
        node_type_id     = "Standard_DS3_v2",      # Azure: DS3_v2  |  AWS: i3.xlarge
        num_workers      = 2,
        autoscale        = jobs.AutoScale(min_workers=1, max_workers=4),
        spark_conf       = {
            "spark.databricks.delta.preview.enabled": "true",
            "spark.sql.adaptive.enabled":             "true",
        },
        azure_attributes = jobs.AzureAttributes(
            availability = jobs.AzureAvailability.SPOT_WITH_FALLBACK,
            spot_bid_max_price = -1,
        ),
        init_scripts = [],
        data_security_mode = jobs.DataSecurityMode.SINGLE_USER,
        runtime_engine = jobs.RuntimeEngine.PHOTON,
    )
)

# ── Task definitions ──────────────────────────────────────────────────────────
tasks = [
    # Task 1: Ingest SEC EDGAR filings
    jobs.Task(
        task_key      = "sec_edgar_ingestion",
        description   = "Download new SEC EDGAR filings → Bronze Delta table",
        job_cluster_key = "rag_pipeline_cluster",
        notebook_task = jobs.NotebookTask(
            notebook_path  = f"{REPO_BASE}/01_data_ingestion",
            base_parameters = {
                "tickers":      "AAPL,MSFT,GOOGL,AMZN,JPM,GS,BAC,NVDA",
                "filing_types": "10-K,10-Q",
                "years_back":   "3",
            },
        ),
        timeout_seconds = 3600,
        retry_on_timeout = False,
        max_retries = 1,
    ),

    # Task 2: Process & chunk documents → Silver
    jobs.Task(
        task_key       = "data_processing",
        description    = "Chunk and clean Bronze filings → Silver Delta table",
        depends_on     = [jobs.TaskDependency(task_key="sec_edgar_ingestion")],
        job_cluster_key = "rag_pipeline_cluster",
        notebook_task  = jobs.NotebookTask(
            notebook_path  = f"{REPO_BASE}/02_data_processing",
        ),
        timeout_seconds = 7200,
        max_retries = 0,
    ),

    # Task 3: Sync vector index
    jobs.Task(
        task_key       = "vector_index_sync",
        description    = "Trigger Mosaic AI Vector Search DELTA_SYNC",
        depends_on     = [jobs.TaskDependency(task_key="data_processing")],
        job_cluster_key = "rag_pipeline_cluster",
        notebook_task  = jobs.NotebookTask(
            notebook_path  = f"{REPO_BASE}/03_vector_store_setup",
            base_parameters = {"sync_only": "true"},
        ),
        timeout_seconds = 3600,
        max_retries = 1,
    ),

    # Task 4: Run evaluation
    jobs.Task(
        task_key       = "rag_evaluation",
        description    = "Evaluate RAG quality with LLM-as-judge",
        depends_on     = [jobs.TaskDependency(task_key="vector_index_sync")],
        job_cluster_key = "rag_pipeline_cluster",
        notebook_task  = jobs.NotebookTask(
            notebook_path  = f"{REPO_BASE}/06_evaluation",
        ),
        timeout_seconds = 3600,
        max_retries = 0,
    ),

    # Task 5: Conditional model promotion
    jobs.Task(
        task_key       = "model_promotion",
        description    = "Promote model to champion if eval thresholds met",
        depends_on     = [jobs.TaskDependency(task_key="rag_evaluation")],
        job_cluster_key = "rag_pipeline_cluster",
        notebook_task  = jobs.NotebookTask(
            notebook_path  = f"{REPO_BASE}/07_workflow_orchestration",
            base_parameters = {"task": "promote_champion"},
        ),
        timeout_seconds = 1800,
        max_retries = 0,
    ),
]

# ── Schedule: Daily at 02:00 UTC ──────────────────────────────────────────────
schedule = jobs.CronSchedule(
    quartz_cron_expression = "0 0 2 * * ?",  # every day at 02:00 UTC
    timezone_id            = "UTC",
    pause_status           = jobs.PauseStatus.UNPAUSED,
)

# ── Notification (email on failure) ──────────────────────────────────────────
email_notifications = jobs.JobEmailNotifications(
    on_failure = ["your-email@yourcompany.com"],
    on_success = [],
)

# ── Webhook notification (Slack / PagerDuty) ─────────────────────────────────
# webhook_notifications = jobs.WebhookNotifications(
#     on_failure=[jobs.Webhook(id="your-slack-webhook-id")]
# )

# COMMAND ----------
# MAGIC %md ## Create or Update the Workflow

# COMMAND ----------

def get_or_create_workflow():
    """Idempotent workflow creation: update if exists, create if not."""
    existing = {j.settings.name: j.job_id for j in w.jobs.list(name=WORKFLOW_NAME)}

    workflow_settings = dict(
        name                = WORKFLOW_NAME,
        tasks               = tasks,
        job_clusters        = [job_cluster_spec],
        schedule            = schedule,
        email_notifications = email_notifications,
        tags                = {
            "project":     "financial-agentic-rag",
            "team":        "mlplatform",
            "environment": "production",
        },
        max_concurrent_runs = 1,
        timeout_seconds     = 86400,  # 24-hour global timeout
        format              = jobs.Format.MULTI_TASK,
    )

    if WORKFLOW_NAME in existing:
        job_id = existing[WORKFLOW_NAME]
        w.jobs.reset(job_id=job_id, new_settings=jobs.JobSettings(**workflow_settings))
        print(f"✅ Updated workflow '{WORKFLOW_NAME}' (job_id={job_id})")
        return job_id
    else:
        created = w.jobs.create(**workflow_settings)
        print(f"✅ Created workflow '{WORKFLOW_NAME}' (job_id={created.job_id})")
        return created.job_id


job_id = get_or_create_workflow()

WORKSPACE_URL = spark.conf.get("spark.databricks.workspaceUrl", "")
print(f"\n🔗 View workflow: https://{WORKSPACE_URL}/#job/{job_id}")

# COMMAND ----------
# MAGIC %md ## Conditional Model Promotion (called by Task 5)

# COMMAND ----------

# This block runs when task_key == "promote_champion"
task_param = dbutils.widgets.get("task") if "task" in [w.name for w in dbutils.widgets.getAll()] else ""

if task_param == "promote_champion":
    import mlflow
    from mlflow import MlflowClient

    REGISTERED_MODEL = f"{FULL_SCHEMA}.financial_agentic_rag_chain"
    EVAL_TABLE       = f"{FULL_SCHEMA}.rag_eval_dataset"

    # ── Read latest eval metrics ──────────────────────────────────────────────
    try:
        eval_df = spark.table(EVAL_TABLE).toPandas()
        eval_df["faithfulness"]     = eval_df["faithfulness"].astype(float)
        eval_df["answer_relevance"] = eval_df["answer_relevance"].astype(float)
        eval_df["context_recall"]   = eval_df["context_recall"].astype(float)

        mean_faithfulness = eval_df["faithfulness"].mean()
        mean_relevance    = eval_df["answer_relevance"].mean()
        mean_recall       = eval_df["context_recall"].mean()

        THRESHOLDS = dict(faithfulness=0.75, answer_relevance=0.70, context_recall=0.65)

        passed = (
            mean_faithfulness >= THRESHOLDS["faithfulness"] and
            mean_relevance    >= THRESHOLDS["answer_relevance"] and
            mean_recall       >= THRESHOLDS["context_recall"]
        )

        print(f"Eval results: faithfulness={mean_faithfulness:.3f}, "
              f"relevance={mean_relevance:.3f}, recall={mean_recall:.3f}")
        print(f"Thresholds : {THRESHOLDS}")
        print(f"Passed     : {passed}")

        if passed:
            client    = MlflowClient()
            versions  = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
            latest    = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
            client.set_registered_model_alias(REGISTERED_MODEL, "champion", latest.version)
            print(f"✅ Version {latest.version} promoted to 'champion'")
        else:
            print("⚠️  Eval thresholds not met — model NOT promoted")
            raise Exception("RAG quality below threshold — pipeline blocked")
    except Exception as e:
        print(f"❌ Promotion error: {e}")
        raise
else:
    print("ℹ️  Workflow created/updated. Run manually or wait for scheduled trigger.")

# COMMAND ----------
# MAGIC %md ## Manual Trigger (for testing)

# COMMAND ----------

# Uncomment to trigger the workflow immediately
# run = w.jobs.run_now(job_id=job_id)
# print(f"✅ Triggered run: {run.run_id}")
# print(f"   Monitor: https://{WORKSPACE_URL}/#job/{job_id}/run/{run.run_id}")

print(f"ℹ️  To trigger manually, uncomment the run_now() block above.")
print(f"   Or use: w.jobs.run_now(job_id={job_id})")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Orchestration Setup Complete ✅
# MAGIC
# MAGIC The pipeline runs automatically every day at **02:00 UTC** and:
# MAGIC 1. Downloads new SEC filings
# MAGIC 2. Chunks and processes them into Silver
# MAGIC 3. Syncs the vector index
# MAGIC 4. Evaluates RAG quality
# MAGIC 5. Promotes champion model only if quality thresholds are met
