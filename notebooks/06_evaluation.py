# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 06 · RAG Evaluation — mlflow.evaluate()
# MAGIC
# MAGIC **Metrics computed:**
# MAGIC
# MAGIC | Metric | What it measures | Target |
# MAGIC |--------|-----------------|--------|
# MAGIC | `faithfulness` | Is the answer supported by retrieved chunks? | > 0.80 |
# MAGIC | `answer_relevance` | Does the answer address the question? | > 0.75 |
# MAGIC | `context_recall` | Are relevant chunks retrieved? | > 0.70 |
# MAGIC | `context_precision` | Are retrieved chunks relevant? | > 0.65 |
# MAGIC | `latency_p50` | Median end-to-end latency (seconds) | < 8s |
# MAGIC | `latency_p95` | 95th percentile latency | < 20s |
# MAGIC
# MAGIC **Judge model:** `databricks-meta-llama-3-1-70b-instruct` (LLM-as-a-Judge)

# COMMAND ----------
# MAGIC %md ## Imports & Config

# COMMAND ----------

import json
import time
import pandas as pd
import mlflow

from databricks.vector_search.client import VectorSearchClient
from langchain_databricks import ChatDatabricks

CATALOG          = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA           = spark.conf.get("fin_rag.schema",       "financial_rag")
FULL_SCHEMA      = spark.conf.get("fin_rag.full_schema",  f"{CATALOG}.{SCHEMA}")
REGISTERED_MODEL = f"{FULL_SCHEMA}.financial_agentic_rag_chain"
LLM_ENDPOINT     = spark.conf.get("fin_rag.llm_endpoint",
                   "databricks-meta-llama-3-1-70b-instruct")
VS_ENDPOINT      = spark.conf.get("fin_rag.vs_endpoint",  "fin-rag-vs-endpoint")
VS_INDEX_NAME    = spark.conf.get("fin_rag.vs_index",
                   "fin_rag_catalog.financial_rag.silver_chunked_documents_vs_index")
EVAL_TABLE       = f"{FULL_SCHEMA}.rag_eval_dataset"

mlflow.set_experiment("/Shared/financial_agentic_rag/06_evaluation")

# COMMAND ----------
# MAGIC %md ## Step 1 — Build / Load Evaluation Dataset

# COMMAND ----------

# ── Golden evaluation questions (domain-expert curated) ──────────────────────
# Format: question, ground_truth_answer, relevant_tickers
EVAL_QUESTIONS = [
    {
        "question": "What are the primary risk factors Apple disclosed in their most recent 10-K?",
        "ground_truth": (
            "Apple's primary risk factors include intense competition in markets including mobile "
            "communications, global/regional economic conditions, supply chain concentration risk "
            "with key suppliers in Asia, dependence on third-party software and services, "
            "cybersecurity threats, and regulatory/legal risks across jurisdictions."
        ),
        "ticker": "AAPL",
        "category": "risk_factors",
    },
    {
        "question": "How did Microsoft's cloud revenue (Azure) trend over the past three years?",
        "ground_truth": (
            "Microsoft's Intelligent Cloud segment, driven by Azure, has shown consistent "
            "double-digit growth. Azure revenue growth rates have been approximately 28-30% "
            "YoY, driven by enterprise adoption of cloud services and AI workloads."
        ),
        "ticker": "MSFT",
        "category": "revenue_trends",
    },
    {
        "question": "What is JPMorgan Chase's approach to managing credit risk?",
        "ground_truth": (
            "JPMorgan manages credit risk through a comprehensive framework including credit "
            "policies, underwriting standards, portfolio diversification, credit limits, "
            "collateral requirements, and regular stress testing under Fed DFAST and CCAR. "
            "They maintain allowances for credit losses and use credit derivatives for hedging."
        ),
        "ticker": "JPM",
        "category": "risk_management",
    },
    {
        "question": "What are Google's main sources of revenue according to their 10-K?",
        "ground_truth": (
            "Alphabet's (Google's) revenue is primarily from Google Services (search advertising, "
            "YouTube ads, Google Network), which accounts for ~90% of total revenue. "
            "Google Cloud is the second segment growing rapidly. Other Bets is a small fraction."
        ),
        "ticker": "GOOGL",
        "category": "business_description",
    },
    {
        "question": "How does Amazon describe its competitive strategy in the 10-K?",
        "ground_truth": (
            "Amazon's competitive strategy focuses on low prices, vast selection, and convenience. "
            "They emphasize long-term customer focus over short-term profitability, "
            "continuous investment in technology and infrastructure, and leveraging AWS "
            "cloud services as a competitive moat."
        ),
        "ticker": "AMZN",
        "category": "strategy",
    },
    {
        "question": "What are Goldman Sachs's key business segments?",
        "ground_truth": (
            "Goldman Sachs operates through four key segments: Global Banking & Markets "
            "(investment banking, FICC, equities), Asset & Wealth Management, "
            "Consumer & Wealth Management, and the Platform Solutions segment (transaction banking)."
        ),
        "ticker": "GS",
        "category": "business_description",
    },
    {
        "question": "What is NVIDIA's revenue breakdown and growth drivers?",
        "ground_truth": (
            "NVIDIA's revenue is primarily driven by the Data Center segment (including H100/A100 "
            "GPUs for AI training and inference), followed by Gaming, Professional Visualization, "
            "and Automotive. Data Center has grown exponentially due to AI/ML demand."
        ),
        "ticker": "NVDA",
        "category": "revenue_trends",
    },
    {
        "question": "What cybersecurity risks does Bank of America disclose?",
        "ground_truth": (
            "Bank of America discloses risks including sophisticated cyberattacks, data breaches, "
            "ransomware, third-party vendor vulnerabilities, insider threats, and the challenge of "
            "protecting customer data across digital channels. They highlight increasing "
            "sophistication of nation-state actors."
        ),
        "ticker": "BAC",
        "category": "risk_factors",
    },
]

# Convert to DataFrame
eval_df = pd.DataFrame(EVAL_QUESTIONS)
print(f"✅ Evaluation dataset: {len(eval_df)} questions")
eval_df.head()

# COMMAND ----------
# MAGIC %md ## Step 2 — Generate Model Answers + Retrieve Contexts

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient

vsc   = VectorSearchClient(disable_notice=True)
index = vsc.get_index(VS_ENDPOINT, VS_INDEX_NAME)

def run_inference(question: str, ticker: str = None) -> dict:
    """Run a single question through the retrieval + generation pipeline."""
    start = time.time()

    # Step A: Retrieve relevant chunks
    kwargs = dict(
        query_text  = question,
        columns     = ["chunk_id", "ticker", "company_name", "filing_type",
                       "period_of_report", "section_name", "chunk_text"],
        num_results = 6,
    )
    if ticker:
        kwargs["filters"] = {"ticker": ticker}

    results = index.similarity_search(**kwargs)
    rows    = results.get("result", {}).get("data_array", [])
    keys    = ["chunk_id", "ticker", "company_name", "filing_type",
               "period_of_report", "section_name", "chunk_text"]
    chunks  = [dict(zip(keys, r)) for r in rows]

    context = "\n\n".join([
        f"[{c['company_name']} | {c['filing_type']} | {c['period_of_report']} | {c['section_name']}]\n{c['chunk_text']}"
        for c in chunks
    ])

    # Step B: Generate answer with context
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.01, max_tokens=1024)
    prompt = f"""You are a financial analyst. Answer the question based strictly on the provided context.
If the context doesn't contain enough information, say so clearly.

Context:
{context}

Question: {question}

Answer (be specific and cite sources):"""

    response = llm.invoke(prompt)
    answer   = response.content if hasattr(response, "content") else str(response)
    latency  = time.time() - start

    return {
        "question": question,
        "answer":   answer,
        "context":  context,
        "latency":  latency,
        "num_chunks_retrieved": len(chunks),
    }


# ── Run inference for all eval questions ─────────────────────────────────────
print("Running inference on evaluation set …")
inference_results = []
for _, row in eval_df.iterrows():
    result = run_inference(row["question"], ticker=row["ticker"])
    result["ground_truth"] = row["ground_truth"]
    result["category"]     = row["category"]
    inference_results.append(result)
    print(f"  ✅ [{row['ticker']}] {row['question'][:60]}…  ({result['latency']:.1f}s)")

results_df = pd.DataFrame(inference_results)
print(f"\n✅ {len(results_df)} questions answered")

# COMMAND ----------
# MAGIC %md ## Step 3 — LLM-as-a-Judge Evaluation

# COMMAND ----------

JUDGE_PROMPT = """You are an expert evaluator of AI-generated financial analysis.
Evaluate the following answer on a scale of 0.0 to 1.0 for each metric.

Question: {question}
Ground Truth: {ground_truth}
Retrieved Context: {context}
Generated Answer: {answer}

Evaluate and respond ONLY with valid JSON in exactly this format:
{{
    "faithfulness": <0.0-1.0, is the answer grounded in the context?>,
    "answer_relevance": <0.0-1.0, does it address the question?>,
    "context_recall": <0.0-1.0, does the context contain the ground truth info?>,
    "context_precision": <0.0-1.0, is the context relevant to the question?>,
    "reasoning": "<brief explanation>"
}}"""


def evaluate_with_llm_judge(row: dict) -> dict:
    """Use LLM-as-judge to score a single question-answer pair."""
    llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.0, max_tokens=512)
    prompt = JUDGE_PROMPT.format(
        question     = row["question"],
        ground_truth = row["ground_truth"],
        context      = row["context"][:3000],  # truncate for token limit
        answer       = row["answer"][:2000],
    )
    response = llm.invoke(prompt)
    content  = response.content if hasattr(response, "content") else str(response)

    # Parse JSON safely
    try:
        # Extract JSON block if wrapped in markdown
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        scores = json.loads(content.strip())
    except Exception:
        scores = {
            "faithfulness": 0.0, "answer_relevance": 0.0,
            "context_recall": 0.0, "context_precision": 0.0,
            "reasoning": f"Parse error: {content[:200]}",
        }
    return scores


print("Running LLM-as-Judge evaluation …")
eval_scores = []
for _, row in results_df.iterrows():
    scores = evaluate_with_llm_judge(row.to_dict())
    eval_scores.append(scores)
    print(f"  [{row['category']}] faithfulness={scores.get('faithfulness', 0):.2f}  "
          f"relevance={scores.get('answer_relevance', 0):.2f}")

scores_df = pd.DataFrame(eval_scores)
final_df  = pd.concat([results_df.reset_index(drop=True), scores_df], axis=1)

# COMMAND ----------
# MAGIC %md ## Step 4 — Log All Metrics to MLflow

# COMMAND ----------

with mlflow.start_run(run_name="rag_evaluation_v1") as run:

    # ── Per-question metrics ──────────────────────────────────────────────────
    for i, row in final_df.iterrows():
        mlflow.log_metrics({
            f"q{i:02d}_faithfulness":     row.get("faithfulness", 0),
            f"q{i:02d}_answer_relevance": row.get("answer_relevance", 0),
            f"q{i:02d}_context_recall":   row.get("context_recall", 0),
            f"q{i:02d}_context_precision":row.get("context_precision", 0),
            f"q{i:02d}_latency":          row.get("latency", 0),
        }, step=i)

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    agg_metrics = {
        "mean_faithfulness":     scores_df["faithfulness"].mean(),
        "mean_answer_relevance": scores_df["answer_relevance"].mean(),
        "mean_context_recall":   scores_df["context_recall"].mean(),
        "mean_context_precision":scores_df["context_precision"].mean(),
        "latency_p50":           results_df["latency"].quantile(0.50),
        "latency_p95":           results_df["latency"].quantile(0.95),
        "latency_mean":          results_df["latency"].mean(),
        "num_questions":         len(final_df),
        "avg_chunks_retrieved":  results_df["num_chunks_retrieved"].mean(),
    }
    mlflow.log_metrics(agg_metrics)

    # ── Log eval dataset as artifact ──────────────────────────────────────────
    final_df.to_csv("/tmp/eval_results.csv", index=False)
    mlflow.log_artifact("/tmp/eval_results.csv", "evaluation")

    mlflow.log_params({
        "judge_model":   LLM_ENDPOINT,
        "num_questions": len(final_df),
        "eval_table":    EVAL_TABLE,
    })

    print("\n── Evaluation Summary ────────────────────────────────────────")
    for k, v in agg_metrics.items():
        threshold_met = ""
        if "faithfulness" in k and v > 0.80:     threshold_met = " ✅"
        elif "relevance" in k and v > 0.75:      threshold_met = " ✅"
        elif "recall" in k and v > 0.70:         threshold_met = " ✅"
        elif "precision" in k and v > 0.65:      threshold_met = " ✅"
        elif "p50" in k and v < 8:               threshold_met = " ✅"
        elif "p95" in k and v < 20:              threshold_met = " ✅"
        print(f"  {k:<30} : {v:.4f}{threshold_met}")

    print(f"\n  MLflow Run ID: {run.info.run_id}")

# COMMAND ----------
# MAGIC %md ## Step 5 — Save Eval Results to Delta Table

# COMMAND ----------

eval_spark_df = spark.createDataFrame(final_df.astype(str))
eval_spark_df.write.format("delta").mode("overwrite").option(
    "overwriteSchema", "true"
).saveAsTable(EVAL_TABLE)

print(f"✅ Evaluation results saved to {EVAL_TABLE}")

display(
    spark.table(EVAL_TABLE)
    .select("question", "faithfulness", "answer_relevance",
            "context_recall", "context_precision", "latency", "reasoning")
    .orderBy("faithfulness")
)

# COMMAND ----------
# MAGIC %md ## Step 6 — Evaluation by Category

# COMMAND ----------

display(
    spark.table(EVAL_TABLE)
    .groupBy("category")
    .agg(
        {"faithfulness": "avg", "answer_relevance": "avg",
         "context_recall": "avg", "latency": "avg"}
    )
    .orderBy("avg(faithfulness)", ascending=False)
)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Evaluation Complete ✅
# MAGIC
# MAGIC Review results in MLflow → experiment `/Shared/financial_agentic_rag/06_evaluation`
# MAGIC
# MAGIC **Next →** Run `07_workflow_orchestration.py` to automate the pipeline with Databricks Workflows.
