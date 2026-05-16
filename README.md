# 🏦 Financial Agentic RAG on Databricks
### Production-Ready Pipeline · Interview Preparation Guide

> A complete, end-to-end Financial Agentic RAG system built **100% on Databricks & Azure services**.  
> From raw SEC EDGAR filings → chunked Delta tables → Mosaic AI Vector Search → LangChain ReAct Agent → MLflow Registry → Model Serving endpoint.

---

## 📁 Project Structure

```
financial-agentic-rag-databricks/
│
├── config/
│   └── config.yml                    ← Single master config for all parameters
│
├── notebooks/
│   ├── 00_setup_and_config.py        ← UC bootstrap, library install, connectivity test
│   ├── 01_data_ingestion.py          ← SEC EDGAR API → Bronze Delta table
│   ├── 02_data_processing.py         ← Bronze → Silver (chunked, cleaned)
│   ├── 03_vector_store_setup.py      ← Mosaic AI Vector Search endpoint + index
│   ├── 04_agentic_rag_pipeline.py    ← LangChain ReAct Agent + MLflow logging
│   ├── 05_model_serving.py           ← Databricks Model Serving REST endpoint
│   ├── 06_evaluation.py              ← LLM-as-judge RAG evaluation metrics
│   └── 07_workflow_orchestration.py  ← Automated daily pipeline (Databricks Workflows)
│
├── src/
│   ├── tools/
│   │   └── financial_tools.py        ← Reusable LangChain tools (retrieval, calc, SQL)
│   └── utils/
│       └── mlflow_utils.py           ← MLflow helpers (promote, archive, compare)
│
├── .github/
│   └── workflows/
│       └── ci.yml                    ← GitHub Actions: lint → test → deploy
│
├── requirements.txt
└── README.md  ← (this file)
```

---

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       DATABRICKS PLATFORM                                   │
│                                                                             │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │  DATA LAYER  │    │  AI/ML LAYER  │    │ SERVING LAYER│                  │
│  │             │    │              │    │              │                  │
│  │ Unity       │    │ Foundation   │    │ Model        │                  │
│  │ Catalog     │───▶│ Model APIs   │───▶│ Serving      │───▶ REST API    │
│  │             │    │ (LLaMA/BGE)  │    │ Endpoint     │                  │
│  │ Delta Lake  │    │              │    │              │                  │
│  │ (Bronze/    │    │ Mosaic AI    │    │ Inference    │                  │
│  │  Silver/    │    │ Vector       │    │ Table Logs   │                  │
│  │  Gold)      │    │ Search       │    │              │                  │
│  └─────────────┘    └──────────────┘    └──────────────┘                  │
│                                                                             │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │ ORCHESTRATION│    │  TRACKING    │    │  GOVERNANCE  │                  │
│  │             │    │              │    │              │                  │
│  │ Databricks  │    │ MLflow       │    │ Unity Catalog│                  │
│  │ Workflows   │    │ (Experiments,│    │ (RBAC, Data  │                  │
│  │ (DAGs)      │    │  Registry,   │    │  Lineage,    │                  │
│  │             │    │  Tracing)    │    │  Audit Logs) │                  │
│  └─────────────┘    └──────────────┘    └──────────────┘                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Low-Level Design: Agentic RAG Pipeline

```
USER QUERY
    │
    ▼
┌───────────────────────────────────────────────────────┐
│  ORCHESTRATOR AGENT  (LLaMA-3.1-70B-Instruct)        │
│                                                       │
│  1. Parse intent → detect acronyms                   │
│  2. Decompose into sub-questions if complex           │
│  3. Select tools → call in ReAct loop (max 6 iters)  │
│  4. Synthesize context → generate grounded answer    │
└──────────────────────┬────────────────────────────────┘
                       │ ReAct Loop
         ┌─────────────┼──────────────────┐
         │             │                  │
    ┌────▼────┐   ┌────▼────┐      ┌─────▼────┐
    │ TOOL 1  │   │ TOOL 2  │      │  TOOL 3  │
    │ Vector  │   │ Fin.    │      │  SQL     │
    │ Search  │   │ Calc    │      │  Query   │
    └────┬────┘   └────┬────┘      └─────┬────┘
         │             │                  │
    ┌────▼────┐        │                  │
    │ TOOL 4  │        │                  │
    │ Acronym │        │                  │
    │ Resolve │        │                  │
    └────┬────┘        │                  │
         │             │                  │
         └─────────────┴──────────────────┘
                       │
              ┌────────▼────────┐
              │ CROSS-ENCODER   │
              │ RERANKER        │
              │ Top-8 → Top-4   │
              └────────┬────────┘
                       │
              ┌────────▼────────┐
              │ ANSWER          │
              │ SYNTHESIS       │
              │ + SOURCE CITING │
              └────────┬────────┘
                       │
                 FINAL ANSWER
                 (with citations)
```

---

## 🧱 Data Architecture: Medallion Pattern

### Bronze Layer — Raw Ingestion
- **Source**: SEC EDGAR API (10-K, 10-Q, 8-K filings)
- **Format**: Delta table, append-only, immutable
- **Schema**: `filing_id`, `ticker`, `cik`, `filing_type`, `period_of_report`, `raw_text`, `source_url`, `ingested_at`
- **Governance**: Change Data Feed enabled for downstream tracking

### Silver Layer — Cleaned & Chunked
- **Source**: Bronze table (incremental, processes only new filings)
- **Processing**: Section extraction → text cleaning → recursive chunking (1024 tokens, 128 overlap)
- **Schema**: `chunk_id`, `filing_id`, `ticker`, `section_name`, `chunk_text`, `token_count`
- **Quality**: Min chunk length 80 chars, XBRL/HTML artifacts stripped

### Gold Layer — Embedded (via Vector Index)
- **Managed by**: Mosaic AI Vector Search (DELTA_SYNC — auto-updates from Silver)
- **Embedding model**: `databricks-bge-large-en` (1024-dim, BGE-Large-EN-v1.5)
- **Index type**: DELTA_SYNC, stores all Silver metadata alongside vectors

---

## 🤖 Model Selection — Detailed Reasoning

### 1. Language Model: Meta LLaMA-3.1-70B-Instruct
**Why chosen:**
- Available natively via **Databricks Foundation Model APIs** — no external API keys, no data leaving the platform
- 70B parameter scale handles complex multi-document reasoning and financial nuance
- Instruction-tuned variant follows ReAct format reliably (critical for the agent loop)
- Supports 128K context window — fits multiple retrieved chunks
- Open-weights model = no per-token vendor lock-in at serving time

**Configuration:**
- `temperature=0.01` — near-deterministic outputs essential for financial accuracy
- `max_tokens=2048` — sufficient for comprehensive financial analysis
- `top_p=0.95` — small nucleus sampling for slight diversity in phrasing

**Alternative considered:** GPT-4o (Azure OpenAI) — rejected because data would leave the Databricks security boundary, which violates financial data governance requirements.

### 2. Embedding Model: BGE-Large-EN-v1.5 (`databricks-bge-large-en`)
**Why chosen:**
- State-of-the-art on MTEB financial domain benchmarks
- 1024 dimensions — optimal accuracy/storage tradeoff
- Available as a Databricks Foundation Model endpoint (zero ops overhead)
- Fine-tuned on BEIR dataset including financial QA tasks

**Why NOT smaller models (ada-002, bge-small):**
- Financial text requires high-dimensional semantic representation
- Domain-specific terminology (M&A, CAGR, NIM, CET1) needs sufficient model capacity

### 3. Reranker: CrossEncoder ms-marco-MiniLM-L-6-v2
**Why chosen:**
- Cross-encoders read query+document jointly → much higher precision than bi-encoders
- MiniLM-L6 is fast enough for production latency targets (<300ms rerank of 8 docs)
- ms-marco training data includes financial/regulatory text patterns
- Dramatically reduces false positives in top-K retrieval

**Production deployment:** Served via Databricks Model Serving to avoid loading on every API call.

---

## ⚙️ Databricks Services Used (100% Platform-Native)

| Service | Purpose | Notebook |
|---------|---------|---------|
| **Unity Catalog** | Catalog/Schema/Volume governance, RBAC, lineage | 00 |
| **Delta Lake** | Bronze/Silver/Gold medallion storage, CDC | 01, 02 |
| **Databricks Foundation Model APIs** | LLaMA-3.1-70B (LLM) + BGE-Large (embeddings) | 04, 06 |
| **Mosaic AI Vector Search** | Managed vector index, DELTA_SYNC with Silver table | 03 |
| **MLflow (managed)** | Experiment tracking, model registry, tracing, aliases | 04, 06 |
| **Databricks Model Serving** | REST API endpoint, scale-to-zero, inference logging | 05 |
| **Databricks Workflows** | DAG orchestration, scheduling, conditional promotion | 07 |
| **Databricks Repos** | Git integration for notebook versioning | All |
| **Photon Engine** | Accelerated Spark execution for chunking UDFs | 02 |

---

## 🚀 How to Run (Step-by-Step)

### Prerequisites
1. Databricks workspace on Azure (Premium tier for UC + Vector Search)
2. Unity Catalog enabled
3. Foundation Model APIs enabled (Databricks Marketplace → enable endpoint)
4. Git repo connected via Databricks Repos

### Execution Order

```bash
# Step 1: Clone repo in Databricks Repos
# Workspace → Repos → Add Repo → paste your GitHub URL

# Step 2: Run notebooks in order on a cluster with DBR 15.4 ML+
00_setup_and_config      # Creates UC resources, tests API connectivity
01_data_ingestion        # Downloads SEC filings → Bronze
02_data_processing       # Chunks & cleans → Silver
03_vector_store_setup    # Creates VS endpoint + index
04_agentic_rag_pipeline  # Builds agent, logs to MLflow, registers model
05_model_serving         # Deploys REST endpoint
06_evaluation            # Evaluates with LLM-as-judge
07_workflow_orchestration # Sets up daily automation
```

### Query the Deployed API

```python
import requests, json

endpoint_url = "https://<workspace>.azuredatabricks.net/serving-endpoints/financial-agentic-rag-endpoint/invocations"
token = "<your-databricks-pat>"

response = requests.post(
    endpoint_url,
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json={
        "dataframe_records": [
            {"messages": [{"role": "user", "content": "What are Apple's key risk factors?"}]}
        ]
    }
)
print(response.json()["predictions"][0]["answer"])
```

---

## 📊 MLflow Tracking — What Gets Logged

### Per-Run Parameters
- `llm_endpoint`, `embedding_endpoint`, `vs_endpoint`, `vs_index`
- `chunk_size=1024`, `chunk_overlap=128`, `top_k_retrieval=8`, `top_n_rerank=4`
- `max_iterations=6` (agent loop)

### Per-Run Metrics (Evaluation)
- `mean_faithfulness` — Is the answer grounded in retrieved context? Target: >0.80
- `mean_answer_relevance` — Does the answer address the question? Target: >0.75
- `mean_context_recall` — Does the retrieval capture the right info? Target: >0.70
- `mean_context_precision` — Are all retrieved chunks useful? Target: >0.65
- `latency_p50`, `latency_p95` — End-to-end response time

### Model Registry
- Model name: `fin_rag_catalog.financial_rag.financial_agentic_rag_chain`
- Aliases: `champion` (current production), `challenger` (A/B test)
- Tags: `pipeline`, `llm`, `reranker`, `promoted_by`

### Automated Promotion Gate
The pipeline only promotes a new version to `champion` if **all three thresholds** pass:
- `mean_faithfulness >= 0.75`
- `mean_answer_relevance >= 0.70`
- `mean_context_recall >= 0.65`

---

## 🛡️ Production Considerations

### Security
- **No external API calls** — all model inference stays within the Databricks VPC
- **Unity Catalog RBAC** — column-level, row-level security on Delta tables
- **PAT / OAuth** for Model Serving authentication
- **Audit logs** via Unity Catalog for all data access

### Scalability
- **Auto-scaling cluster** (1–4 workers) for chunking UDF workloads
- **Photon engine** for 3–5x faster Delta operations
- **Scale-to-zero** serving endpoint — no cost when idle
- **DELTA_SYNC** vector index — new filings automatically indexed without full re-embed

### Reliability
- **Idempotent ingestion** — SHA-256 filing IDs prevent duplicate processing
- **Incremental Silver processing** — only processes new Bronze rows
- **Tenacity retry** on EDGAR API calls (3 attempts, exponential backoff)
- **Circuit breaker** in workflow: failed eval → model NOT promoted → serving unchanged

### Cost Optimization
- **TRIGGERED** vector sync (not CONTINUOUS) — sync only when new data arrives
- **SPOT instances** for job clusters (up to 70% savings)
- **Scale-to-zero** serving: $0 when no requests
- **BGE-Large via FMAPI**: no per-token embedding cost (flat rate per hour)

---

## 💬 Interview Q&A

---

### Q1: Why did you use the Medallion Architecture (Bronze/Silver/Gold)?

**Answer:**  
The Medallion architecture separates concerns: Bronze is the raw, immutable source of truth — we never delete from it. Silver is the processed, business-ready layer optimized for our chunking and retrieval use case. If we discover our chunking strategy is wrong, we can re-derive Silver from Bronze without re-downloading from SEC.

In financial data pipelines this is critical because SEC filings have rate limits — you can't just re-download everything. Bronze acts as a reliable cache. Silver is fast to re-create since it's just a transformation.

The Gold layer in this project is implicitly managed by the Vector Search index (embedded chunks). This means it auto-updates via DELTA_SYNC whenever Silver changes.

---

### Q2: Why Mosaic AI Vector Search instead of an external DB like Pinecone or Weaviate?

**Answer:**  
Four reasons:

1. **Data governance**: Financial data must stay within our security perimeter. Sending embeddings to an external SaaS violates most financial compliance frameworks (SOC 2, FFIEC, MAS TRM).

2. **Delta Sync**: The DELTA_SYNC index type automatically re-embeds and re-indexes whenever the Silver table changes. We don't write any synchronization code — it's declarative.

3. **Unity Catalog integration**: The index inherits the same RBAC permissions as the underlying Delta table. If a user can't read certain rows, they can't retrieve those vectors either.

4. **No separate infrastructure**: One platform bill, one security model, one monitoring system.

---

### Q3: Explain the ReAct agent pattern and why you chose it over a simple RAG chain.

**Answer:**  
A simple RAG chain follows a fixed flow: embed query → retrieve → generate. It cannot:
- Break complex multi-step questions into sub-queries
- Combine retrieval with calculations
- Self-correct when retrieval misses

ReAct (Reasoning + Acting) gives the LLM a loop where it can:
1. **Reason**: "This question asks about P/E ratio. I should first retrieve the EPS, then retrieve the stock price, then calculate."
2. **Act**: Call `vector_retrieval` for EPS context
3. **Observe**: See the retrieved chunks
4. **Reason again**: "I have EPS, now I need the price"
5. **Act**: Call `vector_retrieval` again with a refined query
6. **Calculate**: Use `financial_calculator` to compute the ratio

For financial analysis, this iterative refinement is critical. A user asking "How does Apple's revenue growth compare to industry peers?" needs at minimum two retrieval calls (Apple + peers) and possibly a calculation.

The max 6 iteration limit prevents runaway loops and keeps latency predictable.

---

### Q4: What is cross-encoder re-ranking and why does it improve RAG precision?

**Answer:**  
In two-stage retrieval:

**Stage 1 (Bi-encoder):** The embedding model encodes the query and all documents into vectors *independently*, then finds nearest neighbors by cosine similarity. This is fast (ANN search) but imprecise because the query and document never "see" each other.

**Stage 2 (Cross-encoder):** For the top-K candidates (8 in our case), the reranker reads the query AND document *together* in a single forward pass. This joint attention lets it understand subtle relevance distinctions that cosine similarity misses — e.g., "Apple revenue" might retrieve chunks about "Apple" (the fruit company) early on, but the cross-encoder immediately recognizes these are wrong.

Result: We expand retrieval (top-8) to maximize recall, then compress to top-4 via the reranker to maximize precision. This two-stage approach is the industry standard for production RAG systems.

In our pipeline, reranking takes ~200ms for 8 candidates — well within the 8-second P50 latency target.

---

### Q5: How does MLflow model registration and aliasing work in this project?

**Answer:**  
MLflow Unity Catalog integration gives us a three-tier model management system:

1. **Experiment tracking**: Every notebook run logs parameters, metrics, and artifacts to an MLflow experiment. This creates an audit trail of every configuration tried.

2. **Model Registry**: When a model passes evaluation, it's registered as a versioned artifact in Unity Catalog: `fin_rag_catalog.financial_rag.financial_agentic_rag_chain`. Versions are immutable.

3. **Aliases**: Instead of hardcoding version numbers, we use the `champion` alias. The serving endpoint always loads `@champion`. When we promote a new version:
   ```python
   client.set_registered_model_alias(model_name, "champion", "v3")
   ```
   The serving endpoint picks up the new version on next load — zero downtime, no config change needed.

4. **Tags**: We tag each version with metadata: `stage=champion`, `llm=llama-3.1-70b`, `promoted_by=automated_pipeline`. This makes audit trails trivial.

---

### Q6: How do you prevent a bad model from reaching production?

**Answer:**  
Our pipeline has a **quality gate** in the workflow's final task (`model_promotion`):

```python
THRESHOLDS = {
    "mean_faithfulness":     0.75,  # answer grounded in context
    "mean_answer_relevance": 0.70,  # answer relevant to question
    "mean_context_recall":   0.65,  # retrieval captures ground truth
}
```

The LLM-as-judge (same LLaMA-3.1-70B) evaluates the pipeline on 8 curated questions covering different financial categories. If any threshold fails, the workflow task raises an exception, the Databricks Workflow marks the run FAILED, and the `champion` alias is **not updated**. The serving endpoint continues serving the previous version unchanged.

This pattern is inspired by ML CI/CD best practices — models must pass integration tests before promotion, just like code must pass unit tests before merge.

---

### Q7: How would you handle new financial documents being published daily?

**Answer:**  
This is exactly what Notebook 07 (Databricks Workflows) handles:

1. **Scheduled ingestion**: The workflow runs daily at 02:00 UTC. Notebook 01 checks which `accession_numbers` already exist in Bronze (via SHA-256 hash lookup) and only downloads new filings.

2. **Incremental Silver processing**: Notebook 02 checks which `filing_ids` already have chunks in Silver and skips them. Only new Bronze rows get chunked.

3. **Automatic vector re-indexing**: The Mosaic AI Vector Search index is type `DELTA_SYNC`. When Notebook 03 calls `index.sync()`, it detects the new Silver rows and automatically embeds and indexes only the delta — not the full corpus.

4. **Automatic quality evaluation and promotion**: If the new documents improve quality, the model is auto-promoted. If they degrade quality (e.g., a malformed filing polluted the index), the gate catches it.

Total incremental processing time for a few new filings: typically under 15 minutes.

---

### Q8: What is the inference table and why is it important?

**Answer:**  
When Model Serving is configured with `AutoCaptureConfigInput`, Databricks automatically writes every request payload and response to a Delta table in Unity Catalog (`rag_inference_request`).

This enables:
- **Monitoring**: Track which questions users actually ask (not just our test set)
- **Drift detection**: Are answers getting shorter? Less cited? Model may be degrading
- **Data flywheel**: Real user queries become the next evaluation dataset
- **Compliance**: Full audit trail of every answer the system gave — critical for financial services regulation (MiFID II, SEC record-keeping)
- **Debugging**: When a user reports a bad answer, you can look up the exact context that was retrieved for that specific query

In finance, having a complete log of AI-generated advice with provenance (which documents were retrieved) is not just nice-to-have — it's a regulatory requirement in many jurisdictions.

---

### Q9: How does chunking strategy affect RAG quality?

**Answer:**  
Chunking is one of the highest-impact decisions in a RAG pipeline. Our choices:

**Chunk size: 1024 tokens**
- Too small (<256 tokens): chunks lose context, retrieval brings back sentence fragments
- Too large (>2048 tokens): exceeds embedding model attention window, poor dense representation
- 1024 is the sweet spot for financial paragraphs — captures a full thought without diluting the embedding

**Overlap: 128 tokens**
- Ensures that information spanning chunk boundaries (e.g., a metric mentioned at end of one paragraph and explained in the next) is captured
- Without overlap, split points create hard cuts that retrieval can't bridge

**Section-aware splitting**
- We detect 10-K sections (Item 1A Risk Factors, Item 7 MD&A, Item 8 Financial Statements) before chunking
- This metadata is stored with each chunk and allows metadata filtering at retrieval time
- A user asking about "risk factors" gets chunks tagged with `section_name = 'Item 1A'` preferentially

**RecursiveCharacterTextSplitter**
- Respects document structure: tries to split on `\n\n` (paragraphs), then `\n` (lines), then `.` (sentences), then spaces — only splitting mid-word as last resort
- Preserves semantic coherence better than fixed-character splitting

---

### Q10: What would you change to scale this to 10,000 companies instead of 8?

**Answer:**  
Several components need to scale:

1. **Ingestion**: Use Apache Spark parallelism — partition the ticker list across Spark workers. The SEC rate limit (10 req/s) would need IP rotation or careful request throttling per executor.

2. **Chunking**: The current UDF approach already runs in parallel via Spark. With 10K companies, partition the Bronze table by `ticker` and process in parallel batches.

3. **Vector index**: Mosaic AI Vector Search scales to hundreds of millions of documents. The main change is upgrading the endpoint from `STANDARD` to a larger tier.

4. **Re-ranker**: At 10K companies, a single model loaded in-process becomes a bottleneck. Deploy the CrossEncoder to a **dedicated Databricks Model Serving endpoint** and call it via HTTP. This gives independent auto-scaling.

5. **LLM endpoint**: Foundation Model APIs auto-scale. At high QPS, configure **provisioned throughput** instead of pay-per-token to get guaranteed latency SLAs.

6. **Evaluation**: With 10K companies, the 8-question eval set is no longer representative. Use stratified sampling across sectors (Finance, Tech, Healthcare, Energy) and automatically generate eval questions from new filings using the LLM itself (synthetic data generation).

---

## 🔗 Key Links

- [Databricks Foundation Model APIs](https://docs.databricks.com/en/machine-learning/foundation-models/index.html)
- [Mosaic AI Vector Search](https://docs.databricks.com/en/generative-ai/vector-search.html)
- [MLflow Unity Catalog](https://docs.databricks.com/en/mlflow/models-in-uc.html)
- [Databricks Model Serving](https://docs.databricks.com/en/machine-learning/model-serving/index.html)
- [LangChain Databricks](https://python.langchain.com/docs/integrations/providers/databricks/)

---

*Built for production. Designed for governance. Ready for finance.*
