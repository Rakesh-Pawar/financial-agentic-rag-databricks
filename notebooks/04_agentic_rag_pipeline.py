# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 04 · Agentic RAG Pipeline — Build, Trace & Register
# MAGIC
# MAGIC ## Low-Level Design
# MAGIC
# MAGIC ```
# MAGIC ┌────────────────────────────────────────────────────────────────────┐
# MAGIC │                     USER QUERY                                     │
# MAGIC └──────────────────────────────┬─────────────────────────────────────┘
# MAGIC                                │
# MAGIC                     ┌──────────▼──────────┐
# MAGIC                     │  ORCHESTRATOR AGENT  │  (LLaMA-3.1-70B-Instruct)
# MAGIC                     │  - Understand intent │
# MAGIC                     │  - Choose tools      │
# MAGIC                     │  - Iterative loop    │
# MAGIC                     └──────────┬──────────┘
# MAGIC                                │  ReAct loop (max 6 iterations)
# MAGIC            ┌───────────────────┼─────────────────────┐
# MAGIC            │                   │                     │
# MAGIC   ┌────────▼────────┐ ┌────────▼────────┐ ┌────────▼────────┐
# MAGIC   │ TOOL 1           │ │ TOOL 2           │ │ TOOL 3          │
# MAGIC   │ Vector Retrieval │ │ Financial Calc   │ │ SQL Query       │
# MAGIC   │ (Mosaic AI VS)   │ │ (P/E, margins)   │ │ (Delta tables)  │
# MAGIC   └────────┬────────┘ └────────┬────────┘ └────────┬────────┘
# MAGIC            │                   │                     │
# MAGIC   ┌────────▼────────┐          │                     │
# MAGIC   │ TOOL 4           │          │                     │
# MAGIC   │ Acronym Resolver │          │                     │
# MAGIC   └────────┬────────┘          │                     │
# MAGIC            └───────────────────┼─────────────────────┘
# MAGIC                                │
# MAGIC                    ┌───────────▼───────────┐
# MAGIC                    │  CROSS-ENCODER RERANKER│
# MAGIC                    │  (ms-marco-MiniLM-L6)  │
# MAGIC                    │  Top-8 → Top-4         │
# MAGIC                    └───────────┬───────────┘
# MAGIC                                │
# MAGIC                    ┌───────────▼───────────┐
# MAGIC                    │  ANSWER SYNTHESIS      │
# MAGIC                    │  (LLaMA-3.1-70B)       │
# MAGIC                    │  - Cite sources        │
# MAGIC                    │  - Structured output   │
# MAGIC                    └───────────┬───────────┘
# MAGIC                                │
# MAGIC                         FINAL ANSWER
# MAGIC ```

# COMMAND ----------
# MAGIC %md ## Imports & Configuration

# COMMAND ----------

import json
import mlflow
import mlflow.langchain
from mlflow.models import infer_signature

from langchain_databricks import ChatDatabricks, DatabricksVectorSearch, DatabricksEmbeddings
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import StructuredTool
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda, RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain.callbacks.tracers.mlflow import MlflowCallback

from databricks.vector_search.client import VectorSearchClient
from sentence_transformers import CrossEncoder

import pandas as pd
from pyspark.sql import functions as F
from typing import Any

# ── Config ───────────────────────────────────────────────────────────────────
CATALOG        = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA         = spark.conf.get("fin_rag.schema",       "financial_rag")
FULL_SCHEMA    = spark.conf.get("fin_rag.full_schema",  f"{CATALOG}.{SCHEMA}")
VS_ENDPOINT    = spark.conf.get("fin_rag.vs_endpoint",  "fin-rag-vs-endpoint")
VS_INDEX_NAME  = spark.conf.get("fin_rag.vs_index",
                 "fin_rag_catalog.financial_rag.silver_chunked_documents_vs_index")
LLM_ENDPOINT   = spark.conf.get("fin_rag.llm_endpoint",
                 "databricks-meta-llama-3-1-70b-instruct")
EMBED_ENDPOINT = spark.conf.get("fin_rag.embedding_endpoint", "databricks-bge-large-en")
REGISTERED_MODEL = f"{FULL_SCHEMA}.financial_agentic_rag_chain"

mlflow.set_experiment("/Shared/financial_agentic_rag/04_agentic_pipeline")
mlflow.langchain.autolog()   # auto-trace every LangChain call

print("Config loaded ✅")

# COMMAND ----------
# MAGIC %md ## 1 · Initialize Core Components

# COMMAND ----------

# ── 1a. LLM (Databricks Foundation Model) ────────────────────────────────────
llm = ChatDatabricks(
    endpoint=LLM_ENDPOINT,
    temperature=0.01,
    max_tokens=2048,
)

# ── 1b. Embeddings ────────────────────────────────────────────────────────────
embeddings = DatabricksEmbeddings(endpoint=EMBED_ENDPOINT)

# ── 1c. Vector Store retriever ────────────────────────────────────────────────
vsc   = VectorSearchClient(disable_notice=True)
index = vsc.get_index(VS_ENDPOINT, VS_INDEX_NAME)

def vector_retrieve(query: str, k: int = 8, filters: dict = None) -> list[dict]:
    """Raw vector search returning list of chunk dicts."""
    kwargs = dict(
        query_text = query,
        columns    = ["chunk_id", "ticker", "company_name", "filing_type",
                      "period_of_report", "section_name", "chunk_text"],
        num_results = k,
    )
    if filters:
        kwargs["filters"] = filters
    results = index.similarity_search(**kwargs)
    rows    = results.get("result", {}).get("data_array", [])
    keys    = ["chunk_id", "ticker", "company_name", "filing_type",
               "period_of_report", "section_name", "chunk_text"]
    return [dict(zip(keys, row)) for row in rows]

# ── 1d. Cross-Encoder re-ranker ───────────────────────────────────────────────
# Note: In production, serve this via Databricks Model Serving.
# Here we load it directly for development convenience.
try:
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
    RERANKER_AVAILABLE = True
    print("✅ Cross-encoder loaded")
except Exception as e:
    print(f"⚠️  Cross-encoder not available: {e} — skipping rerank step")
    RERANKER_AVAILABLE = False


def rerank_chunks(query: str, chunks: list[dict], top_n: int = 4) -> list[dict]:
    """Re-rank retrieved chunks using a cross-encoder; return top_n."""
    if not RERANKER_AVAILABLE or not chunks:
        return chunks[:top_n]
    pairs  = [(query, c["chunk_text"]) for c in chunks]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked[:top_n]]

print("Core components initialized ✅")

# COMMAND ----------
# MAGIC %md ## 2 · Agent Tools

# COMMAND ----------

# Financial acronym dictionary (extendable via Delta table)
FINANCIAL_ACRONYMS = {
    "EPS":   "Earnings Per Share",
    "P/E":   "Price-to-Earnings Ratio",
    "EBITDA":"Earnings Before Interest, Taxes, Depreciation, and Amortization",
    "FCF":   "Free Cash Flow",
    "ROE":   "Return on Equity",
    "ROA":   "Return on Assets",
    "CAGR":  "Compound Annual Growth Rate",
    "DCF":   "Discounted Cash Flow",
    "NAV":   "Net Asset Value",
    "YTD":   "Year-to-Date",
    "LTM":   "Last Twelve Months",
    "NTM":   "Next Twelve Months",
    "MoM":   "Month-over-Month",
    "YoY":   "Year-over-Year",
    "QoQ":   "Quarter-over-Quarter",
    "GDP":   "Gross Domestic Product",
    "CPI":   "Consumer Price Index",
    "FED":   "Federal Reserve",
    "IPO":   "Initial Public Offering",
    "M&A":   "Mergers and Acquisitions",
}


# ── Tool 1: Vector Retrieval ──────────────────────────────────────────────────
def tool_vector_retrieval(query: str, ticker: str = None, top_k: int = 8) -> str:
    """
    Search the SEC filing knowledge base using semantic similarity.

    Args:
        query  : The search query or sub-question
        ticker : (Optional) Filter results to a specific company ticker
        top_k  : Number of results to retrieve before re-ranking
    Returns:
        Formatted string of relevant passages with source metadata.
    """
    filters = {"ticker": ticker} if ticker else None
    chunks  = vector_retrieve(query, k=top_k, filters=filters)
    chunks  = rerank_chunks(query, chunks, top_n=4)

    if not chunks:
        return "No relevant documents found for this query."

    output = []
    for i, c in enumerate(chunks, 1):
        output.append(
            f"[Source {i}] {c['company_name']} ({c['ticker']}) | "
            f"{c['filing_type']} | Period: {c['period_of_report']} | "
            f"Section: {c['section_name']}\n"
            f"{c['chunk_text']}"
        )
    return "\n\n---\n\n".join(output)


# ── Tool 2: Financial Calculator ─────────────────────────────────────────────
def tool_financial_calculator(expression: str) -> str:
    """
    Safely evaluate simple financial math expressions.

    Args:
        expression: A Python-style math expression, e.g. '(94.9e9 - 78.5e9) / 78.5e9 * 100'
    Returns:
        The computed result as a formatted string.

    Examples:
        - Gross margin: '(revenue - cogs) / revenue * 100'
        - YoY growth  : '(new_val - old_val) / old_val * 100'
    """
    allowed = set("0123456789+-*/().,eE% \t")
    if not all(c in allowed for c in expression):
        return "Invalid expression — only numeric operators allowed."
    try:
        result = eval(expression, {"__builtins__": {}}, {})  # sandboxed eval
        return f"Result: {result:,.4f}"
    except Exception as e:
        return f"Calculation error: {e}"


# ── Tool 3: SQL Query on Delta Tables ────────────────────────────────────────
def tool_sql_query(sql: str) -> str:
    """
    Run a read-only SQL query against Unity Catalog Delta tables.
    Useful for aggregations, company comparisons, and structured lookups.

    Args:
        sql: A valid Spark SQL SELECT statement.
             Available tables:
               - fin_rag_catalog.financial_rag.bronze_sec_filings
               - fin_rag_catalog.financial_rag.silver_chunked_documents
    Returns:
        Query results as a formatted string table (max 20 rows).
    """
    # Safety: only allow SELECT statements
    if not sql.strip().upper().startswith("SELECT"):
        return "Only SELECT statements are allowed."
    try:
        df = spark.sql(sql).limit(20)
        return df.toPandas().to_string(index=False)
    except Exception as e:
        return f"SQL error: {e}"


# ── Tool 4: Acronym Resolver ─────────────────────────────────────────────────
def tool_acronym_resolver(text: str) -> str:
    """
    Resolve financial acronyms and abbreviations found in the input text.
    Returns a glossary of terms found in the text.

    Args:
        text: Any text potentially containing financial acronyms.
    Returns:
        A glossary of matched acronyms and their definitions.
    """
    found = {}
    upper_text = text.upper()
    for acronym, definition in FINANCIAL_ACRONYMS.items():
        if acronym.upper() in upper_text:
            found[acronym] = definition

    if not found:
        return "No known financial acronyms found in the text."

    return "Acronym definitions:\n" + "\n".join(
        f"  • {k}: {v}" for k, v in found.items()
    )


# ── Register all tools with LangChain ────────────────────────────────────────
tools = [
    StructuredTool.from_function(
        func        = tool_vector_retrieval,
        name        = "vector_retrieval",
        description = (
            "Search SEC filings knowledge base. Use for questions about company "
            "financials, risk factors, business descriptions, MD&A, earnings, "
            "guidance, or any content from 10-K/10-Q reports. "
            "Optionally filter by ticker (e.g. AAPL, MSFT)."
        ),
    ),
    StructuredTool.from_function(
        func        = tool_financial_calculator,
        name        = "financial_calculator",
        description = (
            "Compute financial metrics: growth rates, margins, ratios. "
            "Input a Python math expression. "
            "Example: '(100 - 85) / 85 * 100' to compute 17.6% growth."
        ),
    ),
    StructuredTool.from_function(
        func        = tool_sql_query,
        name        = "sql_query",
        description = (
            "Run SQL queries against Unity Catalog Delta tables for structured "
            "data lookups and aggregations. Only SELECT is allowed."
        ),
    ),
    StructuredTool.from_function(
        func        = tool_acronym_resolver,
        name        = "acronym_resolver",
        description = (
            "Resolve financial acronyms and abbreviations. "
            "Use at the start if the query contains acronyms like EPS, EBITDA, FCF."
        ),
    ),
]

print(f"✅ {len(tools)} tools registered: {[t.name for t in tools]}")

# COMMAND ----------
# MAGIC %md ## 3 · Orchestrator Agent Prompt

# COMMAND ----------

SYSTEM_PROMPT = """You are a senior financial analyst AI assistant with expertise in:
- SEC regulatory filings (10-K, 10-Q, 8-K)
- Financial statement analysis (Income Statement, Balance Sheet, Cash Flow)
- Risk assessment and corporate governance
- Comparative company analysis

You have access to these tools:
{tools}

## Instructions
1. **Acronym Check**: If the query contains acronyms (EPS, EBITDA, etc.), use `acronym_resolver` first.
2. **Retrieval**: Use `vector_retrieval` to find relevant passages from SEC filings.
3. **Calculations**: Use `financial_calculator` for any numeric computations.
4. **Structured Data**: Use `sql_query` for aggregations or comparisons across filings.
5. **Cite Sources**: Always reference the company, filing type, and period in your answer.
6. **Uncertainty**: If data is not found, clearly state that.

## Output Format
- Lead with a direct answer
- Support with evidence from retrieved documents
- Include source citations: [Company | Filing Type | Period | Section]
- Flag any data limitations or caveats

## ReAct Format
Thought: [Your reasoning about what to do next]
Action: [tool name]
Action Input: [tool input]
Observation: [tool output]
... (repeat as needed)
Thought: I have enough information to answer.
Final Answer: [Comprehensive, cited answer]

Tool names: {tool_names}

Question: {input}
{agent_scratchpad}
"""

prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
print("✅ Orchestrator prompt defined")

# COMMAND ----------
# MAGIC %md ## 4 · Build the ReAct Agent

# COMMAND ----------

from langchain.agents import create_react_agent, AgentExecutor

agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

agent_executor = AgentExecutor(
    agent             = agent,
    tools             = tools,
    max_iterations    = 6,
    verbose           = True,
    handle_parsing_errors = True,
    return_intermediate_steps = True,
    early_stopping_method = "generate",
)

print("✅ Agent executor ready")

# COMMAND ----------
# MAGIC %md ## 5 · Wrap as MLflow PyFunc Chain (production-ready)

# COMMAND ----------

class FinancialAgentChain(mlflow.pyfunc.PythonModel):
    """
    MLflow PythonModel wrapper around the LangChain agent.
    This is what gets registered and served via Databricks Model Serving.

    Input  schema : {"messages": [{"role": "user", "content": "..."}]}
    Output schema : {"answer": "...", "sources": [...], "steps": [...]}
    """

    def load_context(self, context):
        """Re-initialize components when the model is loaded for inference."""
        import mlflow
        from langchain_databricks import ChatDatabricks, DatabricksEmbeddings
        from langchain.agents import create_react_agent, AgentExecutor
        from langchain.tools import StructuredTool
        from langchain.prompts import PromptTemplate
        from databricks.vector_search.client import VectorSearchClient

        # These env vars are set automatically by Databricks Model Serving
        self._llm = ChatDatabricks(
            endpoint  = context.model_config["llm_endpoint"],
            temperature = 0.01,
            max_tokens  = 2048,
        )
        self._vs_endpoint  = context.model_config["vs_endpoint"]
        self._vs_index     = context.model_config["vs_index"]
        self._vsc          = VectorSearchClient(disable_notice=True)
        self._index        = self._vsc.get_index(self._vs_endpoint, self._vs_index)

        # Re-build tools (same functions, but bound to reloaded components)
        self._tools = self._build_tools()
        _prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
        _agent  = create_react_agent(self._llm, self._tools, _prompt)
        self._executor = AgentExecutor(
            agent=_agent, tools=self._tools, max_iterations=6,
            verbose=False, handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

    def _build_tools(self):
        """Re-create tool list with references to loaded components."""
        vsc_index = self._index

        def _retrieve(query: str, ticker: str = None, top_k: int = 8) -> str:
            filters = {"ticker": ticker} if ticker else None
            kwargs  = dict(query_text=query,
                           columns=["chunk_id","ticker","company_name",
                                    "filing_type","period_of_report",
                                    "section_name","chunk_text"],
                           num_results=top_k)
            if filters:
                kwargs["filters"] = filters
            rows = vsc_index.similarity_search(**kwargs).get("result",{}).get("data_array",[])
            keys = ["chunk_id","ticker","company_name","filing_type",
                    "period_of_report","section_name","chunk_text"]
            chunks = [dict(zip(keys, r)) for r in rows][:4]
            if not chunks:
                return "No relevant documents found."
            return "\n\n---\n\n".join(
                f"[{c['company_name']} ({c['ticker']}) | {c['filing_type']} | "
                f"{c['period_of_report']} | {c['section_name']}]\n{c['chunk_text']}"
                for c in chunks
            )

        return [
            StructuredTool.from_function(_retrieve, name="vector_retrieval",
                description="Search SEC filings knowledge base for company information."),
            StructuredTool.from_function(tool_financial_calculator,
                name="financial_calculator",
                description="Compute financial metrics using math expressions."),
            StructuredTool.from_function(tool_acronym_resolver,
                name="acronym_resolver",
                description="Resolve financial acronyms and abbreviations."),
        ]

    def predict(self, context, model_input, params=None):
        """
        Args:
            model_input: pandas DataFrame with column 'messages'
                         Each cell is a list of {"role":..., "content":...} dicts
        Returns:
            pandas DataFrame with columns: answer, sources
        """
        results = []
        for _, row in model_input.iterrows():
            messages = row["messages"]
            # Extract the last user message
            user_msg = next(
                (m["content"] for m in reversed(messages) if m["role"] == "user"),
                ""
            )
            try:
                output = self._executor.invoke({"input": user_msg})
                answer = output.get("output", "")
                steps  = [
                    {"tool": s[0].tool, "input": str(s[0].tool_input), "output": str(s[1])}
                    for s in output.get("intermediate_steps", [])
                ]
                results.append({"answer": answer, "intermediate_steps": json.dumps(steps)})
            except Exception as e:
                results.append({"answer": f"Error: {e}", "intermediate_steps": "[]"})

        return pd.DataFrame(results)


print("✅ FinancialAgentChain class defined")

# COMMAND ----------
# MAGIC %md ## 6 · Test the Agent

# COMMAND ----------

# Quick functional test before MLflow logging
test_questions = [
    "What are Apple's main revenue streams and how did they perform in the latest 10-K?",
    "Compare the risk factors between JPMorgan and Goldman Sachs.",
    "Calculate the YoY revenue growth if Apple had $394B last year and $383B this year.",
]

print("═" * 70)
for q in test_questions[:1]:   # run just one for speed in setup
    print(f"\n❓ Question: {q}\n")
    result = agent_executor.invoke({"input": q})
    print(f"\n📋 Answer:\n{result['output']}")
    print("\n📌 Tool calls:")
    for step in result.get("intermediate_steps", []):
        print(f"   Tool: {step[0].tool}")
        print(f"   Input: {str(step[0].tool_input)[:100]}")
    print("═" * 70)

# COMMAND ----------
# MAGIC %md ## 7 · Log & Register Model in MLflow

# COMMAND ----------

# Define input/output schema for the registered model
import mlflow.models.signature as sig_mod
from mlflow.types.schema import Schema, ColSpec, DataType

input_schema = Schema([ColSpec(DataType.string, "messages")])
output_schema = Schema([
    ColSpec(DataType.string, "answer"),
    ColSpec(DataType.string, "intermediate_steps"),
])
signature = mlflow.models.ModelSignature(inputs=input_schema, outputs=output_schema)

# Sample input for schema inference
sample_input = pd.DataFrame({
    "messages": [
        json.dumps([{"role": "user", "content": "What is Apple's latest revenue?"}])
    ]
})

# ── Log and Register ─────────────────────────────────────────────────────────
with mlflow.start_run(run_name="financial_agentic_rag_v1") as run:

    mlflow.log_params({
        "llm_endpoint":       LLM_ENDPOINT,
        "embedding_endpoint": EMBED_ENDPOINT,
        "vs_endpoint":        VS_ENDPOINT,
        "vs_index":           VS_INDEX_NAME,
        "max_iterations":     6,
        "reranker":           "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "chunk_size":         1024,
        "chunk_overlap":      128,
        "top_k_retrieval":    8,
        "top_n_rerank":       4,
    })

    mlflow.set_tags({
        "project":      "financial-agentic-rag",
        "pipeline":     "agentic-react",
        "model_family": "llama-3.1",
        "environment":  "development",
    })

    model_config = {
        "llm_endpoint":  LLM_ENDPOINT,
        "vs_endpoint":   VS_ENDPOINT,
        "vs_index":      VS_INDEX_NAME,
    }

    model_info = mlflow.pyfunc.log_model(
        artifact_path   = "financial_agentic_rag",
        python_model    = FinancialAgentChain(),
        model_config    = model_config,
        signature       = signature,
        input_example   = sample_input,
        pip_requirements = [
            "databricks-vectorsearch==0.40",
            "langchain==0.3.0",
            "langchain-databricks==0.1.0",
            "langchain-community==0.3.0",
            "sentence-transformers==3.2.1",
            "mlflow[databricks]==2.16.0",
            "tiktoken==0.7.0",
        ],
        registered_model_name = REGISTERED_MODEL,
    )

    print(f"\n✅ Model logged")
    print(f"   Run ID         : {run.info.run_id}")
    print(f"   Model URI      : {model_info.model_uri}")
    print(f"   Registered as  : {REGISTERED_MODEL}")

# COMMAND ----------
# MAGIC %md ## 8 · Promote to Champion (alias)

# COMMAND ----------

from mlflow import MlflowClient

client = MlflowClient()

# Get latest version
versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
latest   = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]

# Set alias "champion" (used by Model Serving endpoint)
client.set_registered_model_alias(
    name    = REGISTERED_MODEL,
    alias   = "champion",
    version = latest.version,
)

# Add descriptive tags to the model version
client.set_model_version_tag(REGISTERED_MODEL, latest.version, "stage",       "champion")
client.set_model_version_tag(REGISTERED_MODEL, latest.version, "pipeline",    "agentic-react")
client.set_model_version_tag(REGISTERED_MODEL, latest.version, "llm",         "llama-3.1-70b")
client.set_model_version_tag(REGISTERED_MODEL, latest.version, "reranker",    "ms-marco-MiniLM-L6")

print(f"✅ Version {latest.version} → alias 'champion'")
print(f"   Model: {REGISTERED_MODEL}@champion")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Agent Pipeline Complete ✅
# MAGIC
# MAGIC **Next →** Run `05_model_serving.py` to deploy the registered model as a REST endpoint.
