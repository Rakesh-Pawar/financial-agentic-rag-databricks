# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 02 · Data Processing — Bronze → Silver (Chunked Documents)
# MAGIC
# MAGIC **Pipeline:**
# MAGIC
# MAGIC ```
# MAGIC Bronze (raw filings)
# MAGIC     │
# MAGIC     ├─ Section Extraction  (Item 1/1A/7/7A/8 from 10-K; financial tables)
# MAGIC     ├─ Text Cleaning        (strip boilerplate, normalize whitespace)
# MAGIC     ├─ Recursive Chunking  (1024 tokens, 128 overlap)
# MAGIC     ├─ Metadata Enrichment (ticker, period, section, chunk_index)
# MAGIC     └─► Silver Delta Table  (ready for embedding)
# MAGIC ```
# MAGIC
# MAGIC **Silver schema:**
# MAGIC
# MAGIC | Column | Type | Description |
# MAGIC |--------|------|-------------|
# MAGIC | `chunk_id` | STRING | Deterministic hash (filing_id + chunk_idx) |
# MAGIC | `filing_id` | STRING | FK → Bronze |
# MAGIC | `ticker` | STRING | Company ticker |
# MAGIC | `company_name` | STRING | Company name |
# MAGIC | `filing_type` | STRING | 10-K / 10-Q |
# MAGIC | `period_of_report` | DATE | Filing period |
# MAGIC | `section_name` | STRING | Document section label |
# MAGIC | `chunk_index` | INT | Chunk position within the filing |
# MAGIC | `chunk_text` | STRING | The actual text chunk |
# MAGIC | `token_count` | INT | Approximate token count |
# MAGIC | `processed_at` | TIMESTAMP | Processing timestamp |

# COMMAND ----------
# MAGIC %md ## Imports & Config

# COMMAND ----------

import re
import hashlib
from datetime import datetime
from typing import Iterator

import tiktoken
import mlflow
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    DateType, TimestampType, ArrayType
)

CATALOG       = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA        = spark.conf.get("fin_rag.schema",       "financial_rag")
FULL_SCHEMA   = spark.conf.get("fin_rag.full_schema",  f"{CATALOG}.{SCHEMA}")

BRONZE_TABLE  = f"{FULL_SCHEMA}.bronze_sec_filings"
SILVER_TABLE  = f"{FULL_SCHEMA}.silver_chunked_documents"

# Chunking hyperparameters
CHUNK_SIZE    = 1024   # tokens
CHUNK_OVERLAP = 128    # tokens
MIN_CHUNK_LEN = 80     # characters – discard noise chunks

# Token counter (cl100k_base ≈ GPT-4 / LLaMA-3 tokeniser)
ENCODER = tiktoken.get_encoding("cl100k_base")

print(f"Silver table : {SILVER_TABLE}")

# COMMAND ----------
# MAGIC %md ## Silver Table DDL

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SILVER_TABLE} (
    chunk_id         STRING    NOT NULL COMMENT 'SHA-256(filing_id + chunk_index)',
    filing_id        STRING    NOT NULL COMMENT 'FK → bronze_sec_filings.filing_id',
    ticker           STRING    NOT NULL,
    company_name     STRING,
    filing_type      STRING,
    period_of_report DATE,
    section_name     STRING    COMMENT 'Document section (e.g. Item 1A Risk Factors)',
    chunk_index      INT       COMMENT 'Zero-based chunk position within the filing',
    chunk_text       STRING    NOT NULL COMMENT 'Cleaned text content of the chunk',
    token_count      INT       COMMENT 'Approximate token count via cl100k_base',
    processed_at     TIMESTAMP,
    CONSTRAINT silver_pk PRIMARY KEY (chunk_id)
)
USING DELTA
COMMENT 'Silver layer: chunked and cleaned SEC filing text, ready for embedding'
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'delta.columnMapping.mode'   = 'name',
    'quality'                    = 'silver'
)
""")
print(f"✅ Silver table ready: {SILVER_TABLE}")

# COMMAND ----------
# MAGIC %md ## Section Extraction (10-K structure)

# COMMAND ----------

# Known 10-K section headers (regex patterns → human-readable names)
SECTION_PATTERNS = [
    (r"item\s*1[^a-z0-9].*?business",                    "Item 1 - Business"),
    (r"item\s*1a.*?risk\s*factor",                        "Item 1A - Risk Factors"),
    (r"item\s*1b.*?unresolved\s*staff\s*comment",         "Item 1B - Staff Comments"),
    (r"item\s*2.*?propert",                               "Item 2 - Properties"),
    (r"item\s*3.*?legal\s*proceeding",                    "Item 3 - Legal Proceedings"),
    (r"item\s*7[^a-z0-9].*?management.*?discussion",      "Item 7 - MD&A"),
    (r"item\s*7a.*?quantitative.*?market\s*risk",         "Item 7A - Market Risk"),
    (r"item\s*8.*?financial\s*statements",                "Item 8 - Financial Statements"),
    (r"item\s*9a.*?controls.*?procedures",                "Item 9A - Controls"),
]

def detect_section(text_segment: str) -> str:
    """Return the most likely section name for a text segment."""
    lower = text_segment[:500].lower()
    for pattern, name in SECTION_PATTERNS:
        if re.search(pattern, lower):
            return name
    return "General"


def clean_text(text: str) -> str:
    """Remove boilerplate, normalize whitespace, strip XBRL artifacts."""
    # Remove XBRL inline tags
    text = re.sub(r"<ix:[^>]+>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</ix:[^>]+>", "", text, flags=re.IGNORECASE)
    # Remove HTML entities
    text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"&#\d+;", " ", text)
    # Remove excessive dashes/underscores (table separators)
    text = re.sub(r"[-_]{4,}", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    # Remove very short lines (page numbers, headers)
    lines = [ln.strip() for ln in text.split("\n") if len(ln.strip()) > 20]
    return "\n".join(lines).strip()


def count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))

# COMMAND ----------
# MAGIC %md ## Chunking Logic (PySpark UDF)

# COMMAND ----------

from pyspark.sql.functions import udf, explode, col, struct
from pyspark.sql.types import ArrayType, StructType, StructField, StringType, IntegerType

# The UDF returns a list of (chunk_index, section_name, chunk_text, token_count) structs
ChunkSchema = ArrayType(StructType([
    StructField("chunk_index",  IntegerType(), False),
    StructField("section_name", StringType(),  True),
    StructField("chunk_text",   StringType(),  False),
    StructField("token_count",  IntegerType(),  True),
]))

def chunk_filing(raw_text: str, filing_type: str) -> list:
    """
    Clean and chunk a single filing's raw text.
    Returns a list of dicts to be exploded into Silver rows.
    """
    if not raw_text or len(raw_text.strip()) < 100:
        return []

    cleaned = clean_text(raw_text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(cleaned)

    results = []
    for idx, chunk in enumerate(chunks):
        if len(chunk.strip()) < MIN_CHUNK_LEN:
            continue
        section = detect_section(chunk)
        results.append((idx, section, chunk.strip(), count_tokens(chunk)))

    return results

chunk_udf = udf(chunk_filing, ChunkSchema)

# COMMAND ----------
# MAGIC %md ## Process New Filings (incremental)

# COMMAND ----------

mlflow.set_experiment("/Shared/financial_agentic_rag/02_data_processing")

with mlflow.start_run(run_name="bronze_to_silver_chunking") as run:

    # ── Load Bronze (only rows not yet in Silver) ────────────────────────────
    df_bronze = spark.table(BRONZE_TABLE).filter(F.col("raw_text").isNotNull())

    try:
        existing_filing_ids = {
            row["filing_id"]
            for row in spark.table(SILVER_TABLE)
            .select("filing_id").distinct().collect()
        }
        print(f"ℹ️  {len(existing_filing_ids)} filings already processed – skipping")
    except Exception:
        existing_filing_ids = set()

    if existing_filing_ids:
        df_bronze = df_bronze.filter(~F.col("filing_id").isin(existing_filing_ids))

    new_count = df_bronze.count()
    print(f"Processing {new_count} new filings …")

    if new_count == 0:
        print("✅ Silver is already up to date – nothing to do.")
        dbutils.notebook.exit("up_to_date")

    # ── Apply chunking UDF ───────────────────────────────────────────────────
    df_exploded = (
        df_bronze
        .withColumn("chunks", chunk_udf(F.col("raw_text"), F.col("filing_type")))
        .select(
            "filing_id", "ticker", "company_name", "filing_type", "period_of_report",
            explode(F.col("chunks")).alias("chunk")
        )
        .select(
            "filing_id", "ticker", "company_name", "filing_type", "period_of_report",
            F.col("chunk.chunk_index").alias("chunk_index"),
            F.col("chunk.section_name").alias("section_name"),
            F.col("chunk.chunk_text").alias("chunk_text"),
            F.col("chunk.token_count").alias("token_count"),
        )
        .withColumn(
            "chunk_id",
            F.sha2(F.concat_ws("_", F.col("filing_id"), F.col("chunk_index").cast("string")), 256)
        )
        .withColumn("processed_at", F.current_timestamp())
        .filter(F.length(F.col("chunk_text")) > MIN_CHUNK_LEN)
    )

    # ── Write Silver ─────────────────────────────────────────────────────────
    (
        df_exploded
        .select(
            "chunk_id", "filing_id", "ticker", "company_name",
            "filing_type", "period_of_report", "section_name",
            "chunk_index", "chunk_text", "token_count", "processed_at"
        )
        .write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(SILVER_TABLE)
    )

    total_chunks = spark.table(SILVER_TABLE).count()
    new_chunks   = df_exploded.count()

    mlflow.log_metric("filings_processed",    new_count)
    mlflow.log_metric("new_chunks_created",   new_chunks)
    mlflow.log_metric("total_silver_chunks",  total_chunks)
    mlflow.log_param("chunk_size",            CHUNK_SIZE)
    mlflow.log_param("chunk_overlap",         CHUNK_OVERLAP)

    print(f"\n✅ {new_chunks:,} new chunks written to Silver ({total_chunks:,} total)")

# COMMAND ----------
# MAGIC %md ## Quality Checks

# COMMAND ----------

print("── Chunk distribution by ticker ─────────────────────────────")
display(
    spark.table(SILVER_TABLE)
    .groupBy("ticker", "filing_type")
    .agg(
        F.count("*").alias("num_chunks"),
        F.avg("token_count").alias("avg_tokens"),
        F.min("token_count").alias("min_tokens"),
        F.max("token_count").alias("max_tokens"),
    )
    .orderBy("ticker")
)

# COMMAND ----------

print("── Section distribution ─────────────────────────────────────")
display(
    spark.table(SILVER_TABLE)
    .groupBy("section_name")
    .count()
    .orderBy(F.desc("count"))
)

# COMMAND ----------

print("── Sample chunks ────────────────────────────────────────────")
display(
    spark.table(SILVER_TABLE)
    .select("ticker", "filing_type", "period_of_report", "section_name",
            "chunk_index", F.col("chunk_text").substr(1, 300).alias("chunk_preview"),
            "token_count")
    .orderBy("ticker", "chunk_index")
    .limit(20)
)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Processing Complete ✅
# MAGIC **Next →** Run `03_vector_store_setup.py` to index chunks in Mosaic AI Vector Search.
