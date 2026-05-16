# Databricks notebook source

# COMMAND ----------
# MAGIC %md
# MAGIC # 01 · Data Ingestion — SEC EDGAR → Bronze Delta Table
# MAGIC
# MAGIC **What this notebook does:**
# MAGIC
# MAGIC ```
# MAGIC SEC EDGAR API
# MAGIC      │
# MAGIC      ▼ (10-K / 10-Q / 8-K filing index)
# MAGIC  Download raw filing text/HTML/PDF
# MAGIC      │
# MAGIC      ▼
# MAGIC  Upload to Unity Catalog Volume  (/Volumes/.../raw_filings/)
# MAGIC      │
# MAGIC      ▼
# MAGIC  Write metadata → Delta Bronze table (append-only, immutable)
# MAGIC ```
# MAGIC
# MAGIC **Bronze schema:**
# MAGIC
# MAGIC | Column | Type | Description |
# MAGIC |--------|------|-------------|
# MAGIC | `filing_id` | STRING | Unique hash of accession number |
# MAGIC | `ticker` | STRING | Company ticker symbol |
# MAGIC | `company_name` | STRING | Company full name |
# MAGIC | `cik` | STRING | SEC CIK number |
# MAGIC | `filing_type` | STRING | 10-K / 10-Q / 8-K |
# MAGIC | `period_of_report` | DATE | Filing period end date |
# MAGIC | `filed_at` | DATE | Date filed with SEC |
# MAGIC | `accession_number` | STRING | SEC accession number |
# MAGIC | `file_path` | STRING | Volume path of the raw file |
# MAGIC | `file_format` | STRING | html / txt / pdf |
# MAGIC | `raw_text` | STRING | Extracted raw text (nullable) |
# MAGIC | `source_url` | STRING | Original SEC URL |
# MAGIC | `ingested_at` | TIMESTAMP | Pipeline ingestion timestamp |

# COMMAND ----------
# MAGIC %md ## Imports & Config

# COMMAND ----------

import re
import time
import hashlib
import requests
import json
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

import mlflow
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, DateType, TimestampType
)
from tenacity import retry, stop_after_attempt, wait_exponential

# ── Load config from Spark conf (set in notebook 00) ────────────────────────
CATALOG     = spark.conf.get("fin_rag.catalog",     "fin_rag_catalog")
SCHEMA      = spark.conf.get("fin_rag.schema",      "financial_rag")
FULL_SCHEMA = spark.conf.get("fin_rag.full_schema", f"{CATALOG}.{SCHEMA}")
VOLUME      = spark.conf.get("fin_rag.volume",      "raw_filings")
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

BRONZE_TABLE = f"{FULL_SCHEMA}.bronze_sec_filings"

# SEC EDGAR config
EDGAR_BASE    = "https://data.sec.gov"
USER_AGENT    = "FinancialRAG admin@yourcompany.com"   # ← required by SEC
HEADERS       = {"User-Agent": USER_AGENT, "Accept": "application/json"}

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM", "GS", "BAC", "NVDA"]
FILING_TYPES = ["10-K", "10-Q"]
YEARS_BACK   = 3

print(f"Bronze table : {BRONZE_TABLE}")
print(f"Volume path  : {VOLUME_PATH}")

# COMMAND ----------
# MAGIC %md ## Bronze Table DDL

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {BRONZE_TABLE} (
    filing_id        STRING    NOT NULL COMMENT 'SHA-256 hash of accession number',
    ticker           STRING    NOT NULL COMMENT 'Company ticker symbol',
    company_name     STRING    COMMENT 'Full legal company name from SEC',
    cik              STRING    COMMENT 'SEC Central Index Key',
    filing_type      STRING    COMMENT '10-K | 10-Q | 8-K',
    period_of_report DATE      COMMENT 'Reporting period end date',
    filed_at         DATE      COMMENT 'Date the filing was submitted to SEC',
    accession_number STRING    COMMENT 'SEC accession number (unique filing ID)',
    file_path        STRING    COMMENT 'Absolute path in Unity Catalog Volume',
    file_format      STRING    COMMENT 'htm | txt | pdf',
    raw_text         STRING    COMMENT 'Extracted raw text content (max 2MB)',
    source_url       STRING    COMMENT 'Original EDGAR URL',
    ingested_at      TIMESTAMP COMMENT 'Pipeline ingestion timestamp (UTC)',
    CONSTRAINT bronze_pk PRIMARY KEY (filing_id)
)
USING DELTA
COMMENT 'Bronze layer: raw SEC EDGAR filings, append-only'
TBLPROPERTIES (
    'delta.enableChangeDataFeed' = 'true',
    'delta.columnMapping.mode'   = 'name',
    'quality'                    = 'bronze'
)
""")
print(f"✅ Bronze table ready: {BRONZE_TABLE}")

# COMMAND ----------
# MAGIC %md ## SEC EDGAR Helper Functions

# COMMAND ----------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def edgar_get(url: str) -> dict:
    """GET from EDGAR with retry and rate-limiting (max 10 req/s per SEC policy)."""
    time.sleep(0.12)  # ~8 req/s  – stay under SEC limit
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


def get_cik(ticker: str) -> Optional[str]:
    """Resolve ticker → zero-padded 10-digit CIK."""
    url = f"{EDGAR_BASE}/files/company_tickers.json"
    data = edgar_get(url)
    for _, entry in data.items():
        if entry.get("ticker", "").upper() == ticker.upper():
            return str(entry["cik_str"]).zfill(10)
    return None


def get_submissions(cik: str) -> dict:
    """Return the SEC submission JSON for a given CIK."""
    url = f"{EDGAR_BASE}/submissions/CIK{cik}.json"
    return edgar_get(url)


def list_filings(cik: str, filing_types: list, years_back: int) -> list[dict]:
    """
    Return a list of filing metadata dicts for the requested types
    within the last `years_back` calendar years.
    """
    sub  = get_submissions(cik)
    name = sub.get("name", "Unknown")
    recent = sub.get("filings", {}).get("recent", {})

    if not recent:
        return []

    cutoff = date.today() - timedelta(days=years_back * 365)
    filings = []

    n = len(recent.get("accessionNumber", []))
    for i in range(n):
        ftype = recent["form"][i]
        if ftype not in filing_types:
            continue
        filed_str = recent["filingDate"][i]
        filed_dt  = date.fromisoformat(filed_str)
        if filed_dt < cutoff:
            continue
        acc = recent["accessionNumber"][i]
        period = recent.get("reportDate", [""] * n)[i]
        filings.append({
            "cik":              cik,
            "company_name":     name,
            "filing_type":      ftype,
            "accession_number": acc,
            "filed_at":         filed_str,
            "period_of_report": period if period else filed_str,
        })
    return filings


def build_filing_url(cik: str, accession: str) -> str:
    """Build the EDGAR viewer index URL for a filing."""
    acc_clean = accession.replace("-", "")
    return f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{acc_clean}/{accession}-index.json"


def download_primary_document(cik: str, accession: str) -> tuple[str, str]:
    """
    Download the primary document of a filing.
    Returns (text_content, file_format).
    Falls back gracefully between htm → txt → None.
    """
    acc_clean = accession.replace("-", "")
    index_url = f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{acc_clean}/{accession}-index.json"
    try:
        idx = edgar_get(index_url)
    except Exception:
        return ("", "unknown")

    docs = idx.get("documents", [])
    for doc in docs:
        doc_type = doc.get("type", "")
        if doc_type in ("10-K", "10-Q", "8-K", "10-K/A", "10-Q/A"):
            doc_url = f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{acc_clean}/{doc['document']}"
            try:
                time.sleep(0.12)
                resp = requests.get(doc_url, headers=HEADERS, timeout=60)
                resp.raise_for_status()
                ext = Path(doc["document"]).suffix.lower().lstrip(".")
                # Strip HTML tags for raw_text storage (keep it < 2 MB)
                text = resp.text
                if ext in ("htm", "html"):
                    text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text).strip()[:2_000_000]
                return text, ext
            except Exception:
                continue
    return ("", "txt")

# COMMAND ----------
# MAGIC %md ## Main Ingestion Loop

# COMMAND ----------

import mlflow

mlflow.set_experiment("/Shared/financial_agentic_rag/01_data_ingestion")

with mlflow.start_run(run_name="sec_edgar_ingestion") as run:

    records = []
    skipped = []

    mlflow.log_param("tickers",      TICKERS)
    mlflow.log_param("filing_types", FILING_TYPES)
    mlflow.log_param("years_back",   YEARS_BACK)

    # ── Get already-ingested filing IDs to avoid duplicates ─────────────────
    try:
        existing_ids = {
            row["filing_id"]
            for row in spark.table(BRONZE_TABLE).select("filing_id").collect()
        }
        print(f"ℹ️  {len(existing_ids)} filings already in Bronze – will skip duplicates")
    except Exception:
        existing_ids = set()

    for ticker in TICKERS:
        print(f"\n── {ticker} ──────────────────────────────────")

        cik = get_cik(ticker)
        if not cik:
            print(f"  ⚠️  CIK not found for {ticker}")
            continue

        filings = list_filings(cik, FILING_TYPES, YEARS_BACK)
        print(f"  Found {len(filings)} eligible filings")

        for meta in filings:
            acc = meta["accession_number"]
            fid = hashlib.sha256(acc.encode()).hexdigest()

            if fid in existing_ids:
                skipped.append(fid)
                continue

            raw_text, fmt = download_primary_document(cik, acc)
            acc_clean = acc.replace("-", "")
            file_path  = f"{VOLUME_PATH}/{ticker}/{acc_clean}.{fmt}"

            # Save raw file to Volume
            try:
                dbutils.fs.mkdirs(f"{VOLUME_PATH}/{ticker}/")
                with open(file_path, "w", encoding="utf-8", errors="replace") as f:
                    f.write(raw_text)
            except Exception as e:
                print(f"    ⚠️  Volume write failed: {e}")
                file_path = ""

            records.append({
                "filing_id":        fid,
                "ticker":           ticker,
                "company_name":     meta["company_name"],
                "cik":              cik,
                "filing_type":      meta["filing_type"],
                "period_of_report": meta["period_of_report"] or None,
                "filed_at":         meta["filed_at"],
                "accession_number": acc,
                "file_path":        file_path,
                "file_format":      fmt,
                "raw_text":         raw_text[:500_000],  # trim for Delta storage
                "source_url":       f"{EDGAR_BASE}/Archives/edgar/data/{int(cik)}/{acc_clean}/",
                "ingested_at":      datetime.utcnow().isoformat(),
            })
            print(f"  ✅ {meta['filing_type']}  {meta['period_of_report']}  ({fmt}, {len(raw_text):,} chars)")

    # ── Write to Delta Bronze ────────────────────────────────────────────────
    if records:
        schema = StructType([
            StructField("filing_id",        StringType(), False),
            StructField("ticker",           StringType(), False),
            StructField("company_name",     StringType(), True),
            StructField("cik",              StringType(), True),
            StructField("filing_type",      StringType(), True),
            StructField("period_of_report", StringType(), True),
            StructField("filed_at",         StringType(), True),
            StructField("accession_number", StringType(), True),
            StructField("file_path",        StringType(), True),
            StructField("file_format",      StringType(), True),
            StructField("raw_text",         StringType(), True),
            StructField("source_url",       StringType(), True),
            StructField("ingested_at",      StringType(), True),
        ])

        df_new = (
            spark.createDataFrame(records, schema=schema)
            .withColumn("period_of_report", F.to_date("period_of_report"))
            .withColumn("filed_at",         F.to_date("filed_at"))
            .withColumn("ingested_at",      F.to_timestamp("ingested_at"))
        )

        df_new.write.format("delta").mode("append").saveAsTable(BRONZE_TABLE)
        print(f"\n✅ Appended {len(records)} new filings to {BRONZE_TABLE}")
    else:
        print("\nℹ️  No new filings to ingest.")

    # ── Log metrics to MLflow ────────────────────────────────────────────────
    total_count = spark.table(BRONZE_TABLE).count()
    mlflow.log_metric("new_filings_ingested", len(records))
    mlflow.log_metric("filings_skipped",      len(skipped))
    mlflow.log_metric("total_bronze_rows",    total_count)

    print(f"\nMLflow run: {run.info.run_id}")

# COMMAND ----------
# MAGIC %md ## Verify Bronze Table

# COMMAND ----------

display(
    spark.table(BRONZE_TABLE)
    .select("ticker", "filing_type", "period_of_report", "filed_at", "file_format",
            F.length("raw_text").alias("text_length_chars"))
    .orderBy("ticker", F.desc("period_of_report"))
)

# COMMAND ----------

print("── Bronze table summary ──────────────────────────────────────")
spark.table(BRONZE_TABLE).groupBy("ticker", "filing_type").count().orderBy("ticker").show()

# COMMAND ----------
# MAGIC %md
# MAGIC ## Ingestion Complete ✅
# MAGIC **Next →** Run `02_data_processing.py` to chunk and clean the documents.
