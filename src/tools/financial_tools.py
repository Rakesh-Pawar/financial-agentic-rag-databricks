"""
src/tools/financial_tools.py
────────────────────────────
Reusable LangChain StructuredTools for the Financial Agentic RAG pipeline.
All tools are Databricks-native (no external APIs required).

Import pattern in notebooks:
    import sys
    sys.path.insert(0, "/Workspace/Repos/<user>/financial-agentic-rag-databricks")
    from src.tools.financial_tools import get_all_tools
"""

from __future__ import annotations

import json
import re
from typing import Optional

from langchain.tools import StructuredTool
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Input schemas (Pydantic v2) — makes tool inputs self-documenting in the agent
# ─────────────────────────────────────────────────────────────────────────────

class VectorRetrievalInput(BaseModel):
    query:  str            = Field(description="Natural language search query")
    ticker: Optional[str]  = Field(None, description="Filter by ticker, e.g. AAPL")
    top_k:  int            = Field(8,    description="Number of results to retrieve")


class CalculatorInput(BaseModel):
    expression: str = Field(
        description=(
            "Python math expression to evaluate. "
            "Example: '(394.3e9 - 365.8e9) / 365.8e9 * 100' for YoY % growth."
        )
    )


class SQLQueryInput(BaseModel):
    sql: str = Field(
        description=(
            "A read-only SELECT statement against Unity Catalog. "
            "Tables: bronze_sec_filings, silver_chunked_documents."
        )
    )


class AcronymInput(BaseModel):
    text: str = Field(description="Text that may contain financial acronyms.")


# ─────────────────────────────────────────────────────────────────────────────
# Tool Factory
# ─────────────────────────────────────────────────────────────────────────────

FINANCIAL_ACRONYMS: dict[str, str] = {
    "EPS":    "Earnings Per Share",
    "P/E":    "Price-to-Earnings Ratio",
    "EBITDA": "Earnings Before Interest, Taxes, Depreciation & Amortization",
    "FCF":    "Free Cash Flow",
    "ROE":    "Return on Equity",
    "ROA":    "Return on Assets",
    "CAGR":   "Compound Annual Growth Rate",
    "DCF":    "Discounted Cash Flow",
    "NAV":    "Net Asset Value",
    "YTD":    "Year-to-Date",
    "LTM":    "Last Twelve Months",
    "NTM":    "Next Twelve Months",
    "MoM":    "Month-over-Month",
    "YoY":    "Year-over-Year",
    "QoQ":    "Quarter-over-Quarter",
    "DFAST":  "Dodd-Frank Act Stress Test",
    "CCAR":   "Comprehensive Capital Analysis and Review",
    "WACC":   "Weighted Average Cost of Capital",
    "IRR":    "Internal Rate of Return",
    "NPV":    "Net Present Value",
    "SEC":    "Securities and Exchange Commission",
    "GAAP":   "Generally Accepted Accounting Principles",
    "IFRS":   "International Financial Reporting Standards",
    "10-K":   "Annual Report filed with the SEC",
    "10-Q":   "Quarterly Report filed with the SEC",
    "8-K":    "Current Report (material events) filed with the SEC",
    "MD&A":   "Management Discussion and Analysis",
    "IPO":    "Initial Public Offering",
    "M&A":    "Mergers and Acquisitions",
    "AUM":    "Assets Under Management",
    "NII":    "Net Interest Income",
    "NIM":    "Net Interest Margin",
    "CET1":   "Common Equity Tier 1 (capital ratio)",
    "RWA":    "Risk-Weighted Assets",
    "VaR":    "Value at Risk",
    "CVaR":   "Conditional Value at Risk (Expected Shortfall)",
    "PnL":    "Profit and Loss",
    "CAPEX":  "Capital Expenditures",
    "OPEX":   "Operating Expenditures",
    "SG&A":   "Selling, General & Administrative expenses",
    "R&D":    "Research and Development",
    "AWS":    "Amazon Web Services",
    "GCP":    "Google Cloud Platform",
    "AI":     "Artificial Intelligence",
    "ML":     "Machine Learning",
    "GPU":    "Graphics Processing Unit",
}


def build_vector_retrieval_tool(vsc_index, reranker=None, top_n: int = 4):
    """
    Factory: returns a StructuredTool wrapping the VS index.

    Args:
        vsc_index : databricks.vector_search index object
        reranker  : Optional CrossEncoder for re-ranking
        top_n     : How many chunks to return after re-ranking
    """

    def _retrieve(query: str, ticker: str = None, top_k: int = 8) -> str:
        kwargs = dict(
            query_text  = query,
            columns     = ["chunk_id", "ticker", "company_name", "filing_type",
                           "period_of_report", "section_name", "chunk_text"],
            num_results = top_k,
        )
        if ticker:
            kwargs["filters"] = {"ticker": ticker.upper()}

        rows = vsc_index.similarity_search(**kwargs).get("result", {}).get("data_array", [])
        keys = ["chunk_id", "ticker", "company_name", "filing_type",
                "period_of_report", "section_name", "chunk_text"]
        chunks = [dict(zip(keys, r)) for r in rows]

        # Re-rank if available
        if reranker and chunks:
            pairs  = [(query, c["chunk_text"]) for c in chunks]
            scores = reranker.predict(pairs)
            chunks = [c for _, c in sorted(zip(scores, chunks),
                                           key=lambda x: x[0], reverse=True)][:top_n]
        else:
            chunks = chunks[:top_n]

        if not chunks:
            return "No relevant documents found."

        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(
                f"[Source {i}] {c['company_name']} ({c['ticker']}) | "
                f"{c['filing_type']} | Period: {c['period_of_report']} | "
                f"Section: {c['section_name']}\n\n{c['chunk_text']}"
            )
        return "\n\n" + ("-" * 60 + "\n\n").join(parts)

    return StructuredTool(
        name        = "vector_retrieval",
        description = (
            "Search the SEC filing knowledge base using semantic similarity. "
            "Use for questions about company financials, risk factors, business "
            "strategy, MD&A, guidance, competitive landscape. "
            "Filter by ticker (e.g. 'AAPL') for company-specific queries."
        ),
        func        = _retrieve,
        args_schema = VectorRetrievalInput,
    )


def build_financial_calculator_tool() -> StructuredTool:
    """Returns a safe math calculator tool."""

    def _calculate(expression: str) -> str:
        allowed = set("0123456789+-*/().eE% \t")
        if not all(c in allowed for c in expression.replace(",", "")):
            return "❌ Invalid: only numeric operators allowed."
        try:
            clean  = expression.replace(",", "")
            result = eval(clean, {"__builtins__": {}}, {})  # sandboxed
            return f"✅ Result: {result:,.6f}"
        except Exception as e:
            return f"❌ Calculation error: {e}"

    return StructuredTool(
        name        = "financial_calculator",
        description = (
            "Evaluate financial math expressions. "
            "Examples:\n"
            "  YoY growth : '(new - old) / old * 100'\n"
            "  Gross margin: '(revenue - cogs) / revenue * 100'\n"
            "  P/E ratio   : 'price / eps'"
        ),
        func        = _calculate,
        args_schema = CalculatorInput,
    )


def build_sql_tool(spark_session) -> StructuredTool:
    """Returns a read-only SQL tool bound to the given SparkSession."""

    def _sql(sql: str) -> str:
        if not sql.strip().upper().startswith("SELECT"):
            return "❌ Only SELECT statements are permitted."
        try:
            df = spark_session.sql(sql).limit(25)
            return df.toPandas().to_string(index=False)
        except Exception as e:
            return f"❌ SQL error: {e}"

    return StructuredTool(
        name        = "sql_query",
        description = (
            "Run read-only SQL SELECT against Unity Catalog Delta tables.\n"
            "Available tables:\n"
            "  fin_rag_catalog.financial_rag.bronze_sec_filings\n"
            "  fin_rag_catalog.financial_rag.silver_chunked_documents\n"
            "Use for aggregations, company counts, date filters."
        ),
        func        = _sql,
        args_schema = SQLQueryInput,
    )


def build_acronym_resolver_tool() -> StructuredTool:
    """Returns the acronym resolution tool."""

    def _resolve(text: str) -> str:
        found = {
            acr: defn
            for acr, defn in FINANCIAL_ACRONYMS.items()
            if re.search(rf"\b{re.escape(acr)}\b", text, re.IGNORECASE)
        }
        if not found:
            return "No known financial acronyms detected."
        return "Financial acronym glossary:\n" + "\n".join(
            f"  • {k}: {v}" for k, v in found.items()
        )

    return StructuredTool(
        name        = "acronym_resolver",
        description = (
            "Resolve financial acronyms in user text. "
            "Call first if the query contains terms like EPS, EBITDA, CAGR, NIM, CET1, etc."
        ),
        func        = _resolve,
        args_schema = AcronymInput,
    )


def get_all_tools(vsc_index, spark_session, reranker=None, top_n: int = 4) -> list:
    """
    Convenience function — returns all four tools ready to pass to the agent.

    Usage:
        tools = get_all_tools(vsc_index=index, spark_session=spark)
        agent = create_react_agent(llm, tools, prompt)
    """
    return [
        build_vector_retrieval_tool(vsc_index, reranker, top_n),
        build_financial_calculator_tool(),
        build_sql_tool(spark_session),
        build_acronym_resolver_tool(),
    ]
