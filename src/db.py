"""SQLite research database with strict read-only SELECT validation."""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from src.config import DB_PATH

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|GRANT|REVOKE|EXECUTE)\b",
    re.IGNORECASE,
)

SCHEMA_DESCRIPTION = """
Tables in NovaCloud research.db (SQLite, read-only):

1. products(product_id, name, category, monthly_base_price_usd, sla_uptime_pct, launched_quarter)
   - name examples: 'VectorCore', 'RouterLLM', 'NovaStream', 'AgentGuard'
2. quarterly_metrics(quarter, revenue_m_usd, gross_margin_pct, ndr_pct, churn_pct, enterprise_customers, avg_gpu_cost_per_1m_tokens_usd)
   - quarter format: 'YYYY-QN' (e.g. '2025-Q3', '2026-Q1', '2026-Q2', '2026-Q3')
3. customers(customer_id, name, tier, region, mrr_usd, primary_product, health_score, renewal_quarter)
   - tier values: 'Enterprise', 'Growth'
   - region values: 'us-east-1', 'us-west-2', 'eu-west-1'
   - renewal_quarter format: 'YYYY-QN' (e.g. '2026-Q4', '2027-Q1')
4. incidents(incident_id, quarter, severity, region, service, duration_minutes, sla_breached, root_cause_short)
   - incident_id examples: 'INC-2026-019', 'INC-2026-041', 'INC-2026-063'
   - severity values: 'SEV-1', 'SEV-2'; sla_breached: 1 (yes) or 0 (no)
""".strip()


def validate_select_sql(sql: str) -> str:
    """Validate that SQL is a single safe read-only SELECT/WITH query."""
    cleaned = sql.strip()
    if not cleaned:
        raise ValueError("SQL query is empty.")
    # Remove single trailing semicolon if present, reject multiple statements
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    # Strip SQL comments to prevent smuggling
    without_comments = re.sub(r"--.*?$|/\*.*?\*/", " ", cleaned, flags=re.MULTILINE | re.DOTALL).strip()
    if not re.match(r"^(SELECT|WITH)\b", without_comments, flags=re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    if FORBIDDEN_SQL_PATTERN.search(without_comments):
        raise ValueError("Forbidden write/DDL keyword detected in SQL query.")
    return without_comments


def init_db(db_path: Path = DB_PATH, force: bool = False) -> Path:
    """Create and seed the NovaCloud SQLite database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and not force:
        # Check tables exist
        with sqlite3.connect(db_path) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        if {"products", "quarterly_metrics", "customers", "incidents"}.issubset(tables):
            return db_path

    if db_path.exists() and force:
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                monthly_base_price_usd INTEGER NOT NULL,
                sla_uptime_pct REAL NOT NULL,
                launched_quarter TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS quarterly_metrics (
                quarter TEXT PRIMARY KEY,
                revenue_m_usd REAL NOT NULL,
                gross_margin_pct REAL NOT NULL,
                ndr_pct REAL NOT NULL,
                churn_pct REAL NOT NULL,
                enterprise_customers INTEGER NOT NULL,
                avg_gpu_cost_per_1m_tokens_usd REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS customers (
                customer_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                tier TEXT NOT NULL,
                region TEXT NOT NULL,
                mrr_usd INTEGER NOT NULL,
                primary_product TEXT NOT NULL,
                health_score INTEGER NOT NULL,
                renewal_quarter TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                quarter TEXT NOT NULL,
                severity TEXT NOT NULL,
                region TEXT NOT NULL,
                service TEXT NOT NULL,
                duration_minutes INTEGER NOT NULL,
                sla_breached INTEGER NOT NULL,
                root_cause_short TEXT NOT NULL
            );
            """
        )

        conn.executemany(
            "INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("P01", "VectorCore", "Vector DB", 1800, 99.95, "2024-Q2"),
                ("P02", "RouterLLM", "LLM Gateway", 950, 99.95, "2025-Q1"),
                ("P03", "NovaStream", "Ingestion", 700, 99.90, "2025-Q3"),
                ("P04", "AgentGuard", "Agent Governance", 1200, 99.95, "2026-Q3"),
            ],
        )

        conn.executemany(
            "INSERT OR REPLACE INTO quarterly_metrics VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("2025-Q3", 6.4, 70.5, 114.0, 5.9, 52, 0.48),
                ("2025-Q4", 7.3, 71.8, 116.5, 5.4, 61, 0.44),
                ("2026-Q1", 8.5, 73.2, 119.0, 4.8, 70, 0.40),
                ("2026-Q2", 9.8, 74.6, 121.0, 4.5, 79, 0.36),
                ("2026-Q3", 11.4, 76.1, 124.5, 4.1, 88, 0.32),
            ],
        )

        conn.executemany(
            "INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("C001", "Meridian Bank", "Enterprise", "us-east-1", 42000, "VectorCore", 88, "2026-Q4"),
                ("C002", "Helios Health", "Enterprise", "us-east-1", 38000, "VectorCore", 82, "2027-Q1"),
                ("C003", "Nordic Logistics", "Enterprise", "eu-west-1", 29500, "RouterLLM", 94, "2026-Q4"),
                ("C004", "Apex Retail", "Growth", "us-west-2", 12000, "NovaStream", 79, "2027-Q1"),
                ("C005", "Vanguard Bio", "Enterprise", "eu-west-1", 35000, "AgentGuard", 91, "2027-Q2"),
                ("C006", "Cobalt FinTech", "Enterprise", "us-east-1", 25000, "VectorCore", 76, "2026-Q4"),
                ("C007", "Stratos Media", "Growth", "us-west-2", 9500, "RouterLLM", 86, "2027-Q2"),
                ("C008", "Alpen Insurance", "Enterprise", "eu-west-1", 31000, "VectorCore", 90, "2027-Q1"),
            ],
        )

        conn.executemany(
            "INSERT OR REPLACE INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("INC-2026-019", "2026-Q1", "SEV-2", "us-west-2", "NovaStream", 22, 0, "Kafka consumer lag spike"),
                ("INC-2026-041", "2026-Q2", "SEV-1", "us-east-1", "VectorCore", 47, 1, "Redis cache stampede after migration"),
                ("INC-2026-063", "2026-Q3", "SEV-2", "eu-west-1", "RouterLLM", 15, 0, "Upstream provider HTTP 429 burst"),
            ],
        )
        conn.commit()
    return db_path


def run_readonly_query(
    sql: str,
    db_path: Path = DB_PATH,
    max_rows: int = 25,
    timeout_seconds: float = 3.0,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query with row limit and timeout."""
    init_db(db_path)
    safe_sql = validate_select_sql(sql)
    # Enforce read-only mode at SQLite URI level too
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    start = time.perf_counter()
    deadline = start + timeout_seconds

    def _progress_handler() -> int:
        return 1 if time.perf_counter() > deadline else 0

    conn = sqlite3.connect(uri, uri=True, timeout=timeout_seconds)
    try:
        conn.row_factory = sqlite3.Row
        conn.set_progress_handler(_progress_handler, 1000)
        cursor = conn.execute(safe_sql)
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        data = [dict(r) for r in rows]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return {
            "sql": safe_sql,
            "columns": columns,
            "rows": data,
            "row_count": len(data),
            "truncated": truncated,
            "latency_ms": round(elapsed_ms, 2),
        }
    finally:
        conn.close()


def get_table_preview(table_name: str, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    allowed = {"products", "quarterly_metrics", "customers", "incidents"}
    if table_name not in allowed:
        raise ValueError(f"Unknown table: {table_name}")
    res = run_readonly_query(f"SELECT * FROM {table_name} LIMIT 50", db_path=db_path, max_rows=50)
    return res["rows"]
