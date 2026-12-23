"""The three agent tools: search_documents, search_web, and query_database."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from src.config import WEB_CACHE_PATH, has_tavily
from src.db import run_readonly_query
from src.schemas import EvidenceItem
from src.vector_store import _tokenize, get_vector_store


def search_documents(
    query: str, top_k: int = 4, filename_filter: str | None = None
) -> list[EvidenceItem]:
    """Tool 1: Hybrid ChromaDB vector search over NovaCloud & uploaded documents."""
    store = get_vector_store()
    return store.search(query=query, top_k=top_k, filename_filter=filename_filter)


def _search_web_cache(query: str, top_k: int = 3) -> list[EvidenceItem]:
    """Fallback offline snapshot search when TAVILY_API_KEY is not configured."""
    if not WEB_CACHE_PATH.exists():
        return []
    entries = json.loads(WEB_CACHE_PATH.read_text(encoding="utf-8"))
    q_tokens = set(_tokenize(query))
    scored: list[EvidenceItem] = []
    for item in entries:
        haystack = f"{item['title']} {item['snippet']}"
        h_tokens = set(_tokenize(haystack))
        overlap = len(q_tokens & h_tokens)
        score = round(min(1.0, overlap / max(len(q_tokens), 1)), 4)
        # Small boost for key regulatory / benchmark phrase matches
        lower_q = query.lower()
        lower_h = haystack.lower()
        for phrase in ["eu ai act", "ndr", "saas", "qdrant", "pinecone", "h100", "gpu", "nist"]:
            if phrase in lower_q and phrase in lower_h:
                score = min(1.0, round(score + 0.25, 4))
        scored.append(
            EvidenceItem(
                source_type="web",
                source_id=item["url"],
                title=f"[OFFLINE WEB CACHE] {item['title']}",
                content=item["snippet"],
                score=score,
                is_live=False,
                metadata={"url": item["url"], "mode": "offline_cache"},
            )
        )
    scored.sort(key=lambda x: x.score, reverse=True)
    return [s for s in scored[:top_k] if s.score > 0.08]


def search_web(query: str, top_k: int = 3, force_offline: bool = False) -> list[EvidenceItem]:
    """Tool 2: Tavily live web search, with clearly labeled offline cache fallback."""
    if not force_offline and has_tavily():
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
            response = client.search(query=query, max_results=top_k, search_depth="basic")
            items: list[EvidenceItem] = []
            for r in response.get("results", []):
                items.append(
                    EvidenceItem(
                        source_type="web",
                        source_id=r.get("url", "web"),
                        title=r.get("title", "Web Result"),
                        content=r.get("content", ""),
                        score=round(min(1.0, float(r.get("score", 0.7))), 4),
                        is_live=True,
                        metadata={"url": r.get("url", ""), "mode": "tavily_live"},
                    )
                )
            return items
        except Exception as exc:
            # Degrade cleanly to offline cache with warning metadata
            cached = _search_web_cache(query, top_k=top_k)
            for c in cached:
                c.metadata["tavily_error"] = str(exc)
            return cached
    return _search_web_cache(query, top_k=top_k)


def _format_sql_rows(sql: str, result: dict[str, Any]) -> str:
    rows = result["rows"]
    if not rows:
        return f"Executed SQL: `{sql}`\nReturned 0 rows."
    header = " | ".join(result["columns"])
    sep = " | ".join("---" for _ in result["columns"])
    lines = [f"Executed SQL: `{sql}`", header, sep]
    for row in rows:
        lines.append(" | ".join(str(row.get(col, "")) for col in result["columns"]))
    if result["truncated"]:
        lines.append("... (truncated to row limit)")
    return "\n".join(lines)


def query_database(sql: str) -> list[EvidenceItem]:
    """Tool 3: Execute a validated read-only SELECT query against SQLite research.db."""
    try:
        result = run_readonly_query(sql)
    except Exception as exc:
        return [
            EvidenceItem(
                source_type="database",
                source_id="research.db#error",
                title="SQLite Query Error",
                content=f"Query failed or was blocked: {exc}",
                score=0.0,
                is_live=True,
                metadata={"sql": sql, "error": str(exc)},
            )
        ]

    # Infer primary table name for clean citation label
    match = re.search(r"\bFROM\s+([a-zA-Z_][a-zA-Z0-9_]*)", result["sql"], re.IGNORECASE)
    table_name = match.group(1) if match else "research.db"
    row_count = result["row_count"]
    score = 0.92 if row_count > 0 else 0.15
    return [
        EvidenceItem(
            source_type="database",
            source_id=f"research.db#{table_name}",
            title=f"SQLite Query ({table_name}, {row_count} rows)",
            content=_format_sql_rows(result["sql"], result),
            score=score,
            is_live=True,
            metadata={
                "sql": result["sql"],
                "row_count": row_count,
                "latency_ms": result["latency_ms"],
                "rows": result["rows"],
            },
        )
    ]
