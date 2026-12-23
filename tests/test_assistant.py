"""Tests for Agentic RAG Research Assistant."""

from __future__ import annotations

import pytest

from src.agent import run_agent
from src.baseline import run_baseline
from src.db import init_db, run_readonly_query, validate_select_sql
from src.eval import run_evaluation
from src.schemas import BudgetConfig
from src.tools import query_database, search_documents, search_web
from src.vector_store import get_vector_store


def test_sql_validation_blocks_writes_and_multistatement():
    assert validate_select_sql("SELECT * FROM products;") == "SELECT * FROM products"
    for bad in [
        "DROP TABLE products",
        "DELETE FROM customers WHERE customer_id='C001'",
        "INSERT INTO products VALUES ('X','Y','Z',1,99,'2026')",
        "SELECT * FROM products; DROP TABLE products;",
        "PRAGMA table_info(products)",
        "UPDATE customers SET mrr_usd = 0",
    ]:
        with pytest.raises(ValueError):
            validate_select_sql(bad)


def test_sqlite_readonly_tool_executes_and_blocks():
    init_db()
    ok = query_database("SELECT name, mrr_usd FROM customers WHERE tier='Enterprise'")
    assert len(ok) == 1
    assert ok[0].metadata["row_count"] >= 5

    blocked = query_database("DROP TABLE customers")
    assert "error" in blocked[0].source_id


def test_vector_store_and_web_cache_tools():
    store = get_vector_store()
    assert store.ensure_indexed() >= 10
    docs = search_documents("INC-2026-041 cache stampede Redis", top_k=3)
    assert docs
    assert "incident_postmortem_2026_q2.md" in docs[0].source_id

    web = search_web("EU AI Act high-risk enforcement date August 2026", top_k=2, force_offline=True)
    assert web
    assert "August 2, 2026" in web[0].content


def test_simple_question_routes_to_single_pass():
    res = run_agent(
        "What encryption standards does NovaCloud use in transit and at rest?",
        provider="mock",
    )
    assert res.mode == "single_pass_routed"
    assert "TLS 1.3" in res.answer
    assert "AES-256-GCM" in res.answer
    assert res.usage.steps <= 4


def test_multihop_question_beats_baseline():
    q = (
        "Which customers were likely impacted by INC-2026-041, "
        "what SLA credit percentage applies, and what is their combined credit exposure?"
    )
    base = run_baseline(q, provider="mock")
    agent = run_agent(q, provider="mock", force_offline_web=True)

    assert agent.mode == "agentic"
    assert {"documents", "database"}.issubset(set(agent.sources_used))
    assert "10%" in agent.answer
    assert "Meridian Bank" in agent.answer
    assert "10,500" in agent.answer
    # Baseline only has documents, so it cannot know the customer MRR total
    assert "Meridian Bank" not in base.answer


def test_budget_limit_enforced():
    q = (
        "Compare NovaCloud's Q2 and Q3 2026 GPU cost per 1M tokens against "
        "the NIST recommendations for bounded agentic AI and our AgentGuard product."
    )
    tight_budget = BudgetConfig(max_steps=3, max_retries_per_subq=1, max_tokens=12000, max_cost_usd=0.05)
    res = run_agent(q, provider="mock", budget=tight_budget, always_use_agent=True, force_offline_web=True)
    assert res.budget_stopped is True
    assert "max_steps" in res.budget_stop_reason


def test_eval_suite_runs_and_agent_wins_multihop():
    summary = run_evaluation(provider="mock", force_offline_web=True)
    assert summary["multi_hop"]["agent_avg_accuracy"] > summary["multi_hop"]["baseline_avg_accuracy"]
    assert summary["overall"]["agent_source_coverage"] >= 0.90
