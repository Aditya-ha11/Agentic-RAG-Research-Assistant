"""Evaluation benchmark comparing Agentic RAG vs Single-Pass Baseline."""

from __future__ import annotations

import json
import math
from typing import Any

from src.agent import run_agent
from src.baseline import run_baseline
from src.config import EVAL_QUESTIONS_PATH, EVAL_REPORT_PATH, EVAL_RESULTS_PATH
from src.db import init_db
from src.schemas import BudgetConfig, EvalQuestion
from src.vector_store import get_vector_store


def _keyword_score(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    ans_norm = answer.lower().replace(",", "")
    hits = 0
    for kw in expected_keywords:
        kw_norm = kw.lower().replace(",", "")
        if kw_norm in ans_norm:
            hits += 1
    return round(hits / len(expected_keywords), 4)


def _source_coverage(used: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    used_set = set(used)
    return round(sum(1 for s in expected if s in used_set) / len(expected), 4)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def load_eval_questions() -> list[EvalQuestion]:
    raw = json.loads(EVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))
    return [EvalQuestion(**item) for item in raw]


def run_evaluation(
    provider: str | None = None,
    budget: BudgetConfig | None = None,
    always_use_agent: bool = False,
    force_offline_web: bool = False,
) -> dict[str, Any]:
    # Warm up SQLite and ChromaDB once so cold-start doesn't skew latency comparison
    init_db()
    get_vector_store()

    questions = load_eval_questions()
    rows: list[dict[str, Any]] = []

    for q in questions:
        base = run_baseline(q.question, provider=provider)
        agent = run_agent(
            q.question,
            provider=provider,
            budget=budget,
            always_use_agent=always_use_agent,
            force_offline_web=force_offline_web,
        )

        base_kw = _keyword_score(base.answer, q.expected_keywords)
        agent_kw = _keyword_score(agent.answer, q.expected_keywords)
        base_src = _source_coverage(base.sources_used, q.expected_sources)
        agent_src = _source_coverage(agent.sources_used, q.expected_sources)

        rows.append(
            {
                "id": q.id,
                "category": q.category,
                "question": q.question,
                "expected_sources": q.expected_sources,
                "agent_mode": agent.mode,
                "agent_sources": agent.sources_used,
                "baseline_sources": base.sources_used,
                "baseline_accuracy": base_kw,
                "agent_accuracy": agent_kw,
                "baseline_pass": base_kw >= 0.75,
                "agent_pass": agent_kw >= 0.75,
                "baseline_source_coverage": base_src,
                "agent_source_coverage": agent_src,
                "agent_steps": agent.usage.steps,
                "baseline_steps": base.usage.steps,
                "agent_retries": agent.usage.retries,
                "agent_tokens": agent.usage.total_tokens,
                "baseline_tokens": base.usage.total_tokens,
                "agent_cost_usd": agent.usage.cost_usd,
                "baseline_cost_usd": base.usage.cost_usd,
                "agent_latency_ms": agent.usage.latency_ms,
                "baseline_latency_ms": base.usage.latency_ms,
                "budget_stopped": agent.budget_stopped,
            }
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(subset), 1)
        base_cost = sum(r["baseline_cost_usd"] for r in subset)
        agent_cost = sum(r["agent_cost_usd"] for r in subset)
        return {
            "count": len(subset),
            "baseline_avg_accuracy": round(sum(r["baseline_accuracy"] for r in subset) / n, 4),
            "agent_avg_accuracy": round(sum(r["agent_accuracy"] for r in subset) / n, 4),
            "baseline_pass_rate": round(sum(1 for r in subset if r["baseline_pass"]) / n, 4),
            "agent_pass_rate": round(sum(1 for r in subset if r["agent_pass"]) / n, 4),
            "baseline_source_coverage": round(sum(r["baseline_source_coverage"] for r in subset) / n, 4),
            "agent_source_coverage": round(sum(r["agent_source_coverage"] for r in subset) / n, 4),
            "avg_agent_steps": round(sum(r["agent_steps"] for r in subset) / n, 2),
            "avg_agent_retries": round(sum(r["agent_retries"] for r in subset) / n, 2),
            "total_baseline_cost_usd": round(base_cost, 6),
            "total_agent_cost_usd": round(agent_cost, 6),
            "cost_multiplier_vs_baseline": round(agent_cost / base_cost, 2) if base_cost > 0 else 0.0,
            "avg_baseline_latency_ms": round(sum(r["baseline_latency_ms"] for r in subset) / n, 2),
            "avg_agent_latency_ms": round(sum(r["agent_latency_ms"] for r in subset) / n, 2),
            "p95_agent_latency_ms": _percentile([r["agent_latency_ms"] for r in subset], 95),
        }

    overall = _agg(rows)
    multi_hop = _agg([r for r in rows if r["category"] == "multi_hop"])
    by_category = {
        cat: _agg([r for r in rows if r["category"] == cat])
        for cat in ["single_hop_doc", "db_only", "web_only", "multi_hop"]
    }

    summary = {
        "overall": overall,
        "multi_hop": multi_hop,
        "by_category": by_category,
        "details": rows,
    }

    EVAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    EVAL_REPORT_PATH.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


def render_markdown_report(summary: dict[str, Any]) -> str:
    ov = summary["overall"]
    mh = summary["multi_hop"]
    lines = [
        "# Agentic RAG vs. Single-Pass Baseline Evaluation",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Single-Pass Baseline | Agentic RAG |",
        "|---|---:|---:|",
        f"| Overall Avg Accuracy (keyword match) | {ov['baseline_avg_accuracy']*100:.1f}% | {ov['agent_avg_accuracy']*100:.1f}% |",
        f"| **Multi-Hop Avg Accuracy** | {mh['baseline_avg_accuracy']*100:.1f}% | **{mh['agent_avg_accuracy']*100:.1f}%** |",
        f"| Multi-Hop Pass Rate (>=75%) | {mh['baseline_pass_rate']*100:.1f}% | {mh['agent_pass_rate']*100:.1f}% |",
        f"| Source Coverage (all expected tools hit) | {ov['baseline_source_coverage']*100:.1f}% | {ov['agent_source_coverage']*100:.1f}% |",
        f"| Avg Steps per Question | 2.00 | {ov['avg_agent_steps']:.2f} |",
        f"| Avg Retrieval Retries per Question | 0.00 | {ov['avg_agent_retries']:.2f} |",
        f"| Total Cost (USD) | ${ov['total_baseline_cost_usd']:.6f} | ${ov['total_agent_cost_usd']:.6f} ({ov['cost_multiplier_vs_baseline']}x) |",
        f"| Avg Latency (ms) | {ov['avg_baseline_latency_ms']:.1f} | {ov['avg_agent_latency_ms']:.1f} (p95: {ov['p95_agent_latency_ms']:.1f}) |",
        "",
        "## Breakdown by Category",
        "",
        "| Category | N | Baseline Acc | Agentic Acc | Cost Multiplier | Avg Steps |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cat, stats in summary["by_category"].items():
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['baseline_avg_accuracy']*100:.1f}% | "
            f"{stats['agent_avg_accuracy']*100:.1f}% | {stats['cost_multiplier_vs_baseline']}x | "
            f"{stats['avg_agent_steps']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Per-Question Results",
            "",
            "| ID | Category | Mode | Base Acc | Agent Acc | Sources Hit | Steps | Retries |",
            "|---|---|---|---:|---:|---|---:|---:|",
        ]
    )
    for r in summary["details"]:
        lines.append(
            f"| {r['id']} | `{r['category']}` | `{r['agent_mode']}` | "
            f"{r['baseline_accuracy']*100:.0f}% | {r['agent_accuracy']*100:.0f}% | "
            f"{','.join(r['agent_sources'])} | {r['agent_steps']} | {r['agent_retries']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    out = run_evaluation()
    print(render_markdown_report(out))
