"""Simple single-pass document-only RAG baseline for comparison."""

from __future__ import annotations

import time

from src.llm_engine import LLMEngine
from src.schemas import BaselineResult, UsageStats
from src.tools import search_documents


def run_baseline(
    question: str,
    provider: str | None = None,
    top_k: int = 4,
    doc_filter: str | None = None,
) -> BaselineResult:
    """Single document search + single synthesis call (no planning, no web/DB, no retries)."""
    engine = LLMEngine(requested_provider=provider)
    t0 = time.perf_counter()
    evidence = search_documents(question, top_k=top_k, filename_filter=doc_filter)
    synthesized, usage = engine.synthesize_answer(question=question, evidence=evidence)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BaselineResult(
        question=question,
        provider=engine.provider,
        model=engine.model,
        answer=synthesized.answer,
        citations=synthesized.citations,
        sources_used=["documents"],
        usage=UsageStats(
            steps=2,
            retrieval_calls=1,
            retries=0,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=elapsed_ms,
        ),
    )
