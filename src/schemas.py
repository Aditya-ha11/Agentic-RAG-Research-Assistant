"""Pydantic schemas for planning, routing, grading, tracing, budgets, and eval."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

SourceTool = Literal["documents", "web", "database"]


class BudgetConfig(BaseModel):
    """Hard limits per question to prevent runaway agent loops and spend."""

    max_steps: int = Field(default=10, ge=1, le=30)
    max_retries_per_subq: int = Field(default=2, ge=0, le=5)
    max_tokens: int = Field(default=12000, ge=256, le=200000)
    max_cost_usd: float = Field(default=0.05, ge=0.0001, le=5.0)


class ComplexityDecision(BaseModel):
    """Triage decision: route simple questions to single-pass RAG to save cost."""

    needs_agent: bool
    reason: str
    estimated_sources: list[SourceTool] = Field(default_factory=list)


class SubQuestion(BaseModel):
    """One decomposed step routed to the best source tool."""

    id: str = Field(..., description="Short identifier like q1, q2")
    question: str = Field(..., description="Focused standalone sub-question")
    tool: SourceTool = Field(..., description="Best source tool for this sub-question")
    rationale: str = Field(default="", description="Why this tool was selected")


class ResearchPlan(BaseModel):
    """Structured plan created by the agent before retrieval."""

    original_question: str
    sub_questions: list[SubQuestion] = Field(min_length=1, max_length=5)
    planning_notes: str = ""


class EvidenceItem(BaseModel):
    """Normalized chunk/row/snippet returned by any tool."""

    source_type: SourceTool
    source_id: str = Field(..., description="Citation handle, e.g. file#section, table, or URL")
    title: str
    content: str
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    is_live: bool = Field(default=True, description="False for offline web snapshot fallback")
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceGrade(BaseModel):
    """Structured grading output assessing whether retrieved evidence suffices."""

    score: float = Field(ge=0.0, le=1.0, description="Relevance/completeness score")
    sufficient: bool = Field(description="True if evidence can answer the sub-question")
    reasoning: str
    missing_info: str = ""


class QueryRewrite(BaseModel):
    """Rewritten query (and optional tool switch) after weak evidence."""

    rewritten_query: str
    suggested_tool: SourceTool
    reason: str


class Citation(BaseModel):
    """Verified citation attached to the synthesized answer."""

    label: str
    source_type: SourceTool
    source_id: str
    excerpt: str


class SynthesizedAnswer(BaseModel):
    """Final grounded answer with citations and self-check status."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool = True
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    self_check_notes: str = ""


class TraceStep(BaseModel):
    """Single step logged in the agent execution trace."""

    step_num: int
    node: str
    summary: str
    tool: str | None = None
    query: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class UsageStats(BaseModel):
    steps: int = 0
    retrieval_calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class ResearchResult(BaseModel):
    """Output of the Agentic RAG Research Assistant."""

    question: str
    mode: Literal["agentic", "single_pass_routed"] = "agentic"
    provider: str
    model: str
    web_live: bool = False
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool = True
    confidence: float = 0.8
    self_check_notes: str = ""
    complexity: ComplexityDecision | None = None
    plan: ResearchPlan | None = None
    sources_used: list[SourceTool] = Field(default_factory=list)
    budget: BudgetConfig
    budget_stopped: bool = False
    budget_stop_reason: str = ""
    usage: UsageStats = Field(default_factory=UsageStats)
    trace: list[TraceStep] = Field(default_factory=list)


class BaselineResult(BaseModel):
    """Output of the simple single-pass document-only RAG baseline."""

    question: str
    provider: str
    model: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    sources_used: list[SourceTool] = Field(default_factory=lambda: ["documents"])
    usage: UsageStats = Field(default_factory=UsageStats)


class EvalQuestion(BaseModel):
    id: str
    question: str
    category: Literal["single_hop_doc", "db_only", "web_only", "multi_hop"]
    expected_sources: list[SourceTool]
    expected_keywords: list[str]
    notes: str = ""
