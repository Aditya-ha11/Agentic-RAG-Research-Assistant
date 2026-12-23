"""LangGraph Agentic RAG Research Assistant."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import (
    default_max_cost_usd,
    default_max_retries,
    default_max_steps,
    default_max_tokens,
    has_tavily,
)
from src.llm_engine import LLMEngine, LLMCallUsage
from src.schemas import (
    BudgetConfig,
    ComplexityDecision,
    EvidenceGrade,
    EvidenceItem,
    ResearchPlan,
    ResearchResult,
    SourceTool,
    SubQuestion,
    TraceStep,
    UsageStats,
)
from src.tools import query_database, search_documents, search_web


class AgentState(TypedDict, total=False):
    question: str
    always_use_agent: bool
    budget: BudgetConfig
    force_offline_web: bool
    doc_filter: str | None

    mode: Literal["agentic", "single_pass_routed"]
    complexity: ComplexityDecision
    plan: ResearchPlan

    # Iteration tracking
    subq_index: int
    current_query: str
    current_tool: SourceTool
    retries_for_current: int
    tried_tools: list[SourceTool]
    last_evidence: list[EvidenceItem]
    last_grade: EvidenceGrade
    needs_rewrite: bool

    # Accumulated state
    all_evidence: list[EvidenceItem]
    trace: list[TraceStep]
    steps: int
    retrieval_calls: int
    total_retries: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    budget_stopped: bool
    budget_stop_reason: str

    # Final output
    result: ResearchResult


def _add_usage(state: AgentState, usage: LLMCallUsage) -> dict[str, Any]:
    return {
        "input_tokens": state.get("input_tokens", 0) + usage.input_tokens,
        "output_tokens": state.get("output_tokens", 0) + usage.output_tokens,
        "cost_usd": round(state.get("cost_usd", 0.0) + usage.cost_usd, 6),
    }


def _check_budget(state: AgentState) -> str | None:
    budget = state["budget"]
    steps = state.get("steps", 0)
    total_tokens = state.get("input_tokens", 0) + state.get("output_tokens", 0)
    cost = state.get("cost_usd", 0.0)
    # Reserve 1 step for the final synthesize node so total steps stay <= max_steps
    if steps >= max(1, budget.max_steps - 1):
        return f"Reached max_steps limit ({budget.max_steps}/{budget.max_steps}, reserved final step for synthesis)."
    if total_tokens >= budget.max_tokens:
        return f"Reached max_tokens limit ({total_tokens}/{budget.max_tokens})."
    if cost >= budget.max_cost_usd:
        return f"Reached max_cost_usd limit (${cost:.5f}/${budget.max_cost_usd:.5f})."
    return None


def _append_trace(state: AgentState, step: TraceStep) -> list[TraceStep]:
    return list(state.get("trace", [])) + [step]


def build_agent_graph(engine: LLMEngine):
    """Compile the LangGraph workflow for the Agentic RAG Research Assistant."""

    def triage_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        decision, usage = engine.classify_complexity(state["question"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        use_agent = state.get("always_use_agent", False) or decision.needs_agent
        mode: Literal["agentic", "single_pass_routed"] = (
            "agentic" if use_agent else "single_pass_routed"
        )
        step = TraceStep(
            step_num=step_num,
            node="triage",
            summary=f"Routed to {mode}: {decision.reason}",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            details={"needs_agent": decision.needs_agent, "estimated_sources": decision.estimated_sources},
        )
        upd: dict[str, Any] = {
            "complexity": decision,
            "mode": mode,
            "steps": step_num,
            "trace": _append_trace(state, step),
        }
        upd.update(_add_usage(state, usage))
        return upd

    def single_pass_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        ev = search_documents(state["question"], top_k=4, filename_filter=state.get("doc_filter"))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        step = TraceStep(
            step_num=step_num,
            node="single_pass_retrieve",
            summary=f"Simple question: ran 1 document search ({len(ev)} chunks) to save cost.",
            tool="documents",
            query=state["question"],
            latency_ms=latency_ms,
            details={"top_score": ev[0].score if ev else 0.0},
        )
        return {
            "steps": step_num,
            "retrieval_calls": state.get("retrieval_calls", 0) + 1,
            "all_evidence": ev,
            "last_evidence": ev,
            "trace": _append_trace(state, step),
        }

    def plan_node(state: AgentState) -> dict[str, Any]:
        stop_reason = _check_budget(state)
        if stop_reason:
            return {"budget_stopped": True, "budget_stop_reason": stop_reason}

        t0 = time.perf_counter()
        plan, usage = engine.plan_question(state["question"])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        first = plan.sub_questions[0]
        step = TraceStep(
            step_num=step_num,
            node="plan",
            summary=f"Split into {len(plan.sub_questions)} sub-question(s): "
            + ", ".join(f"{s.id}->{s.tool}" for s in plan.sub_questions),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            details={"sub_questions": [s.model_dump() for s in plan.sub_questions]},
        )
        upd: dict[str, Any] = {
            "plan": plan,
            "subq_index": 0,
            "current_query": first.question,
            "current_tool": first.tool,
            "retries_for_current": 0,
            "tried_tools": [first.tool],
            "steps": step_num,
            "trace": _append_trace(state, step),
        }
        upd.update(_add_usage(state, usage))
        return upd

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        stop_reason = _check_budget(state)
        if stop_reason:
            return {"budget_stopped": True, "budget_stop_reason": stop_reason}

        tool = state["current_tool"]
        query = state["current_query"]
        sql_usage = LLMCallUsage()
        t0 = time.perf_counter()

        details: dict[str, Any] = {}
        if tool == "documents":
            ev = search_documents(query, top_k=4, filename_filter=state.get("doc_filter"))
        elif tool == "web":
            ev = search_web(query, top_k=3, force_offline=state.get("force_offline_web", False))
            details["live_web"] = any(e.is_live for e in ev)
        else:
            sql, sql_usage = engine.generate_sql(query)
            details["generated_sql"] = sql
            ev = query_database(sql)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        subq = state["plan"].sub_questions[state["subq_index"]]
        step = TraceStep(
            step_num=step_num,
            node="retrieve",
            summary=f"[{subq.id}] Called `{tool}` -> {len(ev)} item(s) (top={ev[0].score if ev else 0.0:.2f})",
            tool=tool,
            query=query,
            input_tokens=sql_usage.input_tokens,
            output_tokens=sql_usage.output_tokens,
            cost_usd=sql_usage.cost_usd,
            latency_ms=latency_ms,
            details={**details, "sources": [e.source_id for e in ev[:4]]},
        )
        upd: dict[str, Any] = {
            "steps": step_num,
            "retrieval_calls": state.get("retrieval_calls", 0) + 1,
            "last_evidence": ev,
            "all_evidence": list(state.get("all_evidence", [])) + ev,
            "trace": _append_trace(state, step),
        }
        upd.update(_add_usage(state, sql_usage))
        return upd

    def grade_node(state: AgentState) -> dict[str, Any]:
        stop_reason = _check_budget(state)
        if stop_reason:
            return {"budget_stopped": True, "budget_stop_reason": stop_reason}

        t0 = time.perf_counter()
        subq = state["plan"].sub_questions[state["subq_index"]]
        grade, usage = engine.grade_evidence(subq.question, state.get("last_evidence", []))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        step = TraceStep(
            step_num=step_num,
            node="grade",
            summary=f"[{subq.id}] Evidence grade={grade.score:.2f} (sufficient={grade.sufficient}): {grade.reasoning}",
            tool=state["current_tool"],
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            details=grade.model_dump(),
        )
        upd: dict[str, Any] = {
            "steps": step_num,
            "last_grade": grade,
            "trace": _append_trace(state, step),
        }
        upd.update(_add_usage(state, usage))

        # If sufficient or out of retries, prepare to move to next sub-question
        retries = state.get("retries_for_current", 0)
        if grade.sufficient or retries >= state["budget"].max_retries_per_subq:
            upd["needs_rewrite"] = False
            next_idx = state["subq_index"] + 1
            upd["subq_index"] = next_idx
            if next_idx < len(state["plan"].sub_questions):
                nxt = state["plan"].sub_questions[next_idx]
                upd["current_query"] = nxt.question
                upd["current_tool"] = nxt.tool
                upd["retries_for_current"] = 0
                upd["tried_tools"] = [nxt.tool]
        else:
            upd["needs_rewrite"] = True
        return upd

    def rewrite_node(state: AgentState) -> dict[str, Any]:
        stop_reason = _check_budget(state)
        if stop_reason:
            return {"budget_stopped": True, "budget_stop_reason": stop_reason}

        t0 = time.perf_counter()
        subq = state["plan"].sub_questions[state["subq_index"]]
        rewrite, usage = engine.rewrite_query(
            sub_question=subq.question,
            grade=state["last_grade"],
            current_tool=state["current_tool"],
            tried_tools=state.get("tried_tools", []),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        tried = list(dict.fromkeys(state.get("tried_tools", []) + [rewrite.suggested_tool]))
        step = TraceStep(
            step_num=step_num,
            node="rewrite",
            summary=f"[{subq.id}] Retry #{state.get('retries_for_current', 0)+1}: `{rewrite.rewritten_query}` (tool={rewrite.suggested_tool})",
            tool=rewrite.suggested_tool,
            query=rewrite.rewritten_query,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            details=rewrite.model_dump(),
        )
        upd: dict[str, Any] = {
            "steps": step_num,
            "current_query": rewrite.rewritten_query,
            "current_tool": rewrite.suggested_tool,
            "tried_tools": tried,
            "retries_for_current": state.get("retries_for_current", 0) + 1,
            "total_retries": state.get("total_retries", 0) + 1,
            "trace": _append_trace(state, step),
        }
        upd.update(_add_usage(state, usage))
        return upd

    def synthesize_node(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        all_ev = state.get("all_evidence", [])
        synthesized, usage = engine.synthesize_answer(
            question=state["question"],
            evidence=all_ev,
            budget_stopped=state.get("budget_stopped", False),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        step_num = state.get("steps", 0) + 1
        step = TraceStep(
            step_num=step_num,
            node="synthesize",
            summary=f"Synthesized answer with {len(synthesized.citations)} citation(s) (confidence={synthesized.confidence:.2f}).",
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=usage.cost_usd,
            latency_ms=latency_ms,
            details={"grounded": synthesized.grounded, "self_check_notes": synthesized.self_check_notes},
        )
        trace = _append_trace(state, step)
        in_tok = state.get("input_tokens", 0) + usage.input_tokens
        out_tok = state.get("output_tokens", 0) + usage.output_tokens
        total_cost = round(state.get("cost_usd", 0.0) + usage.cost_usd, 6)
        sources_used = sorted({e.source_type for e in all_ev})
        web_live = any(e.source_type == "web" and e.is_live for e in all_ev) if any(e.source_type == "web" for e in all_ev) else has_tavily()

        result = ResearchResult(
            question=state["question"],
            mode=state.get("mode", "agentic"),
            provider=engine.provider,
            model=engine.model,
            web_live=web_live,
            answer=synthesized.answer,
            citations=synthesized.citations,
            grounded=synthesized.grounded,
            confidence=synthesized.confidence,
            self_check_notes=synthesized.self_check_notes,
            complexity=state.get("complexity"),
            plan=state.get("plan"),
            sources_used=sources_used,
            budget=state["budget"],
            budget_stopped=state.get("budget_stopped", False),
            budget_stop_reason=state.get("budget_stop_reason", ""),
            usage=UsageStats(
                steps=step_num,
                retrieval_calls=state.get("retrieval_calls", 0),
                retries=state.get("total_retries", 0),
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
                cost_usd=total_cost,
                latency_ms=round(sum(t.latency_ms for t in trace), 2),
            ),
            trace=trace,
        )
        return {
            "steps": step_num,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": total_cost,
            "trace": trace,
            "result": result,
        }

    # ---------------- Routing edges ----------------
    def route_after_triage(state: AgentState) -> Literal["plan", "single_pass"]:
        return "plan" if state.get("mode") == "agentic" else "single_pass"

    def route_after_plan(state: AgentState) -> Literal["retrieve", "synthesize"]:
        return "synthesize" if state.get("budget_stopped") else "retrieve"

    def route_after_retrieve(state: AgentState) -> Literal["grade", "synthesize"]:
        return "synthesize" if state.get("budget_stopped") else "grade"

    def route_after_grade(state: AgentState) -> Literal["rewrite", "retrieve", "synthesize"]:
        if state.get("budget_stopped"):
            return "synthesize"
        if state.get("needs_rewrite", False):
            return "rewrite"
        if state["subq_index"] >= len(state["plan"].sub_questions):
            return "synthesize"
        return "retrieve"

    def route_after_rewrite(state: AgentState) -> Literal["retrieve", "synthesize"]:
        return "synthesize" if state.get("budget_stopped") else "retrieve"

    graph = StateGraph(AgentState)
    graph.add_node("triage", triage_node)
    graph.add_node("single_pass", single_pass_node)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "triage")
    graph.add_conditional_edges("triage", route_after_triage, {"plan": "plan", "single_pass": "single_pass"})
    graph.add_edge("single_pass", "synthesize")
    graph.add_conditional_edges("plan", route_after_plan, {"retrieve": "retrieve", "synthesize": "synthesize"})
    graph.add_conditional_edges("retrieve", route_after_retrieve, {"grade": "grade", "synthesize": "synthesize"})
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {"rewrite": "rewrite", "retrieve": "retrieve", "synthesize": "synthesize"},
    )
    graph.add_conditional_edges("rewrite", route_after_rewrite, {"retrieve": "retrieve", "synthesize": "synthesize"})
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_agent(
    question: str,
    provider: str | None = None,
    budget: BudgetConfig | None = None,
    always_use_agent: bool = False,
    force_offline_web: bool = False,
    doc_filter: str | None = None,
) -> ResearchResult:
    """Run the Agentic RAG Research Assistant end-to-end on a single question."""
    engine = LLMEngine(requested_provider=provider)
    compiled = build_agent_graph(engine)
    cfg = budget or BudgetConfig(
        max_steps=default_max_steps(),
        max_retries_per_subq=default_max_retries(),
        max_tokens=default_max_tokens(),
        max_cost_usd=default_max_cost_usd(),
    )
    t_start = time.perf_counter()
    final_state = compiled.invoke(
        {
            "question": question,
            "always_use_agent": always_use_agent,
            "budget": cfg,
            "force_offline_web": force_offline_web,
            "doc_filter": doc_filter,
            "all_evidence": [],
            "trace": [],
            "steps": 0,
            "retrieval_calls": 0,
            "total_retries": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "budget_stopped": False,
            "budget_stop_reason": "",
        },
        config={"recursion_limit": max(25, cfg.max_steps * 3)},
    )
    res: ResearchResult = final_state["result"]
    res.usage.latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return res
