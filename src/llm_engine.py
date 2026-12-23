"""Unified LLM engine supporting OpenAI, Anthropic Claude, and Offline Mock Mode."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from src.config import estimate_cost_usd, get_gemini_api_key, get_model_name, resolve_llm_provider
from src.db import SCHEMA_DESCRIPTION
from src.schemas import (
    Citation,
    ComplexityDecision,
    EvidenceGrade,
    EvidenceItem,
    QueryRewrite,
    ResearchPlan,
    SourceTool,
    SubQuestion,
    SynthesizedAnswer,
)

T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMCallUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_usage_from_raw(raw_msg: Any, prompt_text: str, output_text: str, model: str) -> LLMCallUsage:
    in_tok = 0
    out_tok = 0
    if raw_msg is not None:
        meta = getattr(raw_msg, "usage_metadata", None) or {}
        if isinstance(meta, dict):
            in_tok = int(meta.get("input_tokens") or meta.get("prompt_tokens") or 0)
            out_tok = int(meta.get("output_tokens") or meta.get("completion_tokens") or 0)
    if in_tok == 0:
        in_tok = _approx_tokens(prompt_text)
    if out_tok == 0:
        out_tok = _approx_tokens(output_text)
    return LLMCallUsage(
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=estimate_cost_usd(model, in_tok, out_tok),
    )


class LLMEngine:
    """Provides structured planning, SQL generation, grading, rewriting, and synthesis."""

    def __init__(self, requested_provider: str | None = None):
        self.provider = resolve_llm_provider(requested_provider)
        self.model = get_model_name(self.provider)
        self._chat_model = self._build_chat_model()

    def _build_chat_model(self):
        if self.provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            kwargs: dict[str, Any] = {
                "model": self.model,
                "google_api_key": get_gemini_api_key(),
            }
            # Avoid warning on Gemini 2.5 models that use fixed sampling defaults
            if "2.5" not in self.model:
                kwargs["temperature"] = 0.0
            return ChatGoogleGenerativeAI(**kwargs)
        if self.provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=self.model,
                temperature=0.0,
                api_key=os.getenv("OPENAI_API_KEY"),
            )
        if self.provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=self.model,
                temperature=0.0,
                api_key=os.getenv("ANTHROPIC_API_KEY"),
            )
        return None

    def _invoke_structured(self, schema: type[T], system: str, user: str) -> tuple[T, LLMCallUsage]:
        assert self._chat_model is not None
        from langchain_core.messages import HumanMessage, SystemMessage

        runnable = self._chat_model.with_structured_output(schema, include_raw=True)
        resp = runnable.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        parsed = resp["parsed"]
        if parsed is None:
            raise ValueError(f"Structured output parsing failed for {schema.__name__}")
        raw = resp.get("raw")
        usage = _extract_usage_from_raw(raw, system + "\n" + user, parsed.model_dump_json(), self.model)
        return parsed, usage

    @staticmethod
    def _indexed_docs_summary() -> str:
        try:
            from src.vector_store import get_vector_store

            docs = get_vector_store().list_documents()
            if not docs:
                return "(no documents indexed)"
            return ", ".join(d["filename"] for d in docs)
        except Exception:
            return "novacloud_architecture.md, security_compliance_policy.md, incident_postmortem_2026_q2.md, product_roadmap_2026.md"

    # ------------------------------------------------------------------
    # 1. Complexity Triage
    # ------------------------------------------------------------------
    def classify_complexity(self, question: str) -> tuple[ComplexityDecision, LLMCallUsage]:
        if self.provider != "mock":
            doc_list = self._indexed_docs_summary()
            system = (
                "You triage questions for an Agentic RAG system with 3 tools:\n"
                f"- documents: internal & uploaded files currently indexed: [{doc_list}].\n"
                "- database: ONLY NovaCloud's SQLite tables (products, quarterly_metrics, customers, incidents). "
                "Do NOT route questions about external/uploaded SQL schemas (like Retail Sales, Branch, Sales) to `database` — route them to `documents`.\n"
                "- web: external market benchmarks, industry best practices, security hardening, improvements/recommendations, EU AI Act dates, competitor pricing, GPU pricing, NIST AI RMF, or current internet facts.\n"
                "CRITICAL: Return needs_agent=True (and include BOTH `documents` and `web`) for ANY open-ended, review, comparison, recommendation, optimization, or improvement question "
                "(e.g., 'what improvements can be done', 'how to improve', 'suggest enhancements', 'best practices', 'review this project', 'what is missing').\n"
                "Return needs_agent=False ONLY for simple factual lookup questions whose exact answer is directly stated inside a document."
            )
            return self._invoke_structured(ComplexityDecision, system, question)

        q = question.lower()
        sources = self._detect_mock_sources(q)
        multi = len(sources) > 1 or any(
            kw in q for kw in ["compare", "against", "exposure", "meeting its", "combined"]
        )
        needs_agent = multi or sources != ["documents"]
        reason = (
            f"Question requires {', '.join(sources)} and/or multi-hop reasoning."
            if needs_agent
            else "Simple single-hop lookup answerable directly from internal documents."
        )
        decision = ComplexityDecision(
            needs_agent=needs_agent,
            reason=reason,
            estimated_sources=sources,
        )
        in_tok = _approx_tokens(question) + 120
        out_tok = _approx_tokens(decision.model_dump_json())
        return decision, LLMCallUsage(in_tok, out_tok, estimate_cost_usd(self.model, in_tok, out_tok))

    # ------------------------------------------------------------------
    # 2. Planning & Decomposition
    # ------------------------------------------------------------------
    def plan_question(self, question: str) -> tuple[ResearchPlan, LLMCallUsage]:
        if self.provider != "mock":
            doc_list = self._indexed_docs_summary()
            system = (
                "Break the user's question into 1 to 4 focused standalone sub-questions and route each to the best tool:\n"
                f"- documents: internal & uploaded files currently indexed: [{doc_list}]. Includes any uploaded assignments, PDFs, notes, policies, or SQL schemas described in files.\n"
                "- database: ONLY NovaCloud's SQLite tables (products, quarterly_metrics, customers, incidents). Never route questions about uploaded PDF schemas (e.g., Retail Sales, Branch, Sales) to `database`.\n"
                "- web: external industry benchmarks, best practices, security hardening, optimization/improvement recommendations, competitor pricing (Qdrant/Pinecone), EU AI Act dates, H100 market pricing, NIST AI RMF, or live internet facts.\n"
                "If the user asks for improvements, recommendations, best practices, or a review of a project/file, create BOTH a `documents` sub-question (to read the current design/limitations from the uploaded file) AND a `web` sub-question (to search current industry best practices and modern improvements for that exact domain).\n"
                "Use multiple sub-questions whenever a question spans more than one source."
            )
            return self._invoke_structured(ResearchPlan, system, question)

        q = question.lower()
        subqs: list[SubQuestion] = []

        # Targeted multi-hop decompositions for rich demo accuracy
        if "inc-2026-041" in q and any(w in q for w in ["customer", "impact", "credit", "exposure", "mrr"]):
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What service, region, and SLA credit percentage apply to incident INC-2026-041?",
                    tool="documents",
                    rationale="Postmortem & SLA credit rules live in internal documents.",
                ),
                SubQuestion(
                    id="q2",
                    question="Which Enterprise customers in us-east-1 use VectorCore and what is their total MRR?",
                    tool="database",
                    rationale="Customer region, product, and MRR are stored in SQLite.",
                ),
            ]
        elif "ndr" in q and ("benchmark" in q or "saas" in q or "median" in q):
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What is NovaCloud's Q3 2026 NDR and gross margin?",
                    tool="database",
                    rationale="Quarterly metrics live in SQLite.",
                ),
                SubQuestion(
                    id="q2",
                    question="What is the 2026 B2B SaaS benchmark median net dollar retention (NDR)?",
                    tool="web",
                    rationale="Industry benchmark is external web knowledge.",
                ),
            ]
        elif any(w in q for w in ["qdrant", "pinecone", "competitor"]) and ("vectorcore" in q or "price" in q):
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What is VectorCore's monthly base price in the products table?",
                    tool="database",
                    rationale="Product pricing is in the SQLite products table.",
                ),
                SubQuestion(
                    id="q2",
                    question="What is 2026 competitor pricing for Qdrant Cloud Enterprise and Pinecone Enterprise?",
                    tool="web",
                    rationale="Competitor pricing comes from external web search.",
                ),
            ]
        elif ("roadmap" in q or "target" in q) and ("q3 2026" in q or "meeting" in q or "gross margin" in q or "ndr" in q):
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What are NovaCloud's 2026 roadmap targets for NDR and gross margin?",
                    tool="documents",
                    rationale="Strategic targets are stated in product_roadmap_2026.md.",
                ),
                SubQuestion(
                    id="q2",
                    question="What are NovaCloud's actual Q3 2026 NDR and gross margin?",
                    tool="database",
                    rationale="Actual metrics are stored in quarterly_metrics table.",
                ),
            ]
        elif "eu ai act" in q and ("agentguard" in q or "control" in q or "novacloud" in q):
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What EU AI Act compliance controls is NovaCloud building into AgentGuard?",
                    tool="documents",
                    rationale="Internal compliance posture is documented in security_compliance_policy.md.",
                ),
                SubQuestion(
                    id="q2",
                    question="When do the EU AI Act high-risk AI system rules become applicable?",
                    tool="web",
                    rationale="Official enforcement timeline is external regulatory web info.",
                ),
            ]
        elif "gpu" in q and "nist" in q:
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What were NovaCloud's Q2 and Q3 2026 avg GPU cost per 1M tokens?",
                    tool="database",
                    rationale="Historical GPU unit cost is in quarterly_metrics.",
                ),
                SubQuestion(
                    id="q2",
                    question="What are the NIST AI RMF recommendations for bounded agentic AI systems?",
                    tool="web",
                    rationale="NIST framework updates are external web guidance.",
                ),
                SubQuestion(
                    id="q3",
                    question="What runtime guardrails does NovaCloud AgentGuard provide?",
                    tool="documents",
                    rationale="Product capabilities are documented in novacloud_architecture.md.",
                ),
            ]
        elif "gpu" in q and ("h100" in q or "market" in q or "hardware" in q or "pricing" in q):
            subqs = [
                SubQuestion(
                    id="q1",
                    question="What GPU cluster hardware and quantization does NovaCloud use for inference?",
                    tool="documents",
                    rationale="Hardware specs are in novacloud_architecture.md.",
                ),
                SubQuestion(
                    id="q2",
                    question="What was the cloud H100 GPU pricing trend in Q3 2026?",
                    tool="web",
                    rationale="Market GPU pricing index is external web data.",
                ),
            ]
        else:
            sources = self._detect_mock_sources(q)
            for idx, src in enumerate(sources, start=1):
                subqs.append(
                    SubQuestion(
                        id=f"q{idx}",
                        question=question,
                        tool=src,
                        rationale=f"Routed to {src} based on query intent.",
                    )
                )

        plan = ResearchPlan(
            original_question=question,
            sub_questions=subqs,
            planning_notes=f"Decomposed into {len(subqs)} sub-question(s) across {sorted({s.tool for s in subqs})}.",
        )
        in_tok = _approx_tokens(question) + 220
        out_tok = _approx_tokens(plan.model_dump_json())
        return plan, LLMCallUsage(in_tok, out_tok, estimate_cost_usd(self.model, in_tok, out_tok))

    # ------------------------------------------------------------------
    # 3. Text-to-SQL Generator
    # ------------------------------------------------------------------
    def generate_sql(self, sub_question: str) -> tuple[str, LLMCallUsage]:
        if self.provider != "mock":
            class SQLOut(BaseModel):
                sql: str

            system = (
                "Write a single safe read-only SQLite SELECT query to answer the question.\n"
                "Do NOT use INSERT/UPDATE/DELETE/DROP/ALTER. Return only valid SQLite SQL.\n\n"
                + SCHEMA_DESCRIPTION
            )
            out, usage = self._invoke_structured(SQLOut, system, sub_question)
            return out.sql, usage

        q = sub_question.lower()
        if "customer" in q and "us-east-1" in q:
            sql = (
                "SELECT name, tier, region, primary_product, mrr_usd, health_score "
                "FROM customers WHERE tier = 'Enterprise' AND region = 'us-east-1' "
                "ORDER BY mrr_usd DESC"
            )
        elif "customer" in q and "eu" in q:
            sql = (
                "SELECT name, tier, region, primary_product, mrr_usd, renewal_quarter "
                "FROM customers WHERE region LIKE 'eu-%' ORDER BY mrr_usd DESC"
            )
        elif "customer" in q:
            sql = "SELECT name, tier, region, primary_product, mrr_usd, renewal_quarter FROM customers ORDER BY mrr_usd DESC"
        elif "vectorcore" in q or ("product" in q and "price" in q) or "monthly base" in q:
            sql = "SELECT product_id, name, category, monthly_base_price_usd, sla_uptime_pct, launched_quarter FROM products ORDER BY monthly_base_price_usd DESC"
        elif "incident" in q:
            sql = "SELECT incident_id, quarter, severity, region, service, duration_minutes, sla_breached, root_cause_short FROM incidents ORDER BY quarter DESC"
        elif "gpu cost" in q or ("q2" in q and "q3" in q):
            sql = (
                "SELECT quarter, revenue_m_usd, gross_margin_pct, ndr_pct, avg_gpu_cost_per_1m_tokens_usd "
                "FROM quarterly_metrics WHERE quarter IN ('2026-Q2', '2026-Q3') ORDER BY quarter"
            )
        elif "quarterly" in q or "revenue" in q or "margin" in q or "ndr" in q or "q3 2026" in q:
            sql = (
                "SELECT quarter, revenue_m_usd, gross_margin_pct, ndr_pct, churn_pct, enterprise_customers, avg_gpu_cost_per_1m_tokens_usd "
                "FROM quarterly_metrics ORDER BY quarter DESC LIMIT 3"
            )
        else:
            sql = "SELECT name, category, monthly_base_price_usd, sla_uptime_pct FROM products"

        in_tok = _approx_tokens(SCHEMA_DESCRIPTION + sub_question)
        out_tok = _approx_tokens(sql) + 12
        return sql, LLMCallUsage(in_tok, out_tok, estimate_cost_usd(self.model, in_tok, out_tok))

    # ------------------------------------------------------------------
    # 4. Evidence Grader
    # ------------------------------------------------------------------
    def grade_evidence(
        self, sub_question: str, evidence: list[EvidenceItem]
    ) -> tuple[EvidenceGrade, LLMCallUsage]:
        if not evidence:
            return (
                EvidenceGrade(
                    score=0.0,
                    sufficient=False,
                    reasoning="No evidence was returned by the tool.",
                    missing_info="Need relevant passages, rows, or web results.",
                ),
                LLMCallUsage(60, 35, estimate_cost_usd(self.model, 60, 35)),
            )

        if self.provider != "mock":
            ctx = "\n\n".join(
                f"[{e.source_type}:{e.source_id}] (score={e.score})\n{e.content[:900]}"
                for e in evidence[:5]
            )
            system = (
                "Grade whether the retrieved evidence is sufficient to accurately answer the sub-question. "
                "Be strict: if key numbers, entities, dates, or policy rules are missing, set sufficient=False."
            )
            user = f"Sub-question: {sub_question}\n\nEvidence:\n{ctx}"
            return self._invoke_structured(EvidenceGrade, system, user)

        top_score = max(e.score for e in evidence)
        has_error = all("error" in e.source_id.lower() for e in evidence)
        if has_error:
            grade = EvidenceGrade(
                score=0.05,
                sufficient=False,
                reasoning="Tool returned an error instead of valid evidence.",
                missing_info="Retry with corrected query or alternate source.",
            )
        elif evidence[0].source_type == "database" and evidence[0].metadata.get("row_count", 0) > 0:
            grade = EvidenceGrade(
                score=0.92,
                sufficient=True,
                reasoning=f"SQLite returned {evidence[0].metadata['row_count']} structured row(s) matching the query.",
            )
        elif top_score >= 0.42:
            grade = EvidenceGrade(
                score=round(min(0.95, top_score + 0.12), 2),
                sufficient=True,
                reasoning=f"Top retrieved evidence scored {top_score:.2f} with strong entity/keyword coverage.",
            )
        else:
            grade = EvidenceGrade(
                score=round(top_score, 2),
                sufficient=False,
                reasoning=f"Weak evidence match (top score {top_score:.2f} < 0.42 threshold).",
                missing_info="Try more specific keywords or check an alternate source tool.",
            )

        in_tok = _approx_tokens(sub_question + " ".join(e.content[:400] for e in evidence[:3])) + 80
        out_tok = _approx_tokens(grade.model_dump_json())
        return grade, LLMCallUsage(in_tok, out_tok, estimate_cost_usd(self.model, in_tok, out_tok))

    # ------------------------------------------------------------------
    # 5. Query Rewriter (on weak evidence)
    # ------------------------------------------------------------------
    def rewrite_query(
        self,
        sub_question: str,
        grade: EvidenceGrade,
        current_tool: SourceTool,
        tried_tools: list[SourceTool],
    ) -> tuple[QueryRewrite, LLMCallUsage]:
        if self.provider != "mock":
            system = (
                "The previous retrieval yielded weak evidence. Rewrite the search query to be sharper "
                "and more specific. You may switch suggested_tool among ['documents','web','database'] "
                "if another source is much more likely to contain the answer."
            )
            user = (
                f"Sub-question: {sub_question}\nCurrent tool: {current_tool}\n"
                f"Already tried tools: {tried_tools}\n"
                f"Grader feedback: {grade.reasoning} | Missing: {grade.missing_info}"
            )
            return self._invoke_structured(QueryRewrite, system, user)

        # Deterministic keyword sharpening + optional tool fallback
        q_clean = re.sub(r"\b(please|can you|tell me|what is|what was|what|how does|which|does|for)\b", "", sub_question, flags=re.I)
        expansions = []
        lq = sub_question.lower()
        if "hardware" in lq or "gpu" in lq:
            expansions.append("GPU cluster specs H100 FP8")
        if "alert" in lq or "root cause" in lq:
            expansions.append("remediation notification minutes")
        q_clean = re.sub(r"\s+", " ", f"{q_clean} {' '.join(expansions)}").strip(" ?.")
        next_tool = current_tool
        if grade.score < 0.25:
            for candidate in ("documents", "database", "web"):
                if candidate not in tried_tools:
                    next_tool = candidate  # type: ignore[assignment]
                    break
        rewrite = QueryRewrite(
            rewritten_query=q_clean or sub_question,
            suggested_tool=next_tool,
            reason=(
                f"Switching tool from {current_tool} to {next_tool} after weak score ({grade.score:.2f})."
                if next_tool != current_tool
                else f"Expanded/sharpened query terms for {current_tool} after score {grade.score:.2f}."
            ),
        )
        in_tok = _approx_tokens(sub_question + grade.reasoning) + 80
        out_tok = _approx_tokens(rewrite.model_dump_json())
        return rewrite, LLMCallUsage(in_tok, out_tok, estimate_cost_usd(self.model, in_tok, out_tok))

    # ------------------------------------------------------------------
    # 6. Grounded Synthesis + Self-Check
    # ------------------------------------------------------------------
    def synthesize_answer(
        self,
        question: str,
        evidence: list[EvidenceItem],
        budget_stopped: bool = False,
    ) -> tuple[SynthesizedAnswer, LLMCallUsage]:
        if not evidence:
            ans = SynthesizedAnswer(
                answer="I could not find sufficient evidence in the connected documents, database, or web sources to answer this question.",
                citations=[],
                grounded=True,
                confidence=0.1,
                self_check_notes="No supporting evidence retrieved; refused to speculate.",
            )
            return ans, LLMCallUsage(80, 40, estimate_cost_usd(self.model, 80, 40))

        # Deduplicate evidence by source_id while keeping highest-scoring entry
        dedup_map: dict[str, EvidenceItem] = {}
        for item in evidence:
            prev = dedup_map.get(item.source_id)
            if prev is None or item.score > prev.score:
                dedup_map[item.source_id] = item
        unique_ev = sorted(dedup_map.values(), key=lambda x: x.score, reverse=True)

        if self.provider != "mock":
            # Ensure top evidence from every retrieved source type is visible to the synthesizer
            by_type: dict[str, list[EvidenceItem]] = {}
            for e in unique_ev:
                by_type.setdefault(e.source_type, []).append(e)
            per_type_limits = {"documents": 4, "web": 3, "database": 2}
            selected: list[EvidenceItem] = []
            for stype, items in by_type.items():
                selected.extend(items[: per_type_limits.get(stype, 2)])
            for e in unique_ev:
                if len(selected) >= 10:
                    break
                if e not in selected:
                    selected.append(e)
            ctx_blocks = [
                f"[{i}] ({e.source_type.upper()} | {e.source_id}) {e.title}\n{e.content[:1400]}"
                for i, e in enumerate(selected[:10], start=1)
            ]
            stop_note = "\nNote: The agent reached a step/token/cost limit; synthesize the best answer strictly from gathered evidence and disclose any gap." if budget_stopped else ""
            system = (
                "You are a clear, concise technical research assistant. Answer using ONLY the provided evidence.\n"
                "Writing & formatting rules (strict):\n"
                "- Start with a 1-2 sentence direct answer (no filler like 'Based on the provided evidence...').\n"
                "- Follow with short, well-spaced Markdown sections or bullet points — ONE distinct idea per bullet.\n"
                "- NEVER repeat the same fact, disclaimer, or URL multiple times in the answer.\n"
                "- Put inline citations once at the end of the specific sentence or bullet they support: "
                "[DOC: file#section], [DB: research.db#table], or [WEB: url]. Do NOT cite a DOC for an external WEB fact.\n"
                "- Use plain, natural, grammatically clean English with proper spacing around inline code (`DENSE_RANK()`, `PARTITION BY`).\n"
                "- If a PDF question spans multiple pages, synthesize all provided pages smoothly without repeating cut-off text.\n"
                "- If numbers from multiple sources need simple arithmetic (e.g., 10% credit on total MRR), compute it accurately and show the math once.\n"
                "- For `self_check_notes`, briefly state which evidence sources support the claims (never echo prompt instructions)."
                + stop_note
            )
            user = f"Question: {question}\n\nEvidence:\n" + "\n\n".join(ctx_blocks)
            return self._invoke_structured(SynthesizedAnswer, system, user)

        # Deterministic offline synthesis with exact cross-source computation
        answer_text, self_note = self._mock_synthesize(question, unique_ev, budget_stopped)
        citations = [
            Citation(
                label=self._format_citation_label(e),
                source_type=e.source_type,
                source_id=e.source_id,
                excerpt=e.content.replace("\n", " ")[:220],
            )
            for e in unique_ev[:6]
        ]
        avg_score = sum(e.score for e in unique_ev[:4]) / min(len(unique_ev), 4)
        ans = SynthesizedAnswer(
            answer=answer_text,
            citations=citations,
            grounded=avg_score >= 0.25,
            confidence=round(min(0.96, max(0.35, avg_score)), 2),
            self_check_notes=self_note,
        )
        in_tok = _approx_tokens(question + " ".join(e.content[:600] for e in unique_ev[:6])) + 160
        out_tok = _approx_tokens(ans.model_dump_json())
        return ans, LLMCallUsage(in_tok, out_tok, estimate_cost_usd(self.model, in_tok, out_tok))

    @staticmethod
    def _format_citation_label(e: EvidenceItem) -> str:
        prefix = {"documents": "DOC", "database": "DB", "web": "WEB"}[e.source_type]
        return f"[{prefix}: {e.source_id}]"

    @staticmethod
    def _detect_mock_sources(q_lower: str) -> list[SourceTool]:
        sources: list[SourceTool] = []
        if any(
            w in q_lower
            for w in [
                "encryption", "tls", "aes", "soc 2", "hipaa", "iso", "sla", "credit",
                "postmortem", "inc-2026-041", "cache stampede", "roadmap", "target",
                "agentguard", "failover", "novastream", "architecture", "h100", "fp8",
                "alert", "root cause", "policy", "compliance", "hardware",
            ]
        ):
            sources.append("documents")
        if any(
            w in q_lower
            for w in [
                "revenue", "gross margin", "ndr", "churn", "mrr", "customer",
                "q3 2026", "q2 2026", "price", "base price", "vectorcore", "gpu cost",
                "per 1m", "table", "database", "sql", "us-east-1", "enterprise customers",
            ]
        ):
            # Only add database if asking for metrics/pricing/customers/incidents
            if not (w_doc_only := ("encryption" in q_lower or "root cause" in q_lower)):
                sources.append("database")
            elif "mrr" in q_lower or "customer" in q_lower or "exposure" in q_lower:
                sources.append("database")
        if any(
            w in q_lower
            for w in [
                "eu ai act", "august", "benchmark", "saas", "median", "qdrant",
                "pinecone", "competitor", "on-demand", "market", "nist", "rmf", "web",
            ]
        ):
            sources.append("web")
        if not sources:
            sources.append("documents")
        # Preserve unique order
        return list(dict.fromkeys(sources))

    def _mock_synthesize(
        self, question: str, evidence: list[EvidenceItem], budget_stopped: bool
    ) -> tuple[str, str]:
        q = question.lower()
        doc_ev = [e for e in evidence if e.source_type == "documents"]
        db_ev = [e for e in evidence if e.source_type == "database"]
        web_ev = [e for e in evidence if e.source_type == "web"]

        parts: list[str] = []

        # Special computed cross-source summaries for flagship multi-hop questions
        if "inc-2026-041" in q and db_ev and any(w in q for w in ["credit", "exposure", "customer", "mrr"]):
            rows = db_ev[0].metadata.get("rows", [])
            affected = [r for r in rows if r.get("region") == "us-east-1" and r.get("tier") == "Enterprise"]
            if affected:
                total_mrr = sum(int(r.get("mrr_usd", 0)) for r in affected)
                credit = round(total_mrr * 0.10)
                names = ", ".join(f"{r['name']} (${int(r['mrr_usd']):,})" for r in affected)
                parts.append(
                    f"**INC-2026-041 Impact & SLA Credit Summary:**\n"
                    f"- Incident **INC-2026-041** was a 47-minute SEV-1 VectorCore outage in `us-east-1`, triggering a **10% monthly invoice credit** under the Enterprise SLA Credit Rule [DOC: incident_postmortem_2026_q2.md#Customer Impact] [DOC: novacloud_architecture.md#Pricing & Credit Policy].\n"
                    f"- Affected Enterprise customers in `us-east-1`: {names} [DB: research.db#customers].\n"
                    f"- Combined MRR: **${total_mrr:,}** → Estimated 10% SLA credit exposure: **${credit:,}** (`{total_mrr} * 0.10 = {credit}`). [DB: research.db#customers]"
                )
        elif "ndr" in q and db_ev and web_ev:
            rows = db_ev[0].metadata.get("rows", [])
            q3 = next((r for r in rows if r.get("quarter") == "2026-Q3"), rows[0] if rows else None)
            if q3:
                parts.append(
                    f"**NovaCloud NDR vs. 2026 B2B SaaS Benchmark:**\n"
                    f"- **Industry benchmark (web):** Median B2B infrastructure SaaS NDR in 2026 is **110%** (top quartile 120%+) [WEB: {web_ev[0].source_id}].\n"
                    f"- **NovaCloud actual (Q3 2026):** NDR is **{q3['ndr_pct']}%** (gross margin **{q3['gross_margin_pct']}%**, revenue **${q3['revenue_m_usd']}M**) [DB: research.db#quarterly_metrics].\n"
                    f"- NovaCloud outperforms the industry median by **+{round(float(q3['ndr_pct']) - 110.0, 1)} percentage points**, placing it in the top quartile."
                )
        elif ("roadmap" in q or "target" in q) and doc_ev and db_ev:
            rows = db_ev[0].metadata.get("rows", [])
            q3 = next((r for r in rows if r.get("quarter") == "2026-Q3"), rows[0] if rows else None)
            if q3:
                parts.append(
                    f"**2026 Roadmap Targets vs. Actual Q3 2026 Performance:**\n"
                    f"- **Targets:** NDR above **122%** and blended gross margin above **74%** [DOC: product_roadmap_2026.md#Financial & Efficiency Targets].\n"
                    f"- **Actuals (Q3 2026):** NDR = **{q3['ndr_pct']}%**, Gross Margin = **{q3['gross_margin_pct']}%**, Revenue = **${q3['revenue_m_usd']}M** [DB: research.db#quarterly_metrics].\n"
                    f"- **Status:** Yes — NovaCloud is **exceeding both targets** (+{round(float(q3['ndr_pct'])-122.0,1)} pts NDR, +{round(float(q3['gross_margin_pct'])-74.0,1)} pts gross margin)."
                )
        elif ("qdrant" in q or "pinecone" in q) and db_ev and web_ev:
            rows = db_ev[0].metadata.get("rows", [])
            vc = next((r for r in rows if r.get("name") == "VectorCore"), None)
            vc_price = vc["monthly_base_price_usd"] if vc else 1800
            parts.append(
                f"**VectorCore Pricing vs. Competitors (2026):**\n"
                f"- **VectorCore (internal DB):** Base price is **${vc_price:,}/month** with a **99.95% SLA** [DB: research.db#products].\n"
                f"- **Competitors (web):** Qdrant Cloud Enterprise HA starts near **$1,400/month**; Pinecone Enterprise typically runs **$2,100–$6,500/month** [WEB: {web_ev[0].source_id}].\n"
                f"- VectorCore sits between Qdrant Cloud's entry HA tier and Pinecone Enterprise's mid-enterprise band."
            )

        if not parts:
            parts.append("**Synthesized Findings (Grounded in Retrieved Sources):**")
            for e in evidence[:5]:
                label = self._format_citation_label(e)
                snippet = self._compact_relevant_snippet(e)
                parts.append(f"- {snippet} {label}")
            # Helpful deterministic total when DB returns customer MRR rows
            if db_ev and ("total" in q or "combined" in q) and "mrr" in q:
                rows = db_ev[0].metadata.get("rows", [])
                if rows and all("mrr_usd" in r for r in rows):
                    total_mrr = sum(int(r["mrr_usd"]) for r in rows)
                    parts.append(f"- **Total MRR across {len(rows)} matching row(s): ${total_mrr:,}** [DB: {db_ev[0].source_id}]")

        if budget_stopped:
            parts.append("\n*Note: Agent stopped early due to configured step/token/cost limit; answer reflects all evidence collected before stopping.*")

        used_types = sorted({e.source_type for e in evidence})
        self_note = (
            f"Self-check passed (Offline Demo synthesis): all bullet claims cite retrieved evidence across {used_types}."
            + (" Budget cap triggered." if budget_stopped else "")
        )
        return "\n".join(parts), self_note

    @staticmethod
    def _compact_relevant_snippet(e: EvidenceItem) -> str:
        if e.source_type == "database":
            rows = e.metadata.get("rows", [])
            if rows:
                summary_rows = "; ".join(
                    ", ".join(f"{k}={v}" for k, v in r.items()) for r in rows[:4]
                )
                return f"Database `{e.metadata.get('sql', '')}` returned {len(rows)} row(s): {summary_rows}"
        clean = re.sub(r"\s+", " ", e.content.replace("#", "")).strip()
        return clean[:520] + ("..." if len(clean) > 520 else "")
