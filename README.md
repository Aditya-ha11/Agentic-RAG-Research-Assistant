# Agentic RAG Research Assistant

A multi-source, self-correcting **Agentic RAG Research Assistant** built with LangGraph, ChromaDB, SQLite, and Tavily web search.

## What It Builds
A LangGraph-powered RAG agent that:
1. **Triages** simple vs. multi-hop questions (routing simple lookups to single-pass RAG to save cost).
2. **Decomposes** complex questions into structured Pydantic `SubQuestion` plans.
3. **Routes** each sub-question to the right tool:
   - `search_documents` — persistent **ChromaDB** vector store with section-aware Markdown/PDF chunking and hybrid lexical boost.
   - `search_web` — **Tavily** live web search (falls back to a clearly labeled local snapshot cache when `TAVILY_API_KEY` is unset).
   - `query_database` — read-only **SQLite** database (`products`, `quarterly_metrics`, `customers`, `incidents`) with strict `SELECT`-only validation, row limit, and timeout.
4. **Grades** retrieved evidence (`EvidenceGrade` Pydantic schema).
5. **Rewrites & retries** queries (and can switch tools) when evidence is weak.
6. **Synthesizes** one grounded answer with inline citations and self-check notes.
7. **Enforces budgets** (`max_steps`, `max_retries_per_subq`, `max_tokens`, `max_cost_usd`).
8. **Benchmarks** against a single-pass document-only RAG baseline across 12 test questions (single-hop, DB-only, web-only, and multi-hop).

## Project Layout
```
side_project/
├── app.py                   # Streamlit UI (Research Assistant, Eval Dashboard, Data Explorer)
├── main.py                  # CLI (`ask` and `eval` commands)
├── requirements.txt
├── .env.example
├── data/
│   ├── documents/           # Sample NovaCloud internal docs (architecture, policy, postmortem, roadmap)
│   ├── web_cache.json       # Offline web snapshot fallback (used only when Tavily key is unset)
│   └── eval_questions.json  # 12 benchmark questions (single-hop, DB, web, multi-hop)
├── src/
│   ├── config.py            # Paths, provider resolution, pricing table
│   ├── schemas.py           # Pydantic models for planning, grading, tracing, budgets
│   ├── db.py                # SQLite seeding + strict read-only query executor
│   ├── vector_store.py      # ChromaDB hybrid store + PDF/Markdown ingestion
│   ├── tools.py             # search_documents, search_web, query_database
│   ├── llm_engine.py        # OpenAI / Anthropic Claude / Offline Demo Mode engine
│   ├── agent.py             # LangGraph StateGraph workflow
│   ├── baseline.py          # Single-pass doc-only RAG baseline
│   └── eval.py              # Benchmark runner + Markdown/JSON report generator
└── tests/
    └── test_assistant.py
```

## Quick Start

```powershell
# From the project root directory
.\.venv\Scripts\Activate.ps1

# Optional: add API keys (works out of the box in Offline Demo Mode without keys!)
Copy-Item .env.example .env

# 1) Ask a multi-hop question & compare against single-pass baseline
python main.py ask "Which customers were likely impacted by INC-2026-041, what SLA credit percentage applies, and what is their combined credit exposure?" --compare

# 2) Run the 12-question evaluation benchmark
python main.py eval

# 3) Launch the interactive Streamlit UI
streamlit run app.py

# 4) Run automated tests
pytest -v
```

## Interview Talking Point
> *"For multi-hop questions the agent beat single-pass RAG, but it cost more, so I added step and cost limits and only use it when the question needs it."*
