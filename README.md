# Agentic RAG Research Assistant

A multi-source, self-correcting **Agentic Retrieval-Augmented Generation (RAG)** system built with **LangGraph**, **ChromaDB**, **SQLite**, and **Tavily Web Search**.

Instead of running a single vector lookup for every query, the agent **triages complexity**, **plans sub-questions**, **routes each step to the right source** (documents, SQL database, or live web), **grades evidence quality**, **rewrites weak queries**, **enforces hard step/token/cost budgets**, and **benchmarks itself against a single-pass RAG baseline**.

---

## Why This Matters

Standard single-pass RAG breaks on:
- **Multi-hop questions** that require combining facts across multiple sources (e.g., an internal policy doc + a SQL table + a live web benchmark).
- **Structured numeric queries** (aggregations, filtering, rankings) that vector search cannot compute reliably.
- **Open-ended review or improvement questions** where the answer requires comparing an uploaded document against current industry best practices on the web.
- **Poor initial retrieval** where a single failed search leads to hallucinations or refusals.

At the same time, running a full agent loop on simple factual lookups wastes tokens and latency. This project solves both sides with a **complexity triage router** and **strict per-question budget caps**.

---

## Architecture

```mermaid
flowchart TD
    Q["User Question"] --> T["1. Triage Router<br/>(Simple vs. Multi-Hop / Review)"]
    T -->|"Simple factual doc lookup"| SP["Single-Pass Retrieve<br/>(ChromaDB)"]
    SP --> SYN["6. Synthesize & Self-Check<br/>(Inline Citations)"]

    T -->|"Multi-hop / DB / Web / Review"| P["2. Planner<br/>(Structured Pydantic Sub-Questions)"]
    P --> R["3. Tool Router & Executor"]
    R --> DOC["search_documents<br/>(ChromaDB Hybrid)"]
    R --> DB["query_database<br/>(Read-Only SQLite)"]
    R --> WEB["search_web<br/>(Tavily Live / Offline Cache)"]
    DOC --> G["4. Evidence Grader<br/>(EvidenceGrade Schema)"]
    DB --> G
    WEB --> G
    G -->|"Weak evidence & retries left"| RW["5. Query Rewriter<br/>(Sharpen Query / Switch Tool)"]
    RW --> R
    G -->|"Next sub-question"| R
    G -->|"Complete or budget cap hit"| SYN
    SYN --> OUT["Grounded Answer + Citations +<br/>Step Trace + Budget Gauges"]
```

---

## Key Features

- **Complexity Triage Routing:** Routes simple document lookups to a fast single-pass path while triggering full multi-step planning for multi-hop, database, web, and open-ended review/improvement questions.
- **3 Specialized Research Tools:**
  - `search_documents` — Persistent **ChromaDB** vector store with section-aware Markdown chunking, smart numbered-item PDF splitting, hybrid vector + lexical scoring, and optional **single-document focus filtering**.
  - `query_database` — Read-only **SQLite** database (`products`, `quarterly_metrics`, `customers`, `incidents`) with strict `SELECT`/`WITH`-only validation, keyword blocking, `mode=ro` URI enforcement, row limits, and timeouts.
  - `search_web` — Real-time **Tavily** web search with a clearly labeled offline snapshot fallback (`data/web_cache.json`) when no Tavily key is configured.
- **Self-Grading & Retry Loop:** Grades every retrieval using a structured Pydantic `EvidenceGrade` model and rewrites weak queries (optionally switching tools) before synthesizing.
- **Hard Budget & Safety Limits:** Configurable caps for `max_steps`, `max_retries_per_subq`, `max_tokens`, and `max_cost_usd` enforced before every graph step.
- **Flexible Provider Support:**
  - **Google Gemini (`gemini-2.5-flash`)** — free-tier friendly default when `GEMINI_API_KEY` is set.
  - **OpenAI (`gpt-4o-mini`)** — supported via `OPENAI_API_KEY` (with automatic local ChromaDB embedding fallback if quota is exceeded).
  - **Anthropic Claude (`claude-sonnet-4-20250514`)** — supported via `ANTHROPIC_API_KEY`.
  - **Offline Demo Mode (`mock`)** — works out of the box with zero API keys to test the full LangGraph workflow locally.
- **Document Management & Dynamic Prompts:** Upload `.pdf`, `.md`, or `.txt` files directly inside the **Data Explorer** tab, delete old files with one click, lock searches to a single document, and get **dynamic quick-try prompts** tailored to your selected file.
- **Polished Streamlit UI:** Dark-navy control panel, side-by-side **Agentic RAG vs. Single-Pass Baseline** comparison, compact clickable web citations, airy reading layout, step-by-step **Execution Trace** timeline, **Budget Usage** gauges, **Altair** benchmark charts, and a **Safe Read-Only SQL Playground**.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | Python, LangGraph, LangChain Core |
| Structured Outputs | Pydantic v2 |
| LLM Providers | Google Gemini (`langchain-google-genai`), OpenAI, Anthropic Claude, Offline Mock |
| Vector Database | ChromaDB (persistent local store + hybrid lexical boost) |
| Relational Database | SQLite (read-only validated Text-to-SQL) |
| Web Search | Tavily API (`tavily-python`) + offline snapshot fallback |
| Document Parsing | `pypdf` + section/question-aware chunking |
| UI & Visualization | Streamlit, Altair, Pandas |
| Testing | Pytest |

---

## Quick Start

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/<your-username>/Agentic-RAG-Research-Assistant.git
cd Agentic-RAG-Research-Assistant

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Keys *(Optional — Works Offline Without Keys)*

```bash
cp .env.example .env
```

Edit `.env` locally (it is `.gitignore`d and never committed):

```env
LLM_PROVIDER=auto

# Recommended free-tier LLM (https://aistudio.google.com/apikey)
GEMINI_API_KEY=your_gemini_key_here
GEMINI_MODEL=gemini-2.5-flash

# Optional live web search (https://tavily.com)
TAVILY_API_KEY=your_tavily_key_here

# Optional alternative providers
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

> **Note:** Leaving keys blank runs the full pipeline in **Offline Demo Mode** using local embeddings, the SQLite database, and the local web snapshot cache.

### 3. Launch the Web App

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Usage Examples

### Streamlit Web App Tabs
1. **Research Assistant** — Select a document focus (or search all files), click a tailored quick-try prompt or enter any question, compare **Agentic RAG vs. Single-Pass Baseline** side by side, and inspect the **Execution Trace**, **Decomposition Plan**, **Citations**, and **Budget Usage**.
2. **Evaluation Dashboard** — Inspect or re-run the 12-question benchmark with grouped Altair charts for accuracy by category, cost multiplier, latency, and per-question results.
3. **Data Explorer** — Upload/index `.pdf`, `.md`, or `.txt` files, delete indexed files, inspect SQLite tables, and test read-only guardrails in the **SQL Playground**.
4. **Documentation** — View the full architecture and deep-dive guide (`PROJECT_GUIDE.md`) inside the app.

### CLI

```bash
# Ask a multi-hop question and compare against single-pass baseline
python main.py ask "Which customers were likely impacted by INC-2026-041, what SLA credit percentage applies, and what is their combined credit exposure?" --compare

# Use a specific provider and custom step limit
python main.py ask "What encryption standards does NovaCloud use in transit and at rest?" --provider gemini --max-steps 12

# Run the 12-question evaluation benchmark
python main.py eval

# Run automated tests
pytest -v
```

---

## Benchmark: Agentic RAG vs. Single-Pass Baseline

Results from `data/eval_questions.json` (12 questions across single-hop doc, DB-only, web-only, and multi-hop categories) in Offline Demo Mode:

| Metric | Single-Pass Baseline | Agentic RAG |
|---|---:|---:|
| **Overall Avg Accuracy** | 37.8% | **100.0%** |
| **Multi-Hop Avg Accuracy** | 36.2% | **100.0%** |
| **Multi-Hop Pass Rate (>=75%)** | 0.0% | **100.0%** |
| **Source Coverage** | 36.1% | **100.0%** |
| Avg Steps / Question | 2.00 | 6.42 |
| Avg Retries / Question | 0.00 | 0.17 |
| Total Cost (12 Questions) | $0.006622 | $0.009047 (1.37x) |
| Avg Latency | 33.8 ms | 61.4 ms (p95: 101.7 ms) |

> **Key Takeaway:** Simple document lookups automatically take the cheap `single_pass_routed` path (`3.0` steps, `1.09x` cost), while multi-hop queries use the full planning and retry loop to jump from **36.2% → 100.0%** accuracy at **1.65x** baseline cost.  
> *Note: Offline Demo Mode uses simulated token rates for reproducible testing; supply live API keys in `.env` for live model benchmarks.*

---

## Project Structure

```text
Agentic-RAG-Research-Assistant/
├── app.py                   # Streamlit web UI
├── main.py                  # CLI entrypoint (`ask` and `eval`)
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template (no real keys)
├── .gitignore               # Excludes .env, venv, DB caches, and uploaded PDFs
├── PROJECT_GUIDE.md         # In-depth architecture & walkthrough guide
├── data/
│   ├── documents/           # Sample markdown knowledge base (+ local uploads)
│   ├── web_cache.json       # Offline web snapshot fallback
│   └── eval_questions.json  # 12 benchmark questions
├── src/
│   ├── config.py            # Provider resolution, model defaults, pricing table
│   ├── schemas.py           # Pydantic models (plans, grades, traces, budgets)
│   ├── db.py                # SQLite schema seeding + strict read-only validator
│   ├── vector_store.py      # ChromaDB store + smart chunking + hybrid rerank
│   ├── tools.py             # search_documents, search_web, query_database
│   ├── llm_engine.py        # Gemini / OpenAI / Anthropic / Mock engine
│   ├── agent.py             # LangGraph StateGraph workflow
│   ├── baseline.py          # Single-pass document-only RAG baseline
│   └── eval.py              # Benchmark runner & report generator
└── tests/
    └── test_assistant.py    # Automated unit & end-to-end tests
```

---

## Security Notes

- **No secrets committed:** `.env`, local ChromaDB/SQLite runtime files, and user-uploaded PDFs (`data/documents/*.pdf`) are excluded via `.gitignore`.
- **SQL defense-in-depth:** Blocks non-`SELECT`/`WITH` statements, DDL/DML keywords, SQL comments, and stacked queries; opens SQLite in read-only URI mode (`mode=ro`) with a 25-row cap and 3-second timeout.
- **Bounded autonomy:** Hard limits on steps, retries, tokens, and spend prevent runaway loops.

---

## Interview Talking Point

> *"On multi-hop questions the agent beat single-pass RAG (**100% vs. 36.2%** on my 12-question suite), but it costs more and adds latency — so I added a triage router for simple questions, read-only SQL guardrails, evidence grading with query rewriting, and strict step and cost limits."*
