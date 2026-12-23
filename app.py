"""Streamlit UI/UX for the Agentic RAG Research Assistant."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import altair as alt
import pandas as pd
import streamlit as st

from src.agent import run_agent
from src.baseline import run_baseline
from src.config import BASE_DIR, EVAL_RESULTS_PATH, has_tavily, resolve_llm_provider
from src.db import get_table_preview, init_db, run_readonly_query
from src.eval import run_evaluation
from src.schemas import BudgetConfig
from src.vector_store import get_vector_store

st.set_page_config(
    page_title="Agentic RAG Research Assistant",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Typography, Alignment & Smooth Micro-Transition Design System
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        --navy-950: #0b1630;
        --navy-900: #11224a;
        --brand-600: #2563eb;
        --brand-700: #1d4ed8;
        --slate-900: #0f172a;
        --slate-700: #334155;
        --slate-500: #64748b;
        --border: #e2e8f0;
        --surface: #ffffff;
        --surface-muted: #f8fafc;
        --ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    /* Unified font rendering & alignment across Streamlit */
    html, body, .stApp, [class*="css"] {
        font-family: var(--font-sans);
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }
    h1, h2, h3, h4, h5, h6, p, label, button, input, textarea, li, div, span {
        font-family: var(--font-sans);
    }
    code, pre, .mono {
        font-family: var(--font-mono) !important;
        font-size: 0.85em;
    }
    /* Keep Streamlit's Material icons crisp */
    span[data-testid="stIconMaterial"], .material-symbols-rounded, .material-symbols-outlined {
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    /* Smooth sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--navy-950) 0%, var(--navy-900) 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] .stCaption {
        color: #e2e8f0 !important;
        line-height: 1.5;
    }
    section[data-testid="stSidebar"] code {
        background: rgba(255, 255, 255, 0.12) !important;
        color: #bfdbfe !important;
        padding: 0.1rem 0.38rem !important;
        border-radius: 5px !important;
        font-size: 0.78rem !important;
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.08) !important;
        border-color: rgba(255, 255, 255, 0.18) !important;
        color: #f8fafc !important;
        border-radius: 10px !important;
        transition: border-color 0.18s var(--ease), background-color 0.18s var(--ease);
    }
    section[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {
        border-color: rgba(147, 197, 253, 0.55) !important;
        background-color: rgba(255, 255, 255, 0.12) !important;
    }
    section[data-testid="stSidebar"] input {
        background-color: rgba(255, 255, 255, 0.08) !important;
        color: #f8fafc !important;
        border-color: rgba(255, 255, 255, 0.18) !important;
        font-family: var(--font-mono) !important;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.12) !important;
        margin: 0.9rem 0 !important;
    }

    .sidebar-stat {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.4rem 0;
        font-size: 0.84rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    }
    .sidebar-stat:last-child { border-bottom: none; }
    .sidebar-stat-label { color: #cbd5e1; font-weight: 500; }
    .sidebar-stat-val {
        font-family: var(--font-mono);
        font-size: 0.76rem;
        font-weight: 600;
        color: #e0f2fe;
        background: rgba(59, 130, 246, 0.2);
        border: 1px solid rgba(147, 197, 253, 0.25);
        padding: 0.16rem 0.5rem;
        border-radius: 6px;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0b1736 0%, #142a63 55%, #1d4ed8 100%);
        border-radius: 18px;
        padding: 1.85rem 2.1rem;
        color: #ffffff;
        box-shadow: 0 12px 28px rgba(11, 23, 54, 0.16);
        margin-bottom: 1.35rem;
        animation: fadeSlideUp 0.4s var(--ease) both;
    }
    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #93c5fd;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.15;
        margin: 0 0 0.5rem 0;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #dbeafe;
        margin: 0 0 1.1rem 0;
        max-width: 780px;
        line-height: 1.55;
        font-weight: 400;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.5rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.76rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        background: rgba(255, 255, 255, 0.13);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #f8fafc;
        transition: background 0.18s var(--ease), transform 0.18s var(--ease);
    }
    .status-pill:hover {
        background: rgba(255, 255, 255, 0.2);
        transform: translateY(-1px);
    }
    .status-pill.live {
        background: rgba(16, 185, 129, 0.22);
        border-color: rgba(52, 211, 153, 0.45);
        color: #d1fae5;
    }
    .status-pill.demo {
        background: rgba(251, 191, 36, 0.18);
        border-color: rgba(252, 211, 77, 0.42);
        color: #fef3c7;
    }

    /* Section labels */
    .section-eyebrow {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--slate-500);
        margin: 0.2rem 0 0.55rem 0;
    }

    /* KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 0.85rem;
        margin: 0.85rem 0 1.25rem 0;
        animation: fadeSlideUp 0.35s var(--ease) both;
    }
    @media (max-width: 960px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-top: 3px solid var(--brand-600);
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: 92px;
        transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease), border-color 0.2s var(--ease);
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08);
    }
    .kpi-card.emerald { border-top-color: #10b981; }
    .kpi-card.amber { border-top-color: #f59e0b; }
    .kpi-card.violet { border-top-color: #7c3aed; }
    .kpi-card.slate { border-top-color: #475569; }
    .kpi-label {
        font-size: 0.71rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--slate-500);
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--slate-900);
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta {
        font-size: 0.75rem;
        font-weight: 600;
        color: #059669;
        margin-top: 0.22rem;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta.muted { color: var(--slate-500); font-weight: 500; }

    /* Answer Panels */
    .panel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        padding-bottom: 0.6rem;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid var(--border);
    }
    .panel-title {
        font-size: 1.02rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        color: var(--slate-900);
    }
    .panel-badges {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        flex-wrap: wrap;
    }
    .badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.2rem 0.56rem;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        line-height: 1;
        white-space: nowrap;
    }
    .badge-doc { background: #dbeafe; color: #1d4ed8; }
    .badge-db { background: #d1fae5; color: #047857; }
    .badge-web { background: #fef3c7; color: #b45309; }
    .badge-agent { background: #ede9fe; color: #6d28d9; }
    .badge-base { background: #f1f5f9; color: #475569; }

    /* Plan & Citation Cards */
    .plan-card {
        background: var(--surface-muted);
        border: 1px solid var(--border);
        border-left: 4px solid var(--brand-600);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.6rem;
        animation: fadeSlideUp 0.3s var(--ease) both;
        transition: transform 0.18s var(--ease), box-shadow 0.18s var(--ease);
    }
    .plan-card:hover {
        transform: translateX(3px);
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    .plan-card.database { border-left-color: #10b981; }
    .plan-card.web { border-left-color: #f59e0b; }
    .plan-meta-row {
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .plan-q {
        font-size: 0.93rem;
        font-weight: 600;
        color: var(--slate-900);
        margin-top: 0.4rem;
        line-height: 1.45;
    }
    .plan-rat {
        font-size: 0.8rem;
        color: var(--slate-500);
        margin-top: 0.2rem;
        line-height: 1.4;
    }

    .cite-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.82rem 1rem;
        margin-bottom: 0.55rem;
        animation: fadeSlideUp 0.3s var(--ease) both;
        transition: border-color 0.18s var(--ease), transform 0.18s var(--ease), box-shadow 0.18s var(--ease);
    }
    .cite-card:hover {
        border-color: #bfdbfe;
        transform: translateY(-1px);
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    }
    .cite-head {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--slate-900);
    }
    .cite-id {
        font-family: var(--font-mono);
        font-size: 0.8rem;
        font-weight: 500;
        color: var(--slate-700);
    }
    .cite-excerpt {
        font-size: 0.83rem;
        color: var(--slate-500);
        margin-top: 0.35rem;
        line-height: 1.5;
    }

    /* Execution Trace Timeline */
    .trace-item {
        display: grid;
        grid-template-columns: 34px 1fr auto;
        gap: 0.85rem;
        align-items: center;
        padding: 0.78rem 0.95rem;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        margin-bottom: 0.52rem;
        animation: fadeSlideUp 0.28s var(--ease) both;
        transition: border-color 0.18s var(--ease), transform 0.18s var(--ease), box-shadow 0.18s var(--ease);
    }
    .trace-item:hover {
        border-color: #cbd5e1;
        transform: translateX(3px);
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .trace-num {
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: #eff6ff;
        color: var(--brand-700);
        font-family: var(--font-mono);
        font-weight: 600;
        font-size: 0.78rem;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .trace-num.triage { background: #f1f5f9; color: #334155; }
    .trace-num.plan { background: #ede9fe; color: #6d28d9; }
    .trace-num.retrieve { background: #dbeafe; color: #1d4ed8; }
    .trace-num.grade { background: #d1fae5; color: #047857; }
    .trace-num.rewrite { background: #fef3c7; color: #b45309; }
    .trace-num.synthesize { background: #dcfce7; color: #15803d; }
    .trace-node {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--slate-700);
    }
    .trace-summary {
        font-size: 0.87rem;
        color: var(--slate-900);
        margin-top: 0.18rem;
        line-height: 1.45;
    }
    .trace-meta {
        font-family: var(--font-mono);
        font-size: 0.73rem;
        color: var(--slate-500);
        text-align: right;
        white-space: nowrap;
        line-height: 1.45;
        font-variant-numeric: tabular-nums;
    }

    /* Tabs with smooth underline transition */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        letter-spacing: -0.005em !important;
        padding: 0.65rem 1.1rem !important;
        transition: color 0.18s var(--ease), background-color 0.18s var(--ease) !important;
    }

    /* Buttons with smooth hover transitions */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        min-height: 44px !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: transform 0.18s var(--ease), box-shadow 0.18s var(--ease), border-color 0.18s var(--ease), background-color 0.18s var(--ease) !important;
    }
    .stButton > button:hover:not(:disabled) {
        transform: translateY(-1px);
    }
    .stButton > button:active:not(:disabled) {
        transform: translateY(0);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%) !important;
        border: none !important;
        color: #ffffff !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.28) !important;
    }
    .stButton > button[kind="primary"]:hover:not(:disabled) {
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.36) !important;
    }
    .stButton > button[kind="secondary"] {
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        color: var(--slate-900) !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
    }
    .stButton > button[kind="secondary"]:hover:not(:disabled) {
        border-color: var(--brand-600) !important;
        color: var(--brand-700) !important;
        background: #f8fafc !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.1) !important;
    }

    /* Textarea focus polish */
    textarea {
        border-radius: 12px !important;
        font-size: 0.94rem !important;
        line-height: 1.5 !important;
        transition: border-color 0.18s var(--ease), box-shadow 0.18s var(--ease) !important;
    }
    textarea:focus {
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
    }

    /* Container card smoothness */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px !important;
        border-color: var(--border) !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03) !important;
        transition: box-shadow 0.2s var(--ease), border-color 0.2s var(--ease);
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06) !important;
    }

    /* Progress bar smoothness */
    div[data-testid="stProgress"] > div > div > div {
        transition: width 0.55s var(--ease) !important;
        border-radius: 999px !important;
    }

    /* Answer reading comfort — airy spacing, crisp framing, zero clutter */
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] {
        font-size: 0.96rem !important;
        line-height: 1.72 !important;
        word-spacing: 0.015em !important;
        letter-spacing: 0.005em !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] p {
        margin-bottom: 0.85rem !important;
        line-height: 1.72 !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] ul,
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] ol {
        margin: 0.45rem 0 0.9rem 0 !important;
        padding-left: 1.35rem !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] li {
        margin-bottom: 0.58rem !important;
        line-height: 1.68 !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] code {
        padding: 0.12rem 0.42rem !important;
        margin: 0 0.08rem !important;
        border-radius: 6px !important;
        font-size: 0.84em !important;
        white-space: nowrap !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] a {
        text-decoration: none !important;
        font-weight: 500 !important;
        border-bottom: 1px dashed rgba(59, 130, 246, 0.5) !important;
        padding-bottom: 1px !important;
        transition: color 0.16s var(--ease), border-color 0.16s var(--ease);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] a:hover {
        border-bottom-style: solid !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] h3,
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMarkdownContainer"] h4 {
        margin-top: 1.05rem !important;
        margin-bottom: 0.45rem !important;
        line-height: 1.35 !important;
    }

    /* Markdown guide typography alignment */
    .guide-wrap h1 { font-size: 1.75rem; font-weight: 800; letter-spacing: -0.025em; margin-top: 0.25rem; }
    .guide-wrap h2 { font-size: 1.25rem; font-weight: 700; letter-spacing: -0.015em; margin-top: 1.4rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; }
    .guide-wrap h3 { font-size: 1.02rem; font-weight: 700; margin-top: 1.1rem; }
    .guide-wrap p, .guide-wrap li { font-size: 0.95rem; line-height: 1.7; color: var(--slate-700); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Helpers & Sample Prompts
# ------------------------------------------------------------------
SAMPLE_CARDS = [
    (
        "INC-2026-041 Credit Exposure · DOC + DB",
        "Which customers were likely impacted by INC-2026-041, what SLA credit percentage applies, and what is their combined credit exposure?",
    ),
    (
        "NDR vs. SaaS Benchmark · DB + WEB",
        "Which SaaS benchmark shows median NDR in 2026 and how does NovaCloud's Q3 2026 NDR compare?",
    ),
    (
        "VectorCore vs. Competitors · DB + WEB",
        "How does NovaCloud's VectorCore base monthly price compare against Qdrant Cloud Enterprise and Pinecone Enterprise?",
    ),
    (
        "GPU Costs + NIST + AgentGuard · 3 Sources",
        "Compare NovaCloud's Q2 and Q3 2026 GPU cost per 1M tokens against the NIST recommendations for bounded agentic AI and our AgentGuard product.",
    ),
    (
        "Encryption Standards · DOC Only",
        "What encryption standards does NovaCloud use in transit and at rest?",
    ),
    (
        "2026 Roadmap Targets · DOC + DB",
        "Is NovaCloud meeting its 2026 roadmap NDR and gross margin targets as of Q3 2026?",
    ),
]


def _format_answer_markdown(text: str) -> str:
    """Shorten bulky inline [DOC/WEB/DB: ...] citation URLs into crisp, readable links & tags."""
    cleaned = text
    # Handle single or comma-separated citations inside one bracket cleanly
    def _replace_bracket(match: re.Match[str]) -> str:
        inner = match.group(1)
        out: list[str] = []
        for part in re.split(r",\s*(?=(?:WEB|DOC|DB)\s*:)", inner):
            part = part.strip()
            if part.upper().startswith("WEB:"):
                url = part.split(":", 1)[1].strip().rstrip(".,;)")
                domain = urlparse(url).netloc.replace("www.", "") or "web"
                out.append(f"[{domain}]({url})")
            elif part.upper().startswith("DOC:"):
                ref = part.split(":", 1)[1].strip()
                if "#" in ref:
                    fname, sec = ref.split("#", 1)
                    short_name = fname if len(fname) <= 22 else fname[:18] + "…" + Path(fname).suffix
                    out.append(f"`DOC · {short_name} #{sec}`")
                else:
                    out.append(f"`DOC · {ref}`")
            elif part.upper().startswith("DB:"):
                out.append(f"`DB · {part.split(':', 1)[1].strip()}`")
            else:
                return match.group(0)
        return " " + " ".join(out)

    cleaned = re.sub(r"\[((?:WEB|DOC|DB)\s*:[^\]]+)\]", _replace_bracket, cleaned)
    # Collapse duplicate adjacent spaces before punctuation
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _source_badge(source_type: str) -> str:
    cls = {"documents": "badge-doc", "database": "badge-db", "web": "badge-web"}.get(
        source_type, "badge-base"
    )
    lbl = {"documents": "DOC", "database": "DB", "web": "WEB"}.get(source_type, source_type.upper())
    return f'<span class="badge {cls}">{lbl}</span>'


def _kpi_card(label: str, value: str, delta: str = "", accent: str = "", muted_delta: bool = False) -> str:
    d_cls = "kpi-delta muted" if muted_delta else "kpi-delta"
    d_html = f'<div class="{d_cls}">{html.escape(delta)}</div>' if delta else ""
    return (
        f'<div class="kpi-card {accent}">'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f"{d_html}</div>"
    )


@st.cache_resource(show_spinner=False)
def _bootstrap_resources():
    init_db()
    return get_vector_store()


store = _bootstrap_resources()

if "question_input" not in st.session_state:
    st.session_state["question_input"] = SAMPLE_CARDS[0][1]
if "last_run" not in st.session_state:
    st.session_state["last_run"] = None

# ------------------------------------------------------------------
# Sidebar Controls
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔎 Control Panel")
    st.caption("Configure provider, comparison mode, and safety budgets.")
    st.markdown("---")

    requested_provider = st.selectbox(
        "LLM Provider",
        options=["auto", "gemini", "openai", "anthropic", "mock"],
        index=0,
        help="Auto prefers Gemini (free tier), then OpenAI, then Anthropic if set in .env; otherwise Offline Demo Mode.",
    )
    active_provider = resolve_llm_provider(requested_provider)
    tavily_on = has_tavily()

    st.markdown(
        f"""
        <div class="sidebar-stat"><span class="sidebar-stat-label">Active LLM</span><span class="sidebar-stat-val">{active_provider.upper()}</span></div>
        <div class="sidebar-stat"><span class="sidebar-stat-label">Web Search</span><span class="sidebar-stat-val">{'TAVILY LIVE' if tavily_on else 'OFFLINE CACHE'}</span></div>
        <div class="sidebar-stat"><span class="sidebar-stat-label">Vector Store</span><span class="sidebar-stat-val">CHROMADB</span></div>
        <div class="sidebar-stat"><span class="sidebar-stat-label">Database</span><span class="sidebar-stat-val">SQLITE RO</span></div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("#### Execution Mode")
    compare_mode = st.toggle("Compare vs. Single-Pass Baseline", value=True)
    always_agent = st.toggle(
        "Force full agent plan",
        value=False,
        help="Leave off to let simple document questions take the cheap single-pass route.",
    )

    st.markdown("---")
    st.markdown("#### Safety & Cost Limits")
    max_steps = st.slider("Max steps", min_value=2, max_value=20, value=10)
    max_retries = st.slider("Max retries / sub-question", min_value=0, max_value=4, value=2)
    max_tokens = st.slider("Max tokens", min_value=500, max_value=30000, value=12000, step=500)
    max_cost = st.number_input(
        "Max cost (USD)",
        min_value=0.0005,
        max_value=1.0,
        value=0.05,
        step=0.005,
        format="%.4f",
    )
    budget = BudgetConfig(
        max_steps=max_steps,
        max_retries_per_subq=max_retries,
        max_tokens=max_tokens,
        max_cost_usd=max_cost,
    )

# ------------------------------------------------------------------
# Hero Header
# ------------------------------------------------------------------
llm_pill_cls = "live" if active_provider != "mock" else "demo"
llm_pill_txt = f"LLM: {active_provider.upper()}" if active_provider != "mock" else "LLM: Offline Demo Mode"
web_pill_cls = "live" if tavily_on else "demo"
web_pill_txt = "Web: Tavily Live" if tavily_on else "Web: Offline Cache"

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-eyebrow">Multi-Source · Self-Correcting · LangGraph</div>
        <div class="hero-title">Agentic RAG Research Assistant</div>
        <div class="hero-subtitle">
            Plans multi-hop research across <strong>internal documents</strong>, a <strong>read-only SQLite database</strong>,
            and <strong>web search</strong> — grading evidence, rewriting weak queries, enforcing step and cost budgets,
            and proving gains against a single-pass RAG baseline.
        </div>
        <div class="pill-row">
            <span class="status-pill {llm_pill_cls}">● {html.escape(llm_pill_txt)}</span>
            <span class="status-pill {web_pill_cls}">● {html.escape(web_pill_txt)}</span>
            <span class="status-pill">ChromaDB Hybrid Search</span>
            <span class="status-pill">Budget Cap: {max_steps} steps · ${max_cost:.3f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_ask, tab_eval, tab_data, tab_guide = st.tabs(
    ["🧠 Research Assistant", "📊 Evaluation Dashboard", "🗄️ Data Explorer", "📘 Documentation"]
)

NOVACLOUD_DOCS = {
    "novacloud_architecture.md",
    "security_compliance_policy.md",
    "incident_postmortem_2026_q2.md",
    "product_roadmap_2026.md",
}


def _quick_prompts_for_focus(doc_name: str | None) -> list[tuple[str, str]]:
    """Return contextual quick-try prompts tailored to the selected document."""
    if doc_name and doc_name not in NOVACLOUD_DOCS:
        label = Path(doc_name).stem.replace("_", " ").replace("-", " ")
        label = " ".join(label.split())
        if len(label) > 36:
            label = label[:33] + "…"
        return [
            (
                "Summarize Key Points · DOC",
                f"Give a clear, structured summary of the key objectives, components, and outcomes in {doc_name}.",
            ),
            (
                "How to Improve This · DOC + WEB",
                f"Review {doc_name} and suggest concrete improvements using current 2026 industry best practices.",
            ),
            (
                "Best-Practice Check · DOC + WEB",
                f"Compare the approach used in {doc_name} against modern industry standards and best practices.",
            ),
            (
                "Risks & Limitations · DOC + WEB",
                f"What limitations, security gaps, or failure points exist in {doc_name}, and how can they be fixed?",
            ),
            (
                "Explain Key Concepts · DOC",
                f"List and briefly explain the main technical concepts, configurations, or rules covered in {doc_name}.",
            ),
            (
                "Real-World Upgrades · DOC + WEB",
                f"What modern tools, automation, or 2026 technologies would upgrade {label} for production use?",
            ),
        ]
    return SAMPLE_CARDS


# ------------------------------------------------------------------
# TAB 1: RESEARCH ASSISTANT
# ------------------------------------------------------------------
with tab_ask:
    all_doc_names = [d["filename"] for d in store.list_documents()]
    filter_choice = st.selectbox(
        "Document focus (pick an uploaded file to tailor prompts & search strictly inside it)",
        options=["All Indexed Documents"] + all_doc_names,
        index=0,
    )
    active_doc_filter = None if filter_choice == "All Indexed Documents" else filter_choice

    active_prompts = _quick_prompts_for_focus(active_doc_filter)
    eyebrow_text = (
        f"Quick-Try Prompts · {active_doc_filter}"
        if active_doc_filter and active_doc_filter not in NOVACLOUD_DOCS
        else "Quick-Try Prompts · NovaCloud Demo"
    )
    st.markdown(f'<div class="section-eyebrow">{html.escape(eyebrow_text)}</div>', unsafe_allow_html=True)
    btn_cols = st.columns(3, gap="small")
    for idx, (label, full_q) in enumerate(active_prompts):
        with btn_cols[idx % 3]:
            if st.button(label, key=f"preset_{active_doc_filter or 'all'}_{idx}", width="stretch"):
                st.session_state["question_input"] = full_q

    st.markdown("")
    q_col, run_col = st.columns([5, 1.15], vertical_alignment="bottom")
    with q_col:
        question = st.text_area(
            "Ask a single-hop or multi-hop research question",
            key="question_input",
            height=90,
            placeholder="e.g., Which customers were impacted by INC-2026-041 and what is their 10% SLA credit exposure?",
        )
    with run_col:
        run_clicked = st.button("🚀 Run Research", type="primary", width="stretch", disabled=not question.strip())

    if run_clicked:
        with st.spinner("Triaging complexity, planning sub-questions, retrieving & grading evidence..."):
            try:
                agent_res = run_agent(
                    question.strip(),
                    provider=requested_provider,
                    budget=budget,
                    always_use_agent=always_agent,
                    doc_filter=active_doc_filter,
                )
                base_res = (
                    run_baseline(
                        question.strip(),
                        provider=requested_provider,
                        doc_filter=active_doc_filter,
                    )
                    if compare_mode
                    else None
                )
                st.session_state["last_run"] = (agent_res, base_res)
            except Exception as exc:
                err_msg = str(exc)
                if "insufficient_quota" in err_msg.lower() or "no credits" in err_msg.lower() or "429" in err_msg or "resource_exhausted" in err_msg.lower():
                    st.error(
                        f"**{active_provider.upper()} API returned HTTP 429 (quota/rate limit).** "
                        "If using Gemini free tier, wait ~30s and retry. If using OpenAI, add billing credits or switch **LLM Provider** in the sidebar to **`gemini`** or **`mock`**."
                    )
                else:
                    st.error(f"Run failed: {exc}")

    if st.session_state["last_run"] is not None:
        agent_res, base_res = st.session_state["last_run"]

        if agent_res.budget_stopped:
            st.warning(f"⚠️ **Budget Limit Triggered:** {agent_res.budget_stop_reason}")

        route_label = "Agentic" if agent_res.mode == "agentic" else "Single-Pass"
        route_note = "Multi-step plan" if agent_res.mode == "agentic" else "Cheap doc route"
        cost_delta = ""
        if base_res and base_res.usage.cost_usd > 0:
            ratio = agent_res.usage.cost_usd / base_res.usage.cost_usd
            cost_delta = f"{ratio:.2f}x vs baseline"

        st.markdown(
            '<div class="kpi-grid">'
            + _kpi_card("Route Taken", route_label, route_note, accent="violet", muted_delta=True)
            + _kpi_card("Steps Used", str(agent_res.usage.steps), f"limit {agent_res.budget.max_steps}", accent="", muted_delta=True)
            + _kpi_card("Query Retries", str(agent_res.usage.retries), "weak-evidence rewrites", accent="amber", muted_delta=True)
            + _kpi_card("Est. Cost", f"${agent_res.usage.cost_usd:.5f}", cost_delta or f"{agent_res.usage.total_tokens:,} tok", accent="emerald", muted_delta=True)
            + _kpi_card("Latency", f"{agent_res.usage.latency_ms:.0f} ms", f"confidence {agent_res.confidence:.0%}", accent="slate", muted_delta=True)
            + "</div>",
            unsafe_allow_html=True,
        )

        # Side-by-side Answer Comparison
        if compare_mode and base_res is not None:
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                with st.container(border=True):
                    badges_html = " ".join(_source_badge(s) for s in agent_res.sources_used) or '<span class="badge badge-base">NONE</span>'
                    st.markdown(
                        f'<div class="panel-header">'
                        f'<div class="panel-title">Agentic RAG Answer</div>'
                        f'<div class="panel-badges"><span class="badge badge-agent">{route_label}</span>{badges_html}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(_format_answer_markdown(agent_res.answer))
                    st.markdown("---")
                    st.caption(f"✅ {agent_res.self_check_notes}")
            with col_b:
                with st.container(border=True):
                    st.markdown(
                        '<div class="panel-header">'
                        '<div class="panel-title">Single-Pass Baseline</div>'
                        '<div class="panel-badges"><span class="badge badge-base">DOCS ONLY</span></div>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(_format_answer_markdown(base_res.answer))
                    st.markdown("---")
                    st.caption(
                        f"2 steps · {base_res.usage.total_tokens:,} tokens · "
                        f"${base_res.usage.cost_usd:.5f} · {base_res.usage.latency_ms:.0f} ms (no DB, no web, no retries)"
                    )
        else:
            with st.container(border=True):
                badges_html = " ".join(_source_badge(s) for s in agent_res.sources_used)
                st.markdown(
                    f'<div class="panel-header"><div class="panel-title">Research Answer</div><div class="panel-badges">{badges_html}</div></div>',
                    unsafe_allow_html=True,
                )
                st.markdown(_format_answer_markdown(agent_res.answer))
                st.caption(f"✅ {agent_res.self_check_notes}")

        # Lower Inspector Tabs
        st.markdown("")
        detail_trace, detail_plan, detail_cite, detail_budget = st.tabs(
            [
                f"🧭 Execution Trace ({len(agent_res.trace)})",
                "🧩 Decomposition Plan",
                f"📎 Citations ({len(agent_res.citations)})",
                "🛡️ Budget Usage",
            ]
        )

        with detail_trace:
            node_icons = {
                "triage": "⚖️",
                "single_pass_retrieve": "⚡",
                "plan": "🧩",
                "retrieve": "🔍",
                "grade": "✅",
                "rewrite": "🔁",
                "synthesize": "📝",
            }
            for t in agent_res.trace:
                icon = node_icons.get(t.node, "•")
                tool_pill = _source_badge(t.tool) if t.tool in {"documents", "database", "web"} else ""
                num_cls = t.node if t.node in {"triage", "plan", "retrieve", "grade", "rewrite", "synthesize"} else "triage"
                tok = t.input_tokens + t.output_tokens
                st.markdown(
                    f'<div class="trace-item">'
                    f'<div class="trace-num {num_cls}">{t.step_num}</div>'
                    f'<div>'
                    f'<div class="trace-node"><span>{icon} {html.escape(t.node.replace("_", " "))}</span>{tool_pill}</div>'
                    f'<div class="trace-summary">{html.escape(t.summary)}</div>'
                    f"</div>"
                    f'<div class="trace-meta">{t.latency_ms:.1f} ms<br/>{tok} tok · ${t.cost_usd:.5f}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        with detail_plan:
            if agent_res.plan:
                st.caption(agent_res.plan.planning_notes)
                for s in agent_res.plan.sub_questions:
                    st.markdown(
                        f'<div class="plan-card {s.tool}">'
                        f'<div class="plan-meta-row"><span class="badge badge-base">{html.escape(s.id.upper())}</span>{_source_badge(s.tool)}</div>'
                        f'<div class="plan-q">{html.escape(s.question)}</div>'
                        f'<div class="plan-rat">{html.escape(s.rationale)}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Triage classified this as a **simple document question**, so no multi-step plan was needed (saving steps and cost).")
                if agent_res.complexity:
                    st.caption(f"Reason: {agent_res.complexity.reason}")

        with detail_cite:
            if agent_res.citations:
                for cit in agent_res.citations:
                    st.markdown(
                        f'<div class="cite-card">'
                        f'<div class="cite-head">{_source_badge(cit.source_type)}<span class="cite-id">{html.escape(cit.source_id)}</span></div>'
                        f'<div class="cite-excerpt">{html.escape(cit.excerpt)}</div>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No citations were attached.")

        with detail_budget:
            b1, b2, b3 = st.columns(3)
            step_pct = min(1.0, agent_res.usage.steps / agent_res.budget.max_steps)
            tok_pct = min(1.0, agent_res.usage.total_tokens / agent_res.budget.max_tokens)
            cost_pct = min(1.0, agent_res.usage.cost_usd / agent_res.budget.max_cost_usd)
            with b1:
                st.metric("Steps", f"{agent_res.usage.steps} / {agent_res.budget.max_steps}", f"{step_pct*100:.0f}% used")
                st.progress(step_pct)
            with b2:
                st.metric("Tokens", f"{agent_res.usage.total_tokens:,} / {agent_res.budget.max_tokens:,}", f"{tok_pct*100:.0f}% used")
                st.progress(tok_pct)
            with b3:
                st.metric("Cost (USD)", f"${agent_res.usage.cost_usd:.5f} / ${agent_res.budget.max_cost_usd:.4f}", f"{cost_pct*100:.0f}% used")
                st.progress(cost_pct)
    else:
        st.info("Pick a quick-try prompt above or enter your own question, then click **Run Research** to view the comparison and execution trace.")

# ------------------------------------------------------------------
# TAB 2: EVALUATION DASHBOARD
# ------------------------------------------------------------------
with tab_eval:
    head_l, head_r = st.columns([4, 1.4], vertical_alignment="center")
    with head_l:
        st.subheader("Agentic RAG vs. Single-Pass Baseline Benchmark")
        st.caption("12 test questions spanning single-hop documents, SQL database queries, web facts, and multi-hop cross-source synthesis.")
    with head_r:
        if st.button("🔄 Re-Run Benchmark", type="primary", width="stretch"):
            with st.spinner("Running all 12 questions through Agentic RAG and Baseline..."):
                summary = run_evaluation(
                    provider=requested_provider,
                    budget=budget,
                    always_use_agent=always_agent,
                )
            st.success("Benchmark updated!")
        elif EVAL_RESULTS_PATH.exists():
            summary = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        else:
            summary = None

    if summary:
        ov = summary["overall"]
        mh = summary["multi_hop"]
        gain_mh = (mh["agent_avg_accuracy"] - mh["baseline_avg_accuracy"]) * 100
        gain_ov = (ov["agent_avg_accuracy"] - ov["baseline_avg_accuracy"]) * 100

        st.markdown(
            '<div class="kpi-grid">'
            + _kpi_card("Multi-Hop Acc", f"{mh['agent_avg_accuracy']*100:.1f}%", f"+{gain_mh:.1f} pts vs base", accent="emerald")
            + _kpi_card("Overall Acc", f"{ov['agent_avg_accuracy']*100:.1f}%", f"+{gain_ov:.1f} pts vs base", accent="")
            + _kpi_card("Source Coverage", f"{ov['agent_source_coverage']*100:.1f}%", f"base {ov['baseline_source_coverage']*100:.1f}%", accent="violet")
            + _kpi_card("Cost Multiplier", f"{ov['cost_multiplier_vs_baseline']}x", f"${ov['total_agent_cost_usd']:.5f} total", accent="amber", muted_delta=True)
            + _kpi_card("Avg / p95 Latency", f"{ov['avg_agent_latency_ms']:.0f} ms", f"p95: {ov['p95_agent_latency_ms']:.0f} ms", accent="slate", muted_delta=True)
            + "</div>",
            unsafe_allow_html=True,
        )

        ch1, ch2 = st.columns([1.45, 1], gap="medium")
        with ch1:
            with st.container(border=True):
                st.markdown("**Accuracy (%) by Question Category**")
                chart_data = []
                for cat, stats in summary["by_category"].items():
                    pretty = cat.replace("_", " ").title()
                    chart_data.append({"Category": pretty, "System": "Single-Pass Baseline", "Accuracy": round(stats["baseline_avg_accuracy"] * 100, 1)})
                    chart_data.append({"Category": pretty, "System": "Agentic RAG", "Accuracy": round(stats["agent_avg_accuracy"] * 100, 1)})
                acc_chart = (
                    alt.Chart(pd.DataFrame(chart_data))
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                    .encode(
                        x=alt.X("Category:N", title=None, axis=alt.Axis(labelAngle=0, labelFont="Inter", titleFont="Inter")),
                        xOffset="System:N",
                        y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0, 105]), title="Accuracy (%)", axis=alt.Axis(labelFont="Inter", titleFont="Inter")),
                        color=alt.Color(
                            "System:N",
                            scale=alt.Scale(domain=["Single-Pass Baseline", "Agentic RAG"], range=["#94a3b8", "#2563eb"]),
                            legend=alt.Legend(orient="top", title=None, labelFont="Inter"),
                        ),
                        tooltip=["Category", "System", "Accuracy"],
                    )
                    .properties(height=280)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(acc_chart, width="stretch")

        with ch2:
            with st.container(border=True):
                st.markdown("**Cost Multiplier & Avg Steps**")
                cost_data = [
                    {
                        "Category": cat.replace("_", " ").title(),
                        "Cost vs Baseline (x)": stats["cost_multiplier_vs_baseline"],
                        "Avg Steps": stats["avg_agent_steps"],
                    }
                    for cat, stats in summary["by_category"].items()
                ]
                cost_chart = (
                    alt.Chart(pd.DataFrame(cost_data))
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#7c3aed")
                    .encode(
                        x=alt.X("Category:N", title=None, axis=alt.Axis(labelAngle=0, labelFont="Inter", titleFont="Inter")),
                        y=alt.Y("Cost vs Baseline (x):Q", title="Cost Multiplier (x)", axis=alt.Axis(labelFont="Inter", titleFont="Inter")),
                        tooltip=["Category", "Cost vs Baseline (x)", "Avg Steps"],
                    )
                    .properties(height=280)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(cost_chart, width="stretch")

        with st.container(border=True):
            st.markdown("**Per-Question Results**")
            df_det = pd.DataFrame(summary["details"])
            show_cols = [
                "id", "category", "agent_mode", "baseline_accuracy", "agent_accuracy",
                "agent_sources", "agent_steps", "agent_retries", "agent_cost_usd", "agent_latency_ms",
            ]
            df_view = df_det[show_cols].copy()
            df_view["baseline_accuracy"] = (df_view["baseline_accuracy"] * 100).round(0).astype(int)
            df_view["agent_accuracy"] = (df_view["agent_accuracy"] * 100).round(0).astype(int)
            df_view["agent_sources"] = df_view["agent_sources"].apply(lambda s: ", ".join(s))
            df_view.columns = ["ID", "Category", "Route", "Base Acc %", "Agent Acc %", "Sources Hit", "Steps", "Retries", "Cost ($)", "Latency (ms)"]
            st.dataframe(df_view, width="stretch", hide_index=True)
    else:
        st.info("Click **Re-Run Benchmark** to generate accuracy, cost, and latency comparisons.")

# ------------------------------------------------------------------
# TAB 3: DATA EXPLORER + SQL PLAYGROUND
# ------------------------------------------------------------------
with tab_data:
    d1, d2 = st.columns([1, 1.2], gap="medium")
    with d1:
        with st.container(border=True):
            st.subheader("📚 ChromaDB Document Store")
            docs = store.list_documents()
            st.dataframe(pd.DataFrame(docs), width="stretch", hide_index=True)
            uploaded = st.file_uploader("Upload & index a document (.md, .txt, .pdf)", type=["md", "txt", "pdf"])
            if uploaded and st.button("Index Document", type="primary"):
                total_chunks = store.add_document(uploaded.name, uploaded.getvalue())
                st.success(f"Indexed `{uploaded.name}` — vector store now holds **{total_chunks}** chunks.")
                st.rerun()

            if docs:
                st.markdown("---")
                del_target = st.selectbox("Remove an indexed document", [d["filename"] for d in docs], key="del_doc_sel")
                if st.button("🗑️ Delete Selected Document"):
                    remaining = store.delete_document(del_target)
                    st.success(f"Deleted `{del_target}` — vector store now holds **{remaining}** chunks.")
                    st.rerun()

    with d2:
        with st.container(border=True):
            st.subheader("🗄️ SQLite Database (`research.db`)")
            tbl = st.selectbox("Select table to preview", ["products", "quarterly_metrics", "customers", "incidents"])
            st.dataframe(pd.DataFrame(get_table_preview(tbl)), width="stretch", hide_index=True)

    with st.container(border=True):
        st.subheader("🔐 Safe Read-Only SQL Playground")
        st.caption("Try a valid `SELECT` query, or test guardrails with `DROP TABLE customers` to see the validator block it.")
        sql_input = st.text_input(
            "SQL Query",
            value="SELECT name, tier, region, mrr_usd FROM customers WHERE tier = 'Enterprise' ORDER BY mrr_usd DESC",
        )
        if st.button("Run Read-Only Query"):
            try:
                res = run_readonly_query(sql_input)
                st.success(f"Returned {res['row_count']} row(s) in {res['latency_ms']} ms.")
                st.dataframe(pd.DataFrame(res["rows"]), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"🛡️ Blocked by SQL Safety Validator: {exc}")

# ------------------------------------------------------------------
# TAB 4: DOCUMENTATION
# ------------------------------------------------------------------
with tab_guide:
    guide_path: Path = BASE_DIR / "PROJECT_GUIDE.md"
    if guide_path.exists():
        st.markdown('<div class="guide-wrap">', unsafe_allow_html=True)
        st.markdown(guide_path.read_text(encoding="utf-8"))
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("`PROJECT_GUIDE.md` was not found in the project directory.")
