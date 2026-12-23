"""Configuration and provider auto-detection."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma_db"
DB_PATH = DATA_DIR / "research.db"
WEB_CACHE_PATH = DATA_DIR / "web_cache.json"
EVAL_QUESTIONS_PATH = DATA_DIR / "eval_questions.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"
EVAL_REPORT_PATH = DATA_DIR / "eval_report.md"

load_dotenv(BASE_DIR / ".env")

# Model pricing per 1,000 tokens (USD) for cost accounting
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.00030, 0.00250),
    "gemini-2.0-flash": (0.00010, 0.00040),
    "gemini-1.5-flash": (0.000075, 0.00030),
    "gpt-4o-mini": (0.00015, 0.00060),
    "gpt-4o": (0.00250, 0.01000),
    "claude-sonnet-4-20250514": (0.00300, 0.01500),
    "claude-3-5-sonnet-latest": (0.00300, 0.01500),
    "claude-3-5-haiku-latest": (0.00080, 0.00400),
    # Simulated rate for Offline Demo Mode so cost vs baseline comparisons stay realistic
    "mock-gpt-4o-mini": (0.00015, 0.00060),
}


def get_gemini_api_key() -> str:
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


def resolve_llm_provider(requested: str | None = None) -> str:
    """Return active provider: 'gemini', 'openai', 'anthropic', or 'mock'."""
    mode = (requested or os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    if mode == "mock":
        return "mock"
    if mode == "gemini":
        return "gemini" if get_gemini_api_key() else "mock"
    if mode == "openai":
        return "openai" if os.getenv("OPENAI_API_KEY") else "mock"
    if mode == "anthropic":
        return "anthropic" if os.getenv("ANTHROPIC_API_KEY") else "mock"
    # auto: prefer Gemini (free tier), then OpenAI, then Anthropic
    if get_gemini_api_key():
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "mock"


def get_model_name(provider: str) -> str:
    if provider == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if provider == "openai":
        return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if provider == "anthropic":
        return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    return "mock-gpt-4o-mini"


def has_tavily() -> bool:
    return bool(os.getenv("TAVILY_API_KEY", "").strip())


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1K.get(model, (0.00015, 0.00060))
    return round((input_tokens / 1000.0) * in_rate + (output_tokens / 1000.0) * out_rate, 6)


def default_max_steps() -> int:
    return int(os.getenv("MAX_STEPS", "10"))


def default_max_retries() -> int:
    return int(os.getenv("MAX_RETRIES_PER_SUBQ", "2"))


def default_max_tokens() -> int:
    return int(os.getenv("MAX_TOKENS", "12000"))


def default_max_cost_usd() -> float:
    return float(os.getenv("MAX_COST_USD", "0.05"))
