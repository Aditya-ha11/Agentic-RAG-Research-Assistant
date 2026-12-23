"""CLI entrypoint for Agentic RAG Research Assistant."""

from __future__ import annotations

import argparse
import json

from src.agent import run_agent
from src.baseline import run_baseline
from src.eval import render_markdown_report, run_evaluation
from src.schemas import BudgetConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Research Assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ask_p = sub.add_parser("ask", help="Run a research question through the agent")
    ask_p.add_argument("question", type=str, help="Question to research")
    ask_p.add_argument("--provider", choices=["auto", "gemini", "openai", "anthropic", "mock"], default="auto")
    ask_p.add_argument("--max-steps", type=int, default=10)
    ask_p.add_argument("--max-retries", type=int, default=2)
    ask_p.add_argument("--max-tokens", type=int, default=12000)
    ask_p.add_argument("--max-cost", type=float, default=0.05)
    ask_p.add_argument("--always-agent", action="store_true", help="Skip simple-question routing")
    ask_p.add_argument("--compare", action="store_true", help="Also run single-pass baseline")
    ask_p.add_argument("--json", action="store_true", help="Output raw JSON")

    eval_p = sub.add_parser("eval", help="Run full benchmark vs single-pass RAG baseline")
    eval_p.add_argument("--provider", choices=["auto", "gemini", "openai", "anthropic", "mock"], default="auto")
    eval_p.add_argument("--always-agent", action="store_true")

    args = parser.parse_args()

    if args.command == "ask":
        budget = BudgetConfig(
            max_steps=args.max_steps,
            max_retries_per_subq=args.max_retries,
            max_tokens=args.max_tokens,
            max_cost_usd=args.max_cost,
        )
        res = run_agent(
            args.question,
            provider=args.provider,
            budget=budget,
            always_use_agent=args.always_agent,
        )
        if args.json:
            payload = {"agent": res.model_dump()}
            if args.compare:
                payload["baseline"] = run_baseline(args.question, provider=args.provider).model_dump()
            print(json.dumps(payload, indent=2))
            return

        print(f"\n=== AGENTIC RAG ({res.mode} | provider={res.provider} | model={res.model}) ===")
        print(res.answer)
        print("\n--- Execution Trace ---")
        for step in res.trace:
            print(f"  [{step.step_num}] {step.node:12s} | {step.summary} (${step.cost_usd:.6f}, {step.latency_ms:.1f}ms)")
        print(
            f"\nTotals: steps={res.usage.steps} | retries={res.usage.retries} | "
            f"tokens={res.usage.total_tokens} | cost=${res.usage.cost_usd:.6f} | "
            f"latency={res.usage.latency_ms:.1f}ms"
        )
        if res.budget_stopped:
            print(f"BUDGET LIMIT TRIGGERED: {res.budget_stop_reason}")
        if args.compare:
            base = run_baseline(args.question, provider=args.provider)
            print("\n=== SINGLE-PASS BASELINE (docs only) ===")
            print(base.answer)
            print(
                f"\nBaseline Totals: steps={base.usage.steps} | tokens={base.usage.total_tokens} | "
                f"cost=${base.usage.cost_usd:.6f} | latency={base.usage.latency_ms:.1f}ms"
            )
    elif args.command == "eval":
        summary = run_evaluation(provider=args.provider, always_use_agent=args.always_agent)
        print(render_markdown_report(summary))


if __name__ == "__main__":
    main()
