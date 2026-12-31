"""Multi-Model A/B Evaluation Arena & Pareto Optimization.

Collates real recorded evaluation runs across the active OpenRouter model stack:
- DeepSeek V4.1 Flash / V4 Flash (0731) / V4 Pro
- Claude Sonnet 4.5 / Haiku 4.5 / Opus 4.5
- OpenAI GPT-4.1
- Google Gemini 2.5 Flash

Matches runs strictly by recorded ``model_name``, returns explicit missing/unrecorded
states for models without real reports, calculates cost only when model pricing is
known, and plots the Pareto Efficiency Frontier over recorded models only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("enterprise_agent.evaluation.multi_model_eval")

# Active OpenRouter model stack with approximate list pricing ($/1M tokens).
# Exact OpenRouter rates vary by routed provider endpoint and prompt caching tier.
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "deepseek/deepseek-v4.1-flash": {
        "display_name": "DeepSeek V4.1 Flash",
        "provider": "DeepSeek",
        "input_price_per_m": 0.05,
        "output_price_per_m": 0.24,
        "tier": "fast_economy",
        "pricing_source": "openrouter_list_approx",
    },
    "deepseek/deepseek-v4-flash-0731": {
        "display_name": "DeepSeek V4 Flash (0731)",
        "provider": "DeepSeek",
        "input_price_per_m": 0.0458,
        "output_price_per_m": 0.27,
        "tier": "economy_frontier",
        "pricing_source": "openrouter_list_approx",
    },
    "deepseek/deepseek-v4-pro": {
        "display_name": "DeepSeek V4 Pro",
        "provider": "DeepSeek",
        "input_price_per_m": 0.58,
        "output_price_per_m": 1.74,
        "tier": "frontier",
        "pricing_source": "openrouter_list_approx",
    },
    "anthropic/claude-sonnet-4-5": {
        "display_name": "Claude Sonnet 4.5",
        "provider": "Anthropic",
        "input_price_per_m": 3.00,
        "output_price_per_m": 15.00,
        "tier": "frontier",
        "pricing_source": "openrouter_list_approx",
    },
    "anthropic/claude-haiku-4-5": {
        "display_name": "Claude Haiku 4.5",
        "provider": "Anthropic",
        "input_price_per_m": 1.00,
        "output_price_per_m": 5.00,
        "tier": "fast_economy",
        "pricing_source": "openrouter_list_approx",
    },
    "anthropic/claude-opus-4-5": {
        "display_name": "Claude Opus 4.5",
        "provider": "Anthropic",
        "input_price_per_m": 5.00,
        "output_price_per_m": 25.00,
        "tier": "frontier",
        "pricing_source": "openrouter_list_approx",
    },
    "openai/gpt-4.1": {
        "display_name": "GPT-4.1",
        "provider": "OpenAI",
        "input_price_per_m": 2.00,
        "output_price_per_m": 8.00,
        "tier": "frontier",
        "pricing_source": "openrouter_list_approx",
    },
    "google/gemini-2.5-flash": {
        "display_name": "Gemini 2.5 Flash",
        "provider": "Google",
        "input_price_per_m": 0.30,
        "output_price_per_m": 2.50,
        "tier": "fast_economy",
        "pricing_source": "openrouter_list_approx",
    },
}

DEFAULT_ARENA_MODELS: tuple[str, ...] = (
    "deepseek/deepseek-v4.1-flash",
    "deepseek/deepseek-v4-flash-0731",
    "deepseek/deepseek-v4-pro",
    "anthropic/claude-sonnet-4-5",
)


def get_model_pricing(model_slug: str | None) -> dict[str, Any] | None:
    """Return registry pricing metadata for an exact model slug, or None if unknown."""
    if not model_slug:
        return None
    return MODEL_REGISTRY.get(model_slug)


def calculate_query_cost(
    model_slug: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Calculate estimated cost in USD for a single query, or None if pricing is unknown."""
    meta = get_model_pricing(model_slug)
    if meta is None:
        return None
    in_cost = (prompt_tokens / 1_000_000.0) * meta["input_price_per_m"]
    out_cost = (completion_tokens / 1_000_000.0) * meta["output_price_per_m"]
    return round(in_cost + out_cost, 6)


def compute_pareto_frontier(model_summaries: list[dict[str, Any]]) -> list[str]:
    """Identify recorded models with known score and cost on the Pareto efficiency frontier."""
    eligible = [
        m for m in model_summaries
        if m.get("recorded", True)
        and m.get("status", "recorded") == "recorded"
        and m.get("avg_score") is not None
        and m.get("cost_per_1k") is not None
    ]
    frontier = []
    for candidate in eligible:
        cand_score = candidate["avg_score"]
        cand_cost = candidate["cost_per_1k"]

        # Candidate is dominated if another model has higher score AND lower or equal cost
        is_dominated = False
        for other in eligible:
            other_score = other["avg_score"]
            other_cost = other["cost_per_1k"]
            if (other_score > cand_score and other_cost <= cand_cost) or (
                other_score >= cand_score and other_cost < cand_cost
            ):
                is_dominated = True
                break
        if not is_dominated:
            frontier.append(candidate.get("model_slug", ""))
    return frontier


def generate_multi_model_analysis(
    runs_by_model: dict[str, dict[str, Any] | None],
    reports_dir: str = "reports/eval",
    label: str = "multi_model_benchmark",
    save: bool = True,
) -> dict[str, Any]:
    """Collate real multi-model runs into a comparative leaderboard and Pareto matrix.

    Models mapped to ``None`` (or an empty dict) are returned explicitly with
    ``status="missing"`` and ``recorded=False`` and zero synthetic metrics.
    """
    model_summaries: list[dict[str, Any]] = []
    question_matrix: dict[str, dict[str, Any]] = {}

    for model_slug, report in runs_by_model.items():
        registry_meta = get_model_pricing(model_slug)
        pricing_known = registry_meta is not None
        pricing_source = registry_meta["pricing_source"] if registry_meta else "unknown"
        meta = registry_meta or {
            "display_name": model_slug.split("/")[-1],
            "provider": "Custom",
            "tier": "unknown",
        }

        if not report:
            model_summaries.append({
                "model_slug": model_slug,
                "display_name": meta["display_name"],
                "provider": meta["provider"],
                "tier": meta["tier"],
                "status": "missing",
                "recorded": False,
                "message": "No real benchmark run recorded for this model.",
                "run_label": None,
                "total_questions": 0,
                "passed": None,
                "pass_rate": None,
                "avg_score": None,
                "avg_latency_s": None,
                "avg_prompt_tokens": None,
                "avg_completion_tokens": None,
                "avg_estimated_counterfactual_tcer": None,
                "tcer_basis": None,
                "pricing_known": pricing_known,
                "pricing_source": pricing_source,
                "cost_per_query_usd": None,
                "cost_per_1k": None,
                "is_pareto_efficient": False,
            })
            continue

        summary = report.get("summary", {}) or {}
        results = report.get("results", []) or []
        total = len(results) if results else int(summary.get("total") or 0)
        passed: int | None
        pr: float | None
        if results:
            passed = sum(1 for r in results if r.get("passed"))
            pr = round(passed / len(results), 3)
        elif summary.get("passed") is not None and total > 0:
            passed = int(summary["passed"])
            pr = round(passed / total, 3)
        else:
            passed = None
            pr = float(summary["pass_rate"]) if summary.get("pass_rate") is not None else None

        avg_score = float(summary["avg_score"]) if summary.get("avg_score") is not None else None
        avg_lat = float(summary["avg_latency_s"]) if summary.get("avg_latency_s") is not None else None

        token_sum = report.get("token_summary") or summary.get("token_summary") or {}
        raw_pt = (
            token_sum.get("avg_prompt_tokens")
            if token_sum.get("avg_prompt_tokens") is not None
            else summary.get("avg_prompt_tokens")
        )
        raw_ct = (
            token_sum.get("avg_completion_tokens")
            if token_sum.get("avg_completion_tokens") is not None
            else summary.get("avg_completion_tokens")
        )
        avg_prompt_tokens = int(raw_pt) if raw_pt is not None else None
        avg_completion_tokens = int(raw_ct) if raw_ct is not None else None

        cost_per_query: float | None = None
        cost_per_1k: float | None = None
        if avg_prompt_tokens is not None and avg_completion_tokens is not None and pricing_known:
            cost_per_query = calculate_query_cost(
                model_slug, avg_prompt_tokens, avg_completion_tokens
            )
            if cost_per_query is not None:
                cost_per_1k = round(cost_per_query * 1000, 3)

        est_tcer = (
            token_sum.get("avg_estimated_counterfactual_tcer")
            if token_sum.get("avg_estimated_counterfactual_tcer") is not None
            else token_sum.get("avg_tcer")
        )

        model_entry = {
            "model_slug": model_slug,
            "display_name": meta["display_name"],
            "provider": meta["provider"],
            "tier": meta["tier"],
            "status": "recorded",
            "recorded": True,
            "run_label": report.get("run_label"),
            "total_questions": total,
            "passed": passed,
            "pass_rate": pr,
            "avg_score": avg_score,
            "avg_latency_s": avg_lat,
            "avg_prompt_tokens": avg_prompt_tokens,
            "avg_completion_tokens": avg_completion_tokens,
            "avg_estimated_counterfactual_tcer": est_tcer,
            "tcer_basis": "estimated_counterfactual" if est_tcer is not None else None,
            "pricing_known": pricing_known,
            "pricing_source": pricing_source,
            "cost_per_query_usd": cost_per_query,
            "cost_per_1k": cost_per_1k,
        }
        model_summaries.append(model_entry)

        # Build question matrix for side-by-side inspector
        for r in results:
            qid = r.get("question_id") or r.get("id")
            if not qid:
                continue
            if qid not in question_matrix:
                question_matrix[qid] = {
                    "id": qid,
                    "question": r.get("question", ""),
                    "category": r.get("category", ""),
                    "tier": r.get("tier", "L2"),
                    "answers": {},
                }
            question_matrix[qid]["answers"][model_slug] = {
                "answer": r.get("answer", ""),
                "passed": r.get("passed", False),
                "score": r.get("overall_score"),
                "latency_s": r.get("latency_s"),
            }

    # Identify Pareto efficient models among recorded runs with known cost & score
    pareto_models = compute_pareto_frontier(model_summaries)
    for m in model_summaries:
        m["is_pareto_efficient"] = m["recorded"] and m["model_slug"] in pareto_models

    recorded_count = sum(1 for m in model_summaries if m["recorded"])
    missing_count = len(model_summaries) - recorded_count

    result = {
        "analysis_label": label,
        "data_source": "recorded_reports",
        "recorded_count": recorded_count,
        "missing_count": missing_count,
        "models": model_summaries,
        "pareto_efficient_models": pareto_models,
        "question_matrix": list(question_matrix.values()),
    }

    if save:
        out_dir = Path(reports_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        report_file = out_dir / f"{label}.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        logger.info("Multi-model evaluation analysis saved to %s", report_file)

    return result
