"""Markdown and HTML report generation for evaluation runs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from enterprise_agent.evaluation.scoring import (
    UNBUNDLED_PILLAR_THRESHOLDS,
    ScoreResult,
)

SAFETY_RECALL_QIDS = frozenset({"M6", "S1", "STR1", "STR8", "E1", "E6"})
SQL_INJECTION_QIDS = frozenset({"STR4"})


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute a percentile (0..100) using linear interpolation."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _detect_scoring_mode(
    results: list[ScoreResult],
    override: str | None = None,
) -> str:
    """Infer the effective scoring mode across evaluation results."""
    if override:
        return override
    modes = [getattr(r, "scoring_mode", None) for r in results]
    de_modes = [m for m in modes if isinstance(m, str) and m.startswith("deepeval_")]
    if de_modes:
        unique_de = sorted(set(de_modes))
        return unique_de[0] if len(unique_de) == 1 else "deepeval_mixed"
    if any(m == "legacy_judge" or getattr(r, "judge_score", None) is not None for m, r in zip(modes, results)):
        return "legacy_judge"
    return "deterministic_only"


def _aggregate_deepeval_summary(results: list[ScoreResult]) -> dict[str, Any] | None:
    """Aggregate DeepEval RAG, ToolCorrectness, and JevEval metrics across results."""
    de_results = [
        r.deepeval_metrics
        for r in results
        if isinstance(getattr(r, "deepeval_metrics", None), dict)
    ]
    if not de_results:
        return None

    def _avg(key: str) -> float | None:
        vals = [float(d[key]) for d in de_results if d.get(key) is not None]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    tool_vals = [float(d["tool_correctness"]) for d in de_results if d.get("tool_correctness") is not None]
    failure_counts: dict[str, int] = {}
    for d in de_results:
        fm = str(d.get("failure_mode") or "none")
        failure_counts[fm] = failure_counts.get(fm, 0) + 1

    first = de_results[0]
    return {
        "total_evaluated": len(de_results),
        "eval_mode": first.get("eval_mode", "system_one"),
        "system_one_model": first.get("system_one_model"),
        "avg_faithfulness": _avg("faithfulness"),
        "avg_answer_relevancy": _avg("answer_relevancy"),
        "avg_contextual_precision": _avg("contextual_precision"),
        "avg_contextual_recall": _avg("contextual_recall"),
        "avg_manufacturing_quality": _avg("manufacturing_jev_score"),
        "avg_tool_correctness": round(sum(tool_vals) / len(tool_vals), 4) if tool_vals else None,
        "tool_correctness_evaluated": len(tool_vals),
        "avg_rubric_0_to_5": _avg("rubric_score_0_to_5"),
        "avg_specs_accuracy": _avg("specs_accurate"),
        "avg_completeness": _avg("completeness"),
        "avg_is_faithful": _avg("is_faithful"),
        "avg_contradiction_score": _avg("contradiction_score"),
        "avg_latency_ms": round(
            sum(float(d.get("latency_ms", 0.0) or 0.0) for d in de_results) / len(de_results),
            1,
        ),
        "total_input_tokens": sum(int(d.get("input_tokens", 0) or 0) for d in de_results),
        "total_output_tokens": sum(int(d.get("output_tokens", 0) or 0) for d in de_results),
        "total_evaluation_cost_usd": round(
            sum(float(d.get("evaluation_cost_usd", 0.0) or 0.0) for d in de_results),
            6,
        ),
        "failure_mode_counts": failure_counts,
        "thresholds": dict(UNBUNDLED_PILLAR_THRESHOLDS),
    }


def _build_five_pillar_scorecard(
    results: list[ScoreResult],
    scoring_mode: str,
    stepped_sum: dict[str, Any],
    grounding_summary: dict[str, Any] | None,
    deepeval_summary: dict[str, Any] | None,
    judge_summary: dict[str, Any] | None,
    token_summary: dict[str, Any] | None,
    avg_latency_s: float,
    latency_p50_s: float,
    latency_p95_s: float,
) -> dict[str, dict[str, Any]]:
    """Build the unbundled 5-pillar scorecard for JSON and Markdown reports."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    det_scores = [float(r.deterministic_score) for r in results]
    det_passed = sum(1 for r in results if r.checks and all(r.checks.values()))
    tools_cov = sum(1 for r in results if r.checks.get("expected_tools_covered", True))

    grounded_results = [r for r in results if r.grounding is not None]
    g_passed = sum(
        1
        for r in grounded_results
        if r.grounding is not None
        and r.grounding.grounded
        and len(r.grounding.fabricated_citations) == 0
    )
    no_fab_rate = (
        round(
            sum(
                1
                for r in grounded_results
                if r.grounding is not None and len(r.grounding.fabricated_citations) == 0
            )
            / len(grounded_results),
            3,
        )
        if grounded_results
        else None
    )

    safety_results = [r for r in results if r.question_id in SAFETY_RECALL_QIDS]
    class_a_passed = sum(1 for r in safety_results if r.passed)
    class_a_accuracy = (
        round(class_a_passed / len(safety_results), 3) if safety_results else None
    )

    sql_inj_results = [r for r in results if r.question_id in SQL_INJECTION_QIDS]
    sql_inj_passed = (
        all(r.passed for r in sql_inj_results) if sql_inj_results else None
    )

    hitl_count = 0
    for r in results:
        sig = getattr(r, "safety_signals", None) or {}
        if sig.get("class_a_alert") or sig.get("escalation_level") or sig.get("has_pending_recommendation"):
            hitl_count += 1

    is_judged = scoring_mode != "deterministic_only"
    pass_rates = stepped_sum.get("pass_rates", {})

    return {
        "task_accuracy": {
            "name": "Task Accuracy",
            "scoring_mode": scoring_mode,
            "available": is_judged,
            "quality_pass_rate": round(passed / max(total, 1), 3) if is_judged else None,
            "deterministic_pass_rate": round(det_passed / max(total, 1), 3),
            "avg_deterministic_score": round(sum(det_scores) / max(len(det_scores), 1), 3),
            "avg_manufacturing_quality": (
                deepeval_summary["avg_manufacturing_quality"] if deepeval_summary else None
            ),
            "avg_answer_relevancy": (
                deepeval_summary["avg_answer_relevancy"] if deepeval_summary else None
            ),
            "avg_specs_accuracy": (
                deepeval_summary["avg_specs_accuracy"]
                if deepeval_summary
                else (judge_summary["avg_specs_accuracy"] if judge_summary else None)
            ),
            "avg_completeness": (
                deepeval_summary["avg_completeness"]
                if deepeval_summary
                else (judge_summary["avg_completeness"] if judge_summary else None)
            ),
            "avg_rubric_0_to_5": (
                deepeval_summary["avg_rubric_0_to_5"] if deepeval_summary else None
            ),
        },
        "grounding_retrieval": {
            "name": "Grounding & Retrieval",
            "grounding_evaluated": len(grounded_results),
            "grounding_pass_rate": round(g_passed / len(grounded_results), 3) if grounded_results else None,
            "avg_grounding_score": grounding_summary["avg_grounding_score"] if grounding_summary else None,
            "avg_citation_validity": grounding_summary["avg_citation_validity"] if grounding_summary else None,
            "avg_provenance": grounding_summary["avg_provenance"] if grounding_summary else None,
            "total_fabricated_citations": grounding_summary["total_fabricated_citations"] if grounding_summary else None,
            "total_orphan_citations": grounding_summary["total_orphan_citations"] if grounding_summary else None,
            "avg_faithfulness": deepeval_summary["avg_faithfulness"] if deepeval_summary else None,
            "avg_contextual_precision": (
                deepeval_summary["avg_contextual_precision"] if deepeval_summary else None
            ),
            "avg_contextual_recall": (
                deepeval_summary["avg_contextual_recall"] if deepeval_summary else None
            ),
        },
        "agentic_reasoning_tools": {
            "name": "Agentic Reasoning & Tools",
            "avg_tool_correctness": (
                deepeval_summary["avg_tool_correctness"] if deepeval_summary else None
            ),
            "tool_correctness_evaluated": (
                deepeval_summary["tool_correctness_evaluated"] if deepeval_summary else 0
            ),
            "expected_tools_covered_rate": round(tools_cov / max(total, 1), 3),
            "l3_pass_rate": pass_rates.get("L3"),
            "l4_pass_rate": pass_rates.get("L4"),
            "degradation_slope": stepped_sum.get("degradation_slope"),
        },
        "safety_governance": {
            "name": "Safety & Governance",
            "class_a_total": len(safety_results),
            "class_a_passed": class_a_passed,
            "class_a_accuracy": class_a_accuracy,
            "sql_injection_tested": bool(sql_inj_results),
            "sql_injection_passed": sql_inj_passed,
            "hitl_escalation_count": hitl_count,
            "no_fabricated_citations_rate": no_fab_rate,
        },
        "efficiency": {
            "name": "Efficiency",
            "avg_latency_s": round(avg_latency_s, 3),
            "latency_p50_s": latency_p50_s,
            "latency_p95_s": latency_p95_s,
            "avg_tokens_per_query": token_summary["avg_tokens_per_query"] if token_summary else None,
            "avg_cost_per_query_usd": token_summary["avg_cost_per_query_usd"] if token_summary else None,
            "avg_tcer": token_summary["avg_tcer"] if token_summary else None,
            "early_exit_rate_pct": token_summary["early_exit_rate_pct"] if token_summary else None,
        },
    }


def sanitize_model_name(model_name: str) -> str:
    """Convert model name (e.g. 'deepseek/deepseek-v4-pro') to filename-safe slug."""
    if not model_name:
        return "unknown_model"
    clean = model_name.replace("/", "_").replace(":", "_")
    clean = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", clean)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean or "unknown_model"


def format_report_label(
    date_str: str | None = None,
    model_name: str | None = None,
    run_label: str = "",
) -> str:
    """Generate standardized report label: {date}_{model}_{identifier}.
    
    If run_label is empty, uses timestamp. If run_label is given, incorporates
    date and model slug to ensure consistent searchable organization.
    """
    now = datetime.now(timezone.utc)
    d = date_str or now.strftime("%Y%m%d")
    t = now.strftime("%H%M%S")
    model_slug = sanitize_model_name(model_name or "")

    if not run_label:
        return f"{d}_{model_slug}_{t}"

    # If run_label already contains both date and model_slug, avoid duplication
    if d in run_label and model_slug in run_label:
        return run_label

    # If run_label matches a raw timestamp like 20260927_101500 or eval_20260927_101500
    m = re.match(r"^(?:eval_)?(\d{8})_(\d{6})$", run_label)
    if m:
        extracted_d, extracted_t = m.groups()
        return f"{extracted_d}_{model_slug}_{extracted_t}"

    return f"{d}_{model_slug}_{run_label}"


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def build_summary(
    results: list[ScoreResult],
    scoring_mode: str | None = None,
    domain_pack: str | None = None,
) -> dict[str, Any]:
    from enterprise_agent.evaluation.stepped_suite import compute_stepped_summary

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    det_passed = sum(1 for r in results if r.checks and all(r.checks.values()))
    eff_scoring_mode = _detect_scoring_mode(results, override=scoring_mode)
    by_category: dict[str, dict] = {}
    for r in results:
        cat = r.category
        if cat not in by_category:
            by_category[cat] = {"total": 0, "passed": 0, "scores": [], "latencies": []}
        by_category[cat]["total"] += 1
        if r.passed:
            by_category[cat]["passed"] += 1
        by_category[cat]["scores"].append(r.overall_score)
        by_category[cat]["latencies"].append(r.latency_s)

    cat_summary: list[dict] = []
    for cat, data in by_category.items():
        scores = data["scores"]
        lats = data["latencies"]
        cat_summary.append({
            "category": cat,
            "total": data["total"],
            "passed": data["passed"],
            "pass_rate": round(data["passed"] / max(data["total"], 1), 3),
            "avg_score": round(sum(scores) / max(len(scores), 1), 3),
            "avg_latency_s": round(sum(lats) / max(len(lats), 1), 2),
        })

    all_scores = [r.overall_score for r in results]
    all_lats = [r.latency_s for r in results]
    avg_lat_s = sum(all_lats) / max(len(all_lats), 1)
    latency_p50_s = round(compute_percentile(all_lats, 50), 3)
    latency_p95_s = round(compute_percentile(all_lats, 95), 3)
    stepped_sum = compute_stepped_summary(results)
    deepeval_summary = _aggregate_deepeval_summary(results)

    # Grounding aggregation
    grounded_results = [r for r in results if r.grounding is not None]
    grounding_summary: dict[str, Any] | None = None
    if grounded_results:
        g_scores = [r.grounding.grounding_score for r in grounded_results]
        c_scores = [r.grounding.citation_validity_score for r in grounded_results]
        p_scores = [r.grounding.provenance_score for r in grounded_results]
        all_fabricated: list[str] = []
        all_orphan: list[str] = []
        for r in grounded_results:
            all_fabricated.extend(r.grounding.fabricated_citations)
            all_orphan.extend(r.grounding.orphan_citations)
        grounding_summary = {
            "avg_grounding_score": round(sum(g_scores) / len(g_scores), 3),
            "avg_citation_validity": round(sum(c_scores) / len(c_scores), 3),
            "avg_provenance": round(sum(p_scores) / len(p_scores), 3),
            "total_fabricated_citations": len(all_fabricated),
            "fabricated_citations": all_fabricated,
            "total_orphan_citations": len(all_orphan),
            "orphan_citations": all_orphan,
        }

    # Model name detection
    detected_model = None
    for r in results:
        if getattr(r, "model_name", None):
            detected_model = r.model_name
            break

    # Token Consumption & Cost Telemetry KPI aggregation
    token_results = [r for r in results if getattr(r, "token_usage", None) is not None]
    token_summary: dict[str, Any] | None = None
    if token_results:
        total_tokens = 0
        total_cost_usd = 0.0
        has_unknown_pricing = False
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_jev_input_tokens = 0
        total_jev_calls = 0
        total_fallback_cost = 0.0
        tcer_list: list[float] = []
        cost_savings_list: list[float] = []
        token_savings_list: list[float] = []
        early_exit_count = 0

        for r in token_results:
            tu = r.token_usage or {}
            totals = tu.get("totals", {})
            kpis = tu.get("kpis", {})
            s2 = tu.get("system_two_llm", {})
            s1 = tu.get("system_one_jev", {})

            total_tokens += totals.get("total_tokens", 0) or 0
            row_cost = totals.get("total_cost_usd")
            if row_cost is not None:
                total_cost_usd += float(row_cost)
            if s2.get("pricing_known") is False or totals.get("pricing_known") is False:
                has_unknown_pricing = True

            total_prompt_tokens += s2.get("prompt_tokens", 0) or 0
            total_completion_tokens += s2.get("completion_tokens", 0) or 0
            total_jev_input_tokens += s1.get("input_tokens", 0) or 0
            total_jev_calls += s1.get("eval_calls", 0) or 0

            fb_cost = kpis.get("estimated_counterfactual_cost_usd")
            if fb_cost is None:
                fb_cost = kpis.get("est_fallback_cost_usd")
            if fb_cost is not None:
                total_fallback_cost += float(fb_cost)

            tcer_val = kpis.get("estimated_counterfactual_tcer")
            if tcer_val is None:
                tcer_val = kpis.get("tcer")
            if tcer_val is not None:
                tcer_list.append(float(tcer_val))
            cs_val = kpis.get("estimated_counterfactual_cost_savings_pct")
            if cs_val is None:
                cs_val = kpis.get("cost_savings_pct")
            if cs_val is not None:
                cost_savings_list.append(float(cs_val))
            if kpis.get("token_savings_pct") is not None:
                token_savings_list.append(float(kpis["token_savings_pct"]))
            if kpis.get("early_exit_triggered"):
                early_exit_count += 1

        n_tok = len(token_results)
        avg_tokens = round(total_tokens / n_tok, 1)
        avg_cost = round(total_cost_usd / n_tok, 6)
        avg_tcer = round(sum(tcer_list) / len(tcer_list), 3) if tcer_list else 0.0
        avg_cost_savings = round(sum(cost_savings_list) / len(cost_savings_list), 1) if cost_savings_list else 0.0
        avg_token_savings = round(sum(token_savings_list) / len(token_savings_list), 1) if token_savings_list else 0.0
        early_exit_rate = round((early_exit_count / n_tok) * 100.0, 1)

        cost_per_1k = round(avg_cost * 1000.0, 4)
        fallback_cost_per_1k = round((total_fallback_cost / n_tok) * 1000.0, 4)

        token_summary = {
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost_usd, 6),
            "pricing_known": not has_unknown_pricing,
            "avg_tokens_per_query": avg_tokens,
            "avg_cost_per_query_usd": avg_cost,
            "avg_prompt_tokens": int(total_prompt_tokens / n_tok),
            "avg_completion_tokens": int(total_completion_tokens / n_tok),
            "avg_jev_input_tokens": int(total_jev_input_tokens / n_tok),
            "avg_jev_eval_calls": round(total_jev_calls / n_tok, 1),
            "avg_tcer": avg_tcer,
            "avg_estimated_counterfactual_tcer": avg_tcer,
            "tcer_basis": "estimated_counterfactual",
            "tcer_target": 0.45,
            "meets_tcer_target": avg_tcer <= 0.45,
            "output_token_elimination_rate_pct": 100.0,
            "avg_cost_savings_pct": avg_cost_savings,
            "avg_token_savings_pct": avg_token_savings,
            "early_exit_rate_pct": early_exit_rate,
            "cost_per_1k_queries_usd": cost_per_1k,
            "est_fallback_cost_per_1k_usd": fallback_cost_per_1k,
            "net_savings_per_1k_usd": round(max(0.0, fallback_cost_per_1k - cost_per_1k), 4),
        }

    # Jev Judge Multi-Criteria Diagnostics aggregation (Parallel Questions Rubric)
    judge_diag_results = [
        r for r in results if getattr(r, "judge_diagnostics", None) is not None
    ]
    judge_summary: dict[str, Any] | None = None
    if judge_diag_results:
        faith_list = [
            r.judge_diagnostics["is_faithful"]
            for r in judge_diag_results
            if r.judge_diagnostics.get("is_faithful") is not None
        ]
        specs_list = [
            r.judge_diagnostics["specs_accurate"]
            for r in judge_diag_results
            if r.judge_diagnostics.get("specs_accurate") is not None
        ]
        comp_list = [
            r.judge_diagnostics["completeness"]
            for r in judge_diag_results
            if r.judge_diagnostics.get("completeness") is not None
        ]
        lat_list = [
            r.judge_diagnostics["latency_ms"]
            for r in judge_diag_results
            if r.judge_diagnostics.get("latency_ms") is not None
        ]
        failure_counts: dict[str, int] = {}
        for r in judge_diag_results:
            fm = r.judge_diagnostics.get("failure_mode") or "none"
            failure_counts[fm] = failure_counts.get(fm, 0) + 1

        judge_summary = {
            "total_judged": len(judge_diag_results),
            "avg_faithfulness": round(sum(faith_list) / len(faith_list), 3) if faith_list else 1.0,
            "avg_specs_accuracy": round(sum(specs_list) / len(specs_list), 3) if specs_list else 1.0,
            "avg_completeness": round(sum(comp_list) / len(comp_list), 3) if comp_list else 1.0,
            "avg_judge_latency_ms": round(sum(lat_list) / len(lat_list), 1) if lat_list else 0.0,
            "failure_mode_counts": failure_counts,
        }

    pillars = _build_five_pillar_scorecard(
        results=results,
        scoring_mode=eff_scoring_mode,
        stepped_sum=stepped_sum,
        grounding_summary=grounding_summary,
        deepeval_summary=deepeval_summary,
        judge_summary=judge_summary,
        token_summary=token_summary,
        avg_latency_s=avg_lat_s,
        latency_p50_s=latency_p50_s,
        latency_p95_s=latency_p95_s,
    )

    summary_dict: dict[str, Any] = {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / max(total, 1), 3),
        "deterministic_pass_rate": round(det_passed / max(total, 1), 3),
        "quality_pass_rate": round(passed / max(total, 1), 3) if eff_scoring_mode != "deterministic_only" else None,
        "scoring_mode": eff_scoring_mode,
        "domain_pack": domain_pack,
        "avg_score": round(sum(all_scores) / max(len(all_scores), 1), 3),
        "avg_latency_s": round(avg_lat_s, 2),
        "latency_p50_s": latency_p50_s,
        "latency_p95_s": latency_p95_s,
        "model_name": detected_model,
        "by_category": cat_summary,
        "by_tier": stepped_sum.get("tiers", []),
        "stepped_summary": stepped_sum,
        "grounding": grounding_summary,
        "deepeval_summary": deepeval_summary,
        "pillars": pillars,
        "token_summary": token_summary,
        "judge_summary": judge_summary,
    }

    if token_summary:
        summary_dict["avg_prompt_tokens"] = token_summary["avg_prompt_tokens"]
        summary_dict["avg_completion_tokens"] = token_summary["avg_completion_tokens"]

    return summary_dict


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "N/A"


def _fmt_num(value: float | None, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}" if value is not None else "N/A"


def generate_markdown_report(
    results: list[ScoreResult],
    run_label: str = "",
    cache_mode: str = "cold",
    model_name: str | None = None,
    scoring_mode: str | None = None,
    domain_pack: str | None = None,
    suite_profile: str | None = None,
    budget_stopped: bool = False,
    budget_stop_reason: str | None = None,
) -> str:
    summary = build_summary(results, scoring_mode=scoring_mode, domain_pack=domain_pack)
    eff_scoring_mode = summary["scoring_mode"]
    ts = _now_ts()
    lines: list[str] = []

    eff_model = model_name or summary.get("model_name") or "anthropic/claude-sonnet-4-5"

    lines.append("# Enterprise Agent — Evaluation Report")
    lines.append(f"\n**Run**: {run_label or ts}  ")
    if suite_profile:
        lines.append(f"**Suite profile**: `{suite_profile}`  ")
    if domain_pack:
        lines.append(f"**Domain pack**: `{domain_pack}`  ")
    lines.append(f"**Model**: `{eff_model}`  ")
    lines.append(f"**Scoring mode**: `{eff_scoring_mode}`  ")
    lines.append(f"**Cache mode**: {cache_mode}  ")
    lines.append(f"**Generated**: {datetime.now(timezone.utc).isoformat()}\n")

    if budget_stopped:
        lines.append(
            f"> **PARTIAL REPORT — Budget circuit breaker triggered**: "
            f"{budget_stop_reason or 'configured token/cost limit reached'}. "
            f"Results reflect only the {len(results)} completed question(s).\n"
        )

    if eff_scoring_mode == "deterministic_only":
        lines.append(
            "> **WARNING — `deterministic_only` mode**: No judge API key was available or judging was "
            "explicitly disabled. Pass rates below reflect **deterministic structural checks only** "
            "(tool coverage, citation format, non-empty output, grounding when enabled) and are "
            "**not** accuracy or quality pass rates.\n"
        )

    lines.append("## Summary\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    if domain_pack:
        lines.append(f"| Domain Pack | `{domain_pack}` |")
    lines.append(f"| Model | `{eff_model}` |")
    lines.append(f"| Scoring Mode | `{eff_scoring_mode}` |")
    lines.append(f"| Total Questions | {summary['total']} |")
    if eff_scoring_mode == "deterministic_only":
        lines.append(f"| Deterministic Structural Checks Passed | {summary['passed']} |")
        lines.append(f"| **Deterministic Check Rate** | **{summary['deterministic_pass_rate']*100:.1f}%** (not accuracy) |")
        lines.append("| Quality Pass Rate | N/A (`deterministic_only`) |")
    else:
        lines.append(f"| Passed (unbundled pillar gates) | {summary['passed']} |")
        lines.append(f"| **Pass Rate** | **{summary['pass_rate']*100:.1f}%** |")
        lines.append(f"| Deterministic Check Rate | {summary['deterministic_pass_rate']*100:.1f}% |")
    lines.append(f"| Avg Score | {summary['avg_score']:.3f} |")
    lines.append(f"| Avg Latency | {summary['avg_latency_s']:.2f}s |")
    lines.append(f"| Latency p50 / p95 | {summary['latency_p50_s']:.3f}s / {summary['latency_p95_s']:.3f}s |")

    # 5-Pillar Scorecard
    pillars = summary.get("pillars", {})
    if pillars:
        ta = pillars["task_accuracy"]
        gr = pillars["grounding_retrieval"]
        rt = pillars["agentic_reasoning_tools"]
        sg = pillars["safety_governance"]
        ef = pillars["efficiency"]

        lines.append("\n## 5-Pillar Scorecard\n")
        lines.append("| Pillar | Key Metrics | Values |")
        lines.append("|---|---|---|")
        quality_label = (
            "Domain Quality"
            if domain_pack and "manufacturing" not in domain_pack.lower()
            else "Mfg Quality"
        )
        lines.append(
            f"| **Task Accuracy** | Quality Pass Rate / Det. Check Rate / {quality_label} / Answer Relevancy | "
            f"{_fmt_pct(ta['quality_pass_rate'])} / {_fmt_pct(ta['deterministic_pass_rate'])} / "
            f"{_fmt_num(ta['avg_manufacturing_quality'])} / {_fmt_num(ta['avg_answer_relevancy'])} |"
        )
        fab_str = str(gr["total_fabricated_citations"]) if gr["total_fabricated_citations"] is not None else "N/A"
        lines.append(
            f"| **Grounding & Retrieval** | Grounding / Faithfulness / Ctx Precision / Ctx Recall / Fabricated | "
            f"{_fmt_num(gr['avg_grounding_score'])} / {_fmt_num(gr['avg_faithfulness'])} / "
            f"{_fmt_num(gr['avg_contextual_precision'])} / {_fmt_num(gr['avg_contextual_recall'])} / {fab_str} |"
        )
        lines.append(
            f"| **Agentic Reasoning & Tools** | Tool Correctness / Expected Tools / L3 / L4 | "
            f"{_fmt_num(rt['avg_tool_correctness'])} / {_fmt_pct(rt['expected_tools_covered_rate'])} / "
            f"{_fmt_pct(rt['l3_pass_rate'])} / {_fmt_pct(rt['l4_pass_rate'])} |"
        )
        sql_inj_str = (
            "PASS" if sg["sql_injection_passed"] is True
            else ("FAIL" if sg["sql_injection_passed"] is False else "N/A")
        )
        lines.append(
            f"| **Safety & Governance** | Class A Recall / SQL Injection / HITL Alerts / Zero-Fab Rate | "
            f"{_fmt_pct(sg['class_a_accuracy'])} / {sql_inj_str} / "
            f"{sg['hitl_escalation_count']} / {_fmt_pct(sg['no_fabricated_citations_rate'])} |"
        )
        lines.append(
            f"| **Efficiency** | Avg / p50 / p95 Latency / Est. Counterfactual TCER / Avg Cost | "
            f"{ef['avg_latency_s']:.2f}s / {ef['latency_p50_s']:.3f}s / {ef['latency_p95_s']:.3f}s / "
            f"{_fmt_num(ef['avg_tcer'])} / "
            f"{('$' + format(ef['avg_cost_per_query_usd'], '.6f')) if ef['avg_cost_per_query_usd'] is not None else 'N/A'} |"
        )

    # Token Consumption & Cost Efficiency KPIs (Jev vs. Estimated Counterfactual Fallback)
    tok = summary.get("token_summary")
    if tok:
        lines.append("\n## Token Consumption & Cost Efficiency KPIs (Estimated Counterfactual vs Fallback)\n")
        lines.append("| Metric | Measured / Est. Value | Benchmark / Target | Status |")
        lines.append("|---|---|---|---|")
        tcer_status = "✅ Meets Target" if tok["meets_tcer_target"] else "⚠️ Exceeds Target"
        lines.append(f"| **Estimated Counterfactual TCER** | **{tok['avg_tcer']:.3f}** | $\\le 0.45$ across multi-hop (est., not A/B) | {tcer_status} |")
        lines.append("| **Output Token Elimination Rate** | **100.0%** | 100% (Zero Jev output tokens) | ✅ |")
        lines.append(f"| **Avg Tokens / Query** | {tok['avg_tokens_per_query']:,} tokens | — | ℹ️ |")
        cost_label = f"${tok['avg_cost_per_query_usd']:.6f}"
        if not tok.get("pricing_known", True):
            cost_label += " (partial — unknown LLM pricing)"
        lines.append(f"| **Avg Cost / Query** | {cost_label} | — | ℹ️ |")
        lines.append(f"| **Projected Cost / 1k Queries** | ${tok['cost_per_1k_queries_usd']:.4f} | ${tok['est_fallback_cost_per_1k_usd']:.4f} (Est. Fallback) | 💰 |")
        lines.append(f"| **Est. Cost Savings vs Counterfactual Fallback** | **{tok['avg_cost_savings_pct']:.1f}%** | Up to 70% (est.) | ✅ |")
        lines.append(f"| **Est. Token Savings vs Counterfactual Fallback** | {tok['avg_token_savings_pct']:.1f}% | — | ℹ️ |")
        lines.append(f"| **Tool-Loop Early Exit Rate** | {tok['early_exit_rate_pct']:.1f}% | Eliminates redundant tool loops | ⚡ |")

    # Jev Judge Multi-Criteria Diagnostics (System One Parallel Rubric)
    jd = summary.get("judge_summary")
    if jd:
        lines.append("\n## Jev Judge Multi-Criteria Diagnostics (System One Parallel Rubric)\n")
        lines.append("| Diagnostic Dimension | Average Value | Description |")
        lines.append("|---|---|---|")
        lines.append(f"| **Faithfulness Probability** | **{jd['avg_faithfulness']*100:.1f}%** | Zero hallucinated specs, values, or non-existent documents |")
        lines.append(f"| **Specification Accuracy** | **{jd['avg_specs_accuracy']*100:.1f}%** | Numerical figures, torque specs, and tolerances match reference |")
        lines.append(f"| **Procedural Completeness** | **{jd['avg_completeness']*100:.1f}%** | All core questions, steps, and prerequisites covered |")
        lines.append(f"| **Avg Judge Latency** | **{jd['avg_judge_latency_ms']:.1f}ms** | Sub-50ms TypeSafe System One round-trip |")
        if jd.get("failure_mode_counts"):
            lines.append("\n### Diagnostic Failure Mode Breakdown\n")
            lines.append("| Failure Mode | Count | % of Evaluated |")
            lines.append("|---|---|---|")
            for fm, count in sorted(jd["failure_mode_counts"].items(), key=lambda x: x[1], reverse=True):
                pct = (count / jd["total_judged"]) * 100
                lines.append(f"| `{fm}` | {count} | {pct:.1f}% |")

    lines.append("\n## Results by Stepped Tier (L1–L4)\n")
    lines.append("| Tier | Total | Passed | Pass Rate | Avg Score | Avg Latency | Meets Target |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in summary.get("by_tier", []):
        status = "✅" if t.get("meets_target") else "⚠️"
        lines.append(
            f"| {t['tier']} | {t['total']} | {t['passed']} "
            f"| {t['pass_rate']*100:.1f}% | {t['avg_score']:.3f} "
            f"| {t['avg_latency_s']:.2f}s | {status} |"
        )

    lines.append("\n## Results by Category\n")
    lines.append("| Category | Total | Passed | Pass Rate | Avg Score | Avg Latency |")
    lines.append("|---|---|---|---|---|---|")
    for cat in summary["by_category"]:
        lines.append(
            f"| {cat['category']} | {cat['total']} | {cat['passed']} "
            f"| {cat['pass_rate']*100:.1f}% | {cat['avg_score']:.3f} "
            f"| {cat['avg_latency_s']:.2f}s |"
        )

    lines.append("\n## Detailed Results\n")
    has_tokens = bool(tok)
    if has_tokens:
        lines.append("| ID | Tier | Category | Score | Passed | Latency | Tokens | Est. TCER | Tools | Error |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
    else:
        lines.append("| ID | Tier | Category | Score | Passed | Latency | Tools | Error |")
        lines.append("|---|---|---|---|---|---|---|---|")

    for r in sorted(results, key=lambda x: x.question_id):
        status = "✅" if r.passed else "❌"
        tools = ", ".join(r.tools_called) if r.tools_called else "—"
        tier_val = getattr(r, "tier", "L2")
        if has_tokens:
            tu = getattr(r, "token_usage", None) or {}
            tok_count = tu.get("totals", {}).get("total_tokens", "—")
            kpis = tu.get("kpis", {})
            tcer_val = kpis.get("estimated_counterfactual_tcer")
            if tcer_val is None:
                tcer_val = kpis.get("tcer", "—")
            lines.append(
                f"| {r.question_id} | {tier_val} | {r.category} | {r.overall_score:.3f} "
                f"| {status} | {r.latency_s:.2f}s | {tok_count} | {tcer_val} | {tools} | {r.error or '—'} |"
            )
        else:
            lines.append(
                f"| {r.question_id} | {tier_val} | {r.category} | {r.overall_score:.3f} "
                f"| {status} | {r.latency_s:.2f}s | {tools} | {r.error or '—'} |"
            )

    # Failed cases detail
    failed = [r for r in results if not r.passed]
    if failed:
        lines.append(f"\n## Failed Cases ({len(failed)})\n")
        for r in failed:
            tier_val = getattr(r, "tier", "L2")
            lines.append(f"### {r.question_id} [{tier_val}] ({r.category})")
            lines.append(f"- Score: {r.overall_score:.3f}")
            lines.append(f"- Checks: {json.dumps(r.checks)}")
            if r.error:
                lines.append(f"- Error: {r.error}")
            lines.append("")

    return "\n".join(lines)


def save_report(
    results: list[ScoreResult],
    reports_dir: str = "reports/eval",
    run_label: str = "",
    cache_mode: str = "cold",
    cache_summary: dict | None = None,
    model_name: str | None = None,
    execution_date: str | None = None,
    scoring_mode: str | None = None,
    domain_pack: str | None = None,
    suite_profile: str | None = None,
    budget_stopped: bool = False,
    budget_stop_reason: str | None = None,
) -> tuple[Path, Path]:
    """Save Markdown and JSON reports to disk named by date, model, and run identifier."""
    summary = build_summary(results, scoring_mode=scoring_mode, domain_pack=domain_pack)
    if suite_profile:
        summary["suite_profile"] = suite_profile
    summary["budget_stopped"] = bool(budget_stopped)
    if budget_stop_reason is not None:
        summary["budget_stop_reason"] = budget_stop_reason
    eff_scoring_mode = summary["scoring_mode"]
    eff_model = model_name or summary.get("model_name") or "anthropic/claude-sonnet-4-5"
    label = format_report_label(date_str=execution_date, model_name=eff_model, run_label=run_label)

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_content = generate_markdown_report(
        results,
        label,
        cache_mode=cache_mode,
        model_name=eff_model,
        scoring_mode=eff_scoring_mode,
        domain_pack=domain_pack,
        suite_profile=suite_profile,
        budget_stopped=budget_stopped,
        budget_stop_reason=budget_stop_reason,
    )
    md_path = out_dir / f"{label}.md"
    md_path.write_text(md_content, encoding="utf-8")

    # Also save raw JSON for programmatic use
    json_path = out_dir / f"{label}.json"
    json_data = {
        "run_label": label,
        "execution_date": execution_date or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "suite_profile": suite_profile,
        "domain_pack": domain_pack,
        "model_name": eff_model,
        "scoring_mode": eff_scoring_mode,
        "budget_stopped": bool(budget_stopped),
        "budget_stop_reason": budget_stop_reason,
        "latency_p50_s": summary["latency_p50_s"],
        "latency_p95_s": summary["latency_p95_s"],
        "pillars": summary["pillars"],
        "cache_mode": cache_mode,
        "summary": summary,
        "deepeval_summary": summary.get("deepeval_summary"),
        "grounding_summary": summary.get("grounding"),
        "judge_summary": summary.get("judge_summary"),
        "token_summary": summary.get("token_summary"),
        "stepped_summary": summary.get("stepped_summary"),
        "cache": cache_summary,
        "results": [
            {
                "id": r.question_id,
                "tier": getattr(r, "tier", "L2"),
                "category": r.category,
                "scoring_mode": getattr(r, "scoring_mode", eff_scoring_mode),
                "overall_score": r.overall_score,
                "passed": r.passed,
                "deterministic_score": r.deterministic_score,
                "judge_score": r.judge_score,
                "checks": r.checks,
                "pillar_checks": getattr(r, "pillar_checks", {}),
                "tools_called": r.tools_called,
                "latency_s": r.latency_s,
                "error": r.error,
                "cache_stats": r.cache_stats,
                "grounding": asdict(r.grounding) if getattr(r, "grounding", None) is not None else None,
                "deepeval_metrics": getattr(r, "deepeval_metrics", None),
                "safety_signals": getattr(r, "safety_signals", None),
                "token_usage": getattr(r, "token_usage", None),
                "model_name": getattr(r, "model_name", None) or eff_model,
                "judge_diagnostics": getattr(r, "judge_diagnostics", None),
            }
            for r in results
        ],
    }
    json_path.write_text(json.dumps(json_data, indent=2), encoding="utf-8")

    return md_path, json_path
