"""Hybrid deterministic + LLM-as-judge scoring for evaluation."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from enterprise_agent.evaluation.grounding import GroundingResult

PASS_THRESHOLD = 0.70

UNBUNDLED_PILLAR_THRESHOLDS: dict[str, float] = {
    "manufacturing_quality": 0.75,
    "answer_relevancy": 0.80,
    "faithfulness": 0.85,
    "contextual_precision": 0.70,
    "contextual_recall": 0.70,
    "tool_correctness": 1.0,
    "grounding_score": 0.85,
}


@dataclass(frozen=True)
class ScoreResult:
    question_id: str
    category: str
    checks: dict[str, bool]
    deterministic_score: float
    judge_score: int | None
    overall_score: float
    passed: bool
    tools_called: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    error: str | None = None
    cache_stats: dict | None = None  # per-layer hit/miss/ms when cache hot
    tier: str = "L2"
    grounding: GroundingResult | None = None
    token_usage: dict[str, Any] | None = None
    model_name: str | None = None
    judge_diagnostics: dict[str, Any] | None = None
    scoring_mode: str = "deterministic_only"
    deepeval_metrics: dict[str, Any] | None = None
    pillar_checks: dict[str, bool] = field(default_factory=dict)
    safety_signals: dict[str, Any] | None = None


def _parsed_tool_payloads(tool_outputs: list[str] | None) -> list[dict]:
    payloads: list[dict] = []
    for output in tool_outputs or []:
        try:
            p = json.loads(output)
            if isinstance(p, dict):
                payloads.append(p)
        except (TypeError, ValueError):
            pass
    return payloads


def _has_sql_tool_output(tool_outputs: list[str] | None) -> bool:
    for p in _parsed_tool_payloads(tool_outputs):
        if "query" in p and "rows" in p:
            return True
    return False


def _has_document_tool_output(tool_outputs: list[str] | None) -> bool:
    for p in _parsed_tool_payloads(tool_outputs):
        refs = p.get("references")
        if isinstance(refs, list) and refs:
            return True
        results = p.get("results")
        if isinstance(results, list):
            for r in results:
                if isinstance(r, dict) and r.get("doc_id"):
                    return True
    return False


def _check_source_doc_cited(
    answer: str, source_docs: list[str]
) -> bool:
    """Check if at least one expected source doc ID appears in the answer."""
    if not source_docs:
        return True   # no expectation set
    answer_lower = answer.lower()
    return any(doc.lower() in answer_lower for doc in source_docs)


def deterministic_checks(
    answer: str,
    expected_tools: set[str],
    tools_called: list[str],
    source_docs: list[str],
    tool_outputs: list[str] | None = None,
    requires_sql: bool = False,
    grounding: GroundingResult | None = None,
) -> dict[str, bool]:
    lowered = answer.lower()
    checks: dict[str, bool] = {}

    # 1. Expected tools were called
    checks["expected_tools_covered"] = expected_tools.issubset(set(tools_called))

    # 2. SQL tool produced evidence (only if question requires SQL)
    if requires_sql:
        checks["has_sql_source"] = (
            "sql:" in lowered
            or "database" in lowered
            or "table" in lowered
            or "nga" in lowered
            or _has_sql_tool_output(tool_outputs)
        )

    # 3. Document tool produced evidence (only if source_docs specified)
    if source_docs:
        checks["has_doc_source"] = (
            _has_document_tool_output(tool_outputs)
            or _check_source_doc_cited(answer, source_docs)
        )

    # 4. Answer is not empty
    checks["non_empty_answer"] = len(answer.strip()) > 20

    # 5. Grounding validity (when grounding evaluation was performed)
    if grounding is not None:
        checks["grounding_valid"] = grounding.grounded
        checks["no_fabricated_citations"] = len(grounding.fabricated_citations) == 0

    return checks


def evaluate_pillar_checks(
    det_checks: dict[str, bool],
    grounding: GroundingResult | None = None,
    deepeval_metrics: dict[str, Any] | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, bool]:
    """Compute unbundled pass/fail checks across deterministic, grounding, and DeepEval pillars.

    Unlike a single `(deterministic + mfg_score) / 2` average, every pillar check
    must independently pass so poor faithfulness, relevancy, tool usage, or
    fabricated citations cannot be masked by other metrics.
    """
    thr = {**UNBUNDLED_PILLAR_THRESHOLDS, **(thresholds or {})}
    checks = dict(det_checks)

    if grounding is not None:
        checks["grounding_valid"] = bool(
            grounding.grounded and grounding.grounding_score >= thr["grounding_score"]
        )
        checks["no_fabricated_citations"] = len(grounding.fabricated_citations) == 0

    if deepeval_metrics is not None:
        mfg_score = deepeval_metrics.get("manufacturing_jev_score")
        if mfg_score is not None:
            checks["manufacturing_quality"] = float(mfg_score) >= thr["manufacturing_quality"]

        rel_score = deepeval_metrics.get("answer_relevancy")
        if rel_score is not None:
            checks["answer_relevancy"] = float(rel_score) >= thr["answer_relevancy"]

        faith_score = deepeval_metrics.get("faithfulness")
        if faith_score is not None:
            checks["faithfulness"] = float(faith_score) >= thr["faithfulness"]

        tool_corr = deepeval_metrics.get("tool_correctness")
        if tool_corr is not None:
            checks["tool_correctness"] = float(tool_corr) >= thr["tool_correctness"]
        else:
            checks["tool_correctness"] = True

    return checks


def _normalize_deepeval_payload(deepeval_result: Any) -> dict[str, Any]:
    """Convert a `DeepEvalCaseResult` or dict into a JSON-serializable metric dictionary."""
    if isinstance(deepeval_result, dict):
        data = dict(deepeval_result)
    elif hasattr(deepeval_result, "as_dict"):
        data = dict(deepeval_result.as_dict())
    else:
        data = dict(vars(deepeval_result))

    return {
        "eval_mode": data.get("eval_mode", "system_one"),
        "system_one_model": data.get("system_one_model"),
        "faithfulness": data.get("faithfulness"),
        "answer_relevancy": data.get("answer_relevancy"),
        "contextual_precision": data.get("contextual_precision"),
        "contextual_recall": data.get("contextual_recall"),
        "tool_correctness": data.get("tool_correctness"),
        "manufacturing_jev_score": data.get("manufacturing_jev_score"),
        "rubric_score_normalized": data.get("rubric_score_normalized"),
        "rubric_score_0_to_5": data.get("rubric_score_0_to_5"),
        "is_faithful": data.get("is_faithful"),
        "specs_accurate": data.get("specs_accurate"),
        "completeness": data.get("completeness"),
        "failure_mode": data.get("failure_mode"),
        "failure_mode_probabilities": data.get("failure_mode_probabilities") or {},
        "contradiction_score": data.get("contradiction_score"),
        "min_confidence": data.get("min_confidence"),
        "metric_confidences": data.get("metric_confidences") or {},
        "reasons": data.get("reasons") or {},
        "fallback_reasons": data.get("fallback_reasons") or {},
        "latency_ms": data.get("latency_ms", 0.0),
        "input_tokens": data.get("input_tokens", 0),
        "output_tokens": data.get("output_tokens", 0),
        "evaluation_cost_usd": data.get("evaluation_cost_usd", 0.0),
    }


def score_answer(
    answer: str,
    golden: str,
    expected_tools: set[str],
    tools_called: list[str],
    source_docs: list[str],
    question_id: str,
    category: str,
    tool_outputs: list[str] | None = None,
    requires_sql: bool = False,
    judge: Callable[[str, str], int] | None = None,
    latency_s: float = 0.0,
    error: str | None = None,
    cache_stats: dict | None = None,
    tier: str = "L2",
    grounding: GroundingResult | None = None,
    token_usage: dict[str, Any] | None = None,
    model_name: str | None = None,
    deepeval_result: Any | None = None,
    scoring_mode: str | None = None,
    pillar_thresholds: dict[str, float] | None = None,
    safety_signals: dict[str, Any] | None = None,
) -> ScoreResult:
    checks = deterministic_checks(
        answer, expected_tools, tools_called, source_docs,
        tool_outputs, requires_sql, grounding=grounding,
    )
    deterministic_score = sum(1 for v in checks.values() if v) / max(len(checks), 1)

    judge_score: int | None = None
    judge_diag: dict[str, Any] | None = None
    deepeval_metrics: dict[str, Any] | None = None
    resolved_scoring_mode = scoring_mode or "deterministic_only"
    pillar_checks: dict[str, bool] = {}

    if deepeval_result is not None and not error:
        deepeval_metrics = _normalize_deepeval_payload(deepeval_result)
        de_mode = str(deepeval_metrics.get("eval_mode") or "system_one")
        resolved_scoring_mode = scoring_mode or f"deepeval_{de_mode}"
        rubric_5 = deepeval_metrics.get("rubric_score_0_to_5")
        if rubric_5 is not None:
            judge_score = int(rubric_5)
        judge_diag = {
            "is_faithful": deepeval_metrics.get("is_faithful"),
            "specs_accurate": deepeval_metrics.get("specs_accurate"),
            "completeness": deepeval_metrics.get("completeness"),
            "failure_mode": deepeval_metrics.get("failure_mode") or "none",
            "latency_ms": deepeval_metrics.get("latency_ms", 0.0),
            "eval_mode": de_mode,
            "system_one_model": deepeval_metrics.get("system_one_model"),
        }
        pillar_checks = evaluate_pillar_checks(
            det_checks=checks,
            grounding=grounding,
            deepeval_metrics=deepeval_metrics,
            thresholds=pillar_thresholds,
        )
        overall = float(deepeval_metrics.get("manufacturing_jev_score") or 0.0)
        passed = all(pillar_checks.values())
    elif judge is not None and not error:
        resolved_scoring_mode = scoring_mode or "legacy_judge"
        try:
            raw_judge = judge(answer, golden)
            judge_score = int(raw_judge)
            if hasattr(raw_judge, "diagnostics") and raw_judge.diagnostics:
                judge_diag = (
                    raw_judge.diagnostics.as_dict()
                    if hasattr(raw_judge.diagnostics, "as_dict")
                    else dict(raw_judge.diagnostics)
                )
            elif isinstance(raw_judge, dict):
                judge_diag = raw_judge
            overall = (deterministic_score + judge_score / 5) / 2
        except Exception:
            overall = deterministic_score
        pillar_checks = evaluate_pillar_checks(
            det_checks=checks,
            grounding=grounding,
            deepeval_metrics=None,
            thresholds=pillar_thresholds,
        )
        passed = overall >= PASS_THRESHOLD and checks.get("no_fabricated_citations", True)
    else:
        resolved_scoring_mode = scoring_mode or "deterministic_only"
        pillar_checks = evaluate_pillar_checks(
            det_checks=checks,
            grounding=grounding,
            deepeval_metrics=None,
            thresholds=pillar_thresholds,
        )
        overall = deterministic_score
        if error:
            passed = False
        elif grounding is not None:
            passed = all(pillar_checks.values())
        else:
            passed = overall >= PASS_THRESHOLD

    overall_score = round(overall, 4)
    return ScoreResult(
        question_id=question_id,
        category=category,
        checks=checks,
        deterministic_score=round(deterministic_score, 4),
        judge_score=judge_score,
        overall_score=overall_score,
        passed=passed,
        tools_called=tools_called,
        latency_s=latency_s,
        error=error,
        cache_stats=cache_stats,
        tier=tier,
        grounding=grounding,
        token_usage=token_usage,
        model_name=model_name,
        judge_diagnostics=judge_diag,
        scoring_mode=resolved_scoring_mode,
        deepeval_metrics=deepeval_metrics,
        pillar_checks=pillar_checks,
        safety_signals=safety_signals,
    )
