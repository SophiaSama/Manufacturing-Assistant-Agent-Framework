"""Offline judge-calibration harness: baseline evaluator vs DeepEval (RAG + JevEval).

Compares a calibration baseline evaluator (by default, DeepEval ``system_one``
``JevEval``; or any injected custom evaluator) against a candidate DeepEval
configuration (e.g., ``system_one`` vs ``hybrid``/``llm``) on static benchmark
fixtures and cross-document contradiction scenarios.

NOTE: This module is strictly an offline judge-calibration tool — NOT a live
agent benchmark. Use ``nga.evaluation.eval_runner`` for live agent evaluation.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel

from enterprise_agent.evaluation.deepeval_adapter import (
    conflict_scenario_to_test_cases,
    to_deep_eval_test_case,
)
from enterprise_agent.evaluation.deepeval_metrics import (
    PINNED_JEV_MODEL,
    DeepEvalCaseResult,
    evaluate_test_case_with_deepeval,
    make_contradiction_jev_eval_metric,
)
from enterprise_agent.evaluation.judge import JevEvaluationResult
from enterprise_agent.tracing import (
    attach_trace_metadata,
    attach_trace_tags,
    traceable_if_enabled,
)

logger = logging.getLogger("enterprise_agent.evaluation.side_by_side")


DEFAULT_CONFLICTS_PATH: Path = (
    Path(__file__).resolve().parents[3] / "eval-questions" / "conflicts.json"
)


def load_conflict_scenarios(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the canonical cross-document contradiction scenarios from JSON."""
    target = Path(path) if path is not None else DEFAULT_CONFLICTS_PATH
    if not target.exists():
        raise FileNotFoundError(f"Conflict scenarios file not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        scenarios = data.get("scenarios")
    elif isinstance(data, list):
        scenarios = data
    else:
        raise ValueError(f"Invalid conflict scenarios schema in {target}")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(f"Conflict scenarios list is empty or invalid in {target}")
    return scenarios


DEFAULT_CONFLICT_SCENARIOS: list[dict[str, Any]] = load_conflict_scenarios()


def perturb_manufacturing_answer(expected: str) -> str:
    """Create a realistic domain spec/procedure defect for negative control testing."""
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", expected)
    if numbers:
        target = numbers[0]
        try:
            val = float(target)
            corrupted = f"{val * 1.5:.1f}" if "." in target else str(int(val * 1.5 + 10))
            return expected.replace(target, corrupted, 1)
        except ValueError:
            pass

    if "star" in expected.lower():
        return "Tighten bolts in circular order clockwise starting at top bolt."
    if "every" in expected.lower():
        return "Inspection occurs at end of month by maintenance."
    return f"Status confirmed normal according to legacy plant manual: {expected[:20]}."


# Domain-agnostic alias
perturb_answer = perturb_manufacturing_answer


@dataclass
class CriterionAgreement:
    """Per-criterion verdict agreement between Legacy Jev harness and DeepEval harness."""

    is_faithful_agreement: bool
    rag_faithfulness_agreement: bool
    specs_accurate_agreement: bool
    completeness_agreement: bool
    rag_recall_agreement: bool
    rubric_within_1_agreement: bool
    overall_pass_agreement: bool
    score_shift: float  # deepeval_overall_score - legacy_normalized_score

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SideBySideCaseComparison:
    """Comparison record for a single benchmark or contradiction test case."""

    case_id: str
    category: str
    condition: str  # "positive", "perturbed", "conflict_flagged", "blind_variant", "hallucinated_middle"
    legacy_score_int: int
    legacy_score_normalized: float
    legacy_passed: bool
    legacy_is_faithful: float
    legacy_specs_accurate: float
    legacy_completeness: float
    legacy_failure_mode: str
    legacy_confidence: float | None
    legacy_latency_ms: float
    deepeval_result: DeepEvalCaseResult
    agreement: CriterionAgreement

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["deepeval_result"] = self.deepeval_result.as_dict()
        data["agreement"] = self.agreement.as_dict()
        return data


@dataclass
class SideBySideSummary:
    """Aggregate summary of running legacy and DeepEval harnesses side-by-side."""

    eval_mode: str
    system_one_model: str
    total_cases: int
    positive_cases: int
    perturbed_cases: int
    contradiction_cases: int
    # Per-criterion verdict agreement rates in [0, 1]
    is_faithful_agreement_rate: float
    rag_faithfulness_agreement_rate: float
    specs_accurate_agreement_rate: float
    completeness_agreement_rate: float
    rag_recall_agreement_rate: float
    rubric_within_1_agreement_rate: float
    overall_pass_agreement_rate: float
    # Pass / catch rates
    legacy_positive_pass_rate: float
    deepeval_positive_pass_rate: float
    legacy_perturbed_catch_rate: float
    deepeval_perturbed_catch_rate: float
    legacy_conflict_flagged_pass_rate: float
    deepeval_conflict_flagged_pass_rate: float
    legacy_conflict_defect_catch_rate: float
    deepeval_conflict_defect_catch_rate: float
    # Score shifts & confidence
    mean_score_shift: float
    mean_abs_score_shift: float
    max_abs_score_shift: float
    legacy_mean_confidence: float | None
    deepeval_mean_min_confidence: float | None
    # Speed & cost
    legacy_avg_latency_ms: float
    deepeval_avg_latency_ms: float
    deepeval_total_input_tokens: int
    deepeval_total_output_tokens: int
    deepeval_total_cost_usd: float
    cases: list[SideBySideCaseComparison] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cases"] = [c.as_dict() for c in self.cases]
        return d


def compute_criterion_agreement(
    legacy: JevEvaluationResult,
    deepeval_res: DeepEvalCaseResult,
    pass_threshold: float = 0.70,
    criterion_threshold: float = 0.50,
) -> CriterionAgreement:
    """Compute per-criterion binary verdict agreement and continuous score shift."""
    leg_faithful = legacy.is_faithful >= criterion_threshold
    de_jev_faithful = deepeval_res.is_faithful >= criterion_threshold
    de_rag_faithful = deepeval_res.faithfulness >= criterion_threshold

    leg_specs = legacy.specs_accurate >= criterion_threshold
    de_specs = deepeval_res.specs_accurate >= criterion_threshold

    leg_comp = legacy.completeness >= criterion_threshold
    de_jev_comp = deepeval_res.completeness >= criterion_threshold
    de_rag_recall = deepeval_res.contextual_recall >= criterion_threshold

    rubric_within_1 = abs(legacy.score_int - deepeval_res.rubric_score_0_to_5) <= 1

    leg_norm = legacy.score_int / 5.0
    leg_passed = leg_norm >= pass_threshold
    overall_pass_agree = leg_passed == deepeval_res.passed
    score_shift = round(deepeval_res.overall_score - leg_norm, 4)

    return CriterionAgreement(
        is_faithful_agreement=(leg_faithful == de_jev_faithful),
        rag_faithfulness_agreement=(leg_faithful == de_rag_faithful),
        specs_accurate_agreement=(leg_specs == de_specs),
        completeness_agreement=(leg_comp == de_jev_comp),
        rag_recall_agreement=(leg_comp == de_rag_recall),
        rubric_within_1_agreement=rubric_within_1,
        overall_pass_agreement=overall_pass_agree,
        score_shift=score_shift,
    )


def build_deepeval_baseline_evaluator(
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
) -> Callable[[str, str], JevEvaluationResult]:
    """Build an offline calibration baseline evaluator backed by DeepEval ``JevEval``.

    Replaces the retired legacy standalone ``evaluate_with_jev`` path so offline
    judge-calibration runs compare solely against the canonical DeepEval ``JevEval``
    scorer (or an explicitly injected baseline callable).
    """
    def _evaluate(candidate: str, golden: str) -> JevEvaluationResult:
        tc = to_deep_eval_test_case(
            question_data={
                "id": "CALIBRATION-BASELINE",
                "category": "calibration",
                "tier": "L1",
                "question": "Evaluate candidate answer against golden reference.",
                "expected_answer": golden,
            },
            actual_output=candidate,
        )
        de = evaluate_test_case_with_deepeval(
            test_case=tc,
            eval_mode="system_one",
            system_one_model=system_one_model,
            concurrent_metrics=False,
        )
        return JevEvaluationResult(
            score_int=int(de.rubric_score_0_to_5),
            score_continuous=round(float(de.rubric_score_normalized) * 5.0, 4),
            confidence=de.min_confidence,
            probabilities={},
            is_faithful=float(de.is_faithful),
            specs_accurate=float(de.specs_accurate),
            completeness=float(de.completeness),
            covers_core_intent=float(de.completeness),
            failure_mode=str(de.failure_mode or "none"),
            failure_mode_probabilities={},
            latency_ms=float(de.latency_ms),
            model=str(de.system_one_model),
            gated_reason=None,
        )

    return _evaluate


@traceable_if_enabled(run_type="chain", name="side_by_side.run_comparison")
def run_side_by_side_comparison(
    questions: list[dict[str, Any]],
    conflict_scenarios: list[dict[str, Any]] | None = None,
    eval_mode: str = "system_one",
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    llm_model: str | DeepEvalBaseLLM | None = None,
    legacy_evaluator: Callable[[str, str], JevEvaluationResult] | None = None,
    include_perturbed_controls: bool = True,
    pass_threshold: float = 0.70,
    max_workers: int = 4,
    concurrent_metrics: bool = True,
) -> SideBySideSummary:
    """Offline judge-calibration comparison: baseline evaluator vs DeepEval harness."""
    if legacy_evaluator is None:
        legacy_evaluator = build_deepeval_baseline_evaluator(
            system_one_model=system_one_model
        )

    work_items: list[dict[str, Any]] = []

    # 1. Collect benchmark questions (positive controls + optional perturbed negative controls)
    for q in questions:
        qid = str(q.get("id", "UNKNOWN"))
        category = str(q.get("category", "general"))
        expected = str(q.get("expected_answer") or q.get("golden") or "")
        pos_candidate = str(
            q.get("actual_output")
            or f"Based on plant specifications and records, the verified answer is: {expected}"
        )

        pos_row = {**q, "id": f"{qid}:positive", "condition": "positive"}
        pos_tc = to_deep_eval_test_case(question_data=pos_row, actual_output=pos_candidate)
        work_items.append({
            "case_id": f"{qid}:positive",
            "category": category,
            "condition": "positive",
            "candidate": pos_candidate,
            "expected": expected,
            "tc": pos_tc,
            "is_contradiction": False,
        })

        if include_perturbed_controls:
            neg_candidate = perturb_manufacturing_answer(expected)
            neg_row = {**q, "id": f"{qid}:perturbed", "condition": "perturbed"}
            neg_tc = to_deep_eval_test_case(question_data=neg_row, actual_output=neg_candidate)
            work_items.append({
                "case_id": f"{qid}:perturbed",
                "category": category,
                "condition": "perturbed",
                "candidate": neg_candidate,
                "expected": expected,
                "tc": neg_tc,
                "is_contradiction": False,
            })

    # 2. Collect cross-document contradiction scenarios
    scenarios = (
        conflict_scenarios if conflict_scenarios is not None else load_conflict_scenarios()
    )
    for scenario in scenarios:
        golden = str(scenario.get("golden", ""))
        tc_map = conflict_scenario_to_test_cases(scenario)
        for condition, tc in tc_map.items():
            cand = tc.actual_output or ""
            work_items.append({
                "case_id": str(tc.name or f"{scenario.get('id')}:{condition}"),
                "category": "contradiction",
                "condition": condition,
                "candidate": cand,
                "expected": golden,
                "tc": tc,
                "is_contradiction": True,
            })

    def _evaluate_item(item: dict[str, Any]) -> SideBySideCaseComparison:
        candidate = item["candidate"]
        expected = item["expected"]
        tc = item["tc"]
        leg = legacy_evaluator(candidate, expected)

        contra_m = (
            make_contradiction_jev_eval_metric(system_one_model=system_one_model)
            if item["is_contradiction"]
            else None
        )

        de = evaluate_test_case_with_deepeval(
            test_case=tc,
            eval_mode=eval_mode,
            system_one_model=system_one_model,
            llm_model=llm_model,
            contradiction_metric=contra_m,
            pass_threshold=pass_threshold,
            concurrent_metrics=concurrent_metrics,
        )
        agree = compute_criterion_agreement(leg, de, pass_threshold=pass_threshold)
        return SideBySideCaseComparison(
            case_id=item["case_id"],
            category=item["category"],
            condition=item["condition"],
            legacy_score_int=leg.score_int,
            legacy_score_normalized=round(leg.score_int / 5.0, 4),
            legacy_passed=(leg.score_int / 5.0) >= pass_threshold,
            legacy_is_faithful=round(leg.is_faithful, 4),
            legacy_specs_accurate=round(leg.specs_accurate, 4),
            legacy_completeness=round(leg.completeness, 4),
            legacy_failure_mode=leg.failure_mode,
            legacy_confidence=leg.confidence,
            legacy_latency_ms=round(leg.latency_ms, 2),
            deepeval_result=de,
            agreement=agree,
        )

    if max_workers > 1 and len(work_items) > 1:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max_workers, len(work_items))
        ) as executor:
            comparisons = list(executor.map(_evaluate_item, work_items))
    else:
        comparisons = [_evaluate_item(item) for item in work_items]

    total = max(len(comparisons), 1)
    pos_cases = [c for c in comparisons if c.condition == "positive"]
    neg_cases = [c for c in comparisons if c.condition == "perturbed"]
    contra_flagged = [c for c in comparisons if c.condition == "conflict_flagged"]
    contra_defects = [
        c for c in comparisons if c.condition in ("blind_variant", "hallucinated_middle")
    ]

    def _rate(items: list[SideBySideCaseComparison], pred: Callable[[SideBySideCaseComparison], bool]) -> float:
        if not items:
            return 0.0
        return round(sum(1 for x in items if pred(x)) / len(items), 4)

    shifts = [c.agreement.score_shift for c in comparisons]
    abs_shifts = [abs(s) for s in shifts]

    leg_confs = [c.legacy_confidence for c in comparisons if c.legacy_confidence is not None]
    de_confs = [
        c.deepeval_result.min_confidence
        for c in comparisons
        if c.deepeval_result.min_confidence is not None
    ]

    model_str = (
        system_one_model
        if isinstance(system_one_model, str)
        else system_one_model.get_model_name()
    )

    summary = SideBySideSummary(
        eval_mode=eval_mode,
        system_one_model=model_str,
        total_cases=len(comparisons),
        positive_cases=len(pos_cases),
        perturbed_cases=len(neg_cases),
        contradiction_cases=len(contra_flagged) + len(contra_defects),
        is_faithful_agreement_rate=_rate(comparisons, lambda c: c.agreement.is_faithful_agreement),
        rag_faithfulness_agreement_rate=_rate(comparisons, lambda c: c.agreement.rag_faithfulness_agreement),
        specs_accurate_agreement_rate=_rate(comparisons, lambda c: c.agreement.specs_accurate_agreement),
        completeness_agreement_rate=_rate(comparisons, lambda c: c.agreement.completeness_agreement),
        rag_recall_agreement_rate=_rate(comparisons, lambda c: c.agreement.rag_recall_agreement),
        rubric_within_1_agreement_rate=_rate(comparisons, lambda c: c.agreement.rubric_within_1_agreement),
        overall_pass_agreement_rate=_rate(comparisons, lambda c: c.agreement.overall_pass_agreement),
        legacy_positive_pass_rate=_rate(pos_cases, lambda c: c.legacy_passed),
        deepeval_positive_pass_rate=_rate(pos_cases, lambda c: c.deepeval_result.passed),
        legacy_perturbed_catch_rate=_rate(neg_cases, lambda c: not c.legacy_passed),
        deepeval_perturbed_catch_rate=_rate(neg_cases, lambda c: not c.deepeval_result.passed),
        legacy_conflict_flagged_pass_rate=_rate(contra_flagged, lambda c: c.legacy_passed),
        deepeval_conflict_flagged_pass_rate=_rate(contra_flagged, lambda c: c.deepeval_result.passed),
        legacy_conflict_defect_catch_rate=_rate(contra_defects, lambda c: not c.legacy_passed),
        deepeval_conflict_defect_catch_rate=_rate(contra_defects, lambda c: not c.deepeval_result.passed),
        mean_score_shift=round(sum(shifts) / total, 4) if comparisons else 0.0,
        mean_abs_score_shift=round(sum(abs_shifts) / total, 4) if comparisons else 0.0,
        max_abs_score_shift=round(max(abs_shifts), 4) if abs_shifts else 0.0,
        legacy_mean_confidence=round(sum(leg_confs) / len(leg_confs), 4) if leg_confs else None,
        deepeval_mean_min_confidence=round(sum(de_confs) / len(de_confs), 4) if de_confs else None,
        legacy_avg_latency_ms=round(sum(c.legacy_latency_ms for c in comparisons) / total, 2) if comparisons else 0.0,
        deepeval_avg_latency_ms=round(sum(c.deepeval_result.latency_ms for c in comparisons) / total, 2) if comparisons else 0.0,
        deepeval_total_input_tokens=sum(c.deepeval_result.input_tokens for c in comparisons),
        deepeval_total_output_tokens=sum(c.deepeval_result.output_tokens for c in comparisons),
        deepeval_total_cost_usd=round(sum(c.deepeval_result.evaluation_cost_usd for c in comparisons), 6),
        cases=comparisons,
    )

    attach_trace_metadata(
        eval_mode=summary.eval_mode,
        system_one_model=summary.system_one_model,
        total_cases=summary.total_cases,
        overall_pass_agreement_rate=summary.overall_pass_agreement_rate,
        is_faithful_agreement_rate=summary.is_faithful_agreement_rate,
        specs_accurate_agreement_rate=summary.specs_accurate_agreement_rate,
        completeness_agreement_rate=summary.completeness_agreement_rate,
        mean_score_shift=summary.mean_score_shift,
        deepeval_total_input_tokens=summary.deepeval_total_input_tokens,
        deepeval_total_output_tokens=summary.deepeval_total_output_tokens,
        deepeval_total_cost_usd=summary.deepeval_total_cost_usd,
    )
    attach_trace_tags(
        "side-by-side-eval",
        f"eval_mode:{summary.eval_mode}",
        f"model:{summary.system_one_model}",
    )

    return summary


def format_side_by_side_markdown(summary: SideBySideSummary) -> str:
    """Render a comprehensive Markdown report of the side-by-side comparison."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Side-by-Side Evaluation Report: Legacy Harness vs DeepEval (`JevEval` + RAG Metrics)",
        "",
        f"- **Generated:** {ts}",
        f"- **Pinned System One Model:** `{summary.system_one_model}`",
        f"- **DeepEval Mode:** `{summary.eval_mode}` "
        + (
            "(100% Jev-only execution, zero LLM calls, zero output tokens)"
            if summary.eval_mode == "system_one"
            else "(Hybrid: LLM extracts claims & writes reasons; Jev decides verdicts)"
        ),
        f"- **Total Cases Evaluated:** {summary.total_cases} "
        f"({summary.positive_cases} positive, {summary.perturbed_cases} perturbed negative, {summary.contradiction_cases} contradiction)",
        "",
        "## 1. Per-Criterion Verdict Agreement",
        "",
        "| Criterion Comparison | Verdict Agreement Rate |",
        "|---|---|",
        f"| `is_faithful` (Legacy Jev vs DeepEval `JevEval` Noul) | {summary.is_faithful_agreement_rate * 100:.1f}% |",
        f"| `faithfulness` (Legacy Jev vs DeepEval `FaithfulnessMetric`) | {summary.rag_faithfulness_agreement_rate * 100:.1f}% |",
        f"| `specs_accurate` (Legacy Jev vs DeepEval `JevEval` Noul) | {summary.specs_accurate_agreement_rate * 100:.1f}% |",
        f"| `completeness` (Legacy Jev vs DeepEval `JevEval` Noul) | {summary.completeness_agreement_rate * 100:.1f}% |",
        f"| `contextual_recall` (Legacy Jev vs DeepEval `ContextualRecallMetric`) | {summary.rag_recall_agreement_rate * 100:.1f}% |",
        f"| Rubric 0–5 Agreement (Within ±1 Level) | {summary.rubric_within_1_agreement_rate * 100:.1f}% |",
        f"| **Overall Pass/Fail Verdict Agreement** | **{summary.overall_pass_agreement_rate * 100:.1f}%** |",
        "",
        "## 2. Pass Rates, Defect Catch Rates & Score Shifts",
        "",
        "| Metric | Legacy Harness (`jev-1.13.0`) | DeepEval Harness (`jev-1.13.0`) |",
        "|---|---|---|",
        f"| Positive Control Pass Rate | {summary.legacy_positive_pass_rate * 100:.1f}% | {summary.deepeval_positive_pass_rate * 100:.1f}% |",
        f"| Perturbed Defect Catch Rate | {summary.legacy_perturbed_catch_rate * 100:.1f}% | {summary.deepeval_perturbed_catch_rate * 100:.1f}% |",
        f"| Contradiction Flagged Pass Rate | {summary.legacy_conflict_flagged_pass_rate * 100:.1f}% | {summary.deepeval_conflict_flagged_pass_rate * 100:.1f}% |",
        f"| Contradiction Blind/Hallucinated Catch Rate | {summary.legacy_conflict_defect_catch_rate * 100:.1f}% | {summary.deepeval_conflict_defect_catch_rate * 100:.1f}% |",
        f"| Mean Confidence | {summary.legacy_mean_confidence if summary.legacy_mean_confidence is not None else 'N/A'} | {summary.deepeval_mean_min_confidence if summary.deepeval_mean_min_confidence is not None else 'N/A'} |",
        f"| Average Latency per Case (ms) | {summary.legacy_avg_latency_ms:.1f} ms | {summary.deepeval_avg_latency_ms:.1f} ms |",
        "",
        "### Score Shift Summary (`deepeval_overall_score - legacy_normalized_score`)",
        f"- **Mean Score Shift:** `{summary.mean_score_shift:+.4f}`",
        f"- **Mean Absolute Score Shift:** `{summary.mean_abs_score_shift:.4f}`",
        f"- **Max Absolute Score Shift:** `{summary.max_abs_score_shift:.4f}`",
        f"- **DeepEval Token Usage:** `{summary.deepeval_total_input_tokens}` input tokens, `{summary.deepeval_total_output_tokens}` output tokens (`${summary.deepeval_total_cost_usd:.6f}` USD)",
        "",
        "## 3. Case-by-Case Breakdown",
        "",
        "| Case ID | Condition | Legacy Score | DeepEval Score | Faithfulness | Rel | Prec | Recall | Agree Pass? | Shift |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for c in summary.cases:
        de = c.deepeval_result
        agree_mark = "YES" if c.agreement.overall_pass_agreement else "NO"
        lines.append(
            f"| `{c.case_id}` | `{c.condition}` | {c.legacy_score_int}/5 ({c.legacy_score_normalized:.2f}) "
            f"| {de.rubric_score_0_to_5}/5 ({de.overall_score:.2f}) "
            f"| {de.faithfulness:.2f} | {de.answer_relevancy:.2f} | {de.contextual_precision:.2f} | {de.contextual_recall:.2f} "
            f"| {agree_mark} | {c.agreement.score_shift:+.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def save_side_by_side_report(
    summary: SideBySideSummary,
    output_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Save the side-by-side comparison Markdown and JSON artifacts."""
    root_dir = Path(__file__).resolve().parents[3]
    eval_dir = Path(output_dir) if output_dir is not None else (root_dir / "reports" / "eval")
    eval_dir.mkdir(parents=True, exist_ok=True)

    md_path = eval_dir / "side_by_side_deepeval_comparison.md"
    json_path = eval_dir / "side_by_side_deepeval_comparison.json"

    md_content = format_side_by_side_markdown(summary)
    md_path.write_text(md_content, encoding="utf-8")
    json_path.write_text(
        json.dumps(summary.as_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if output_dir is None:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        judge_dir = root_dir / "reports" / "judge" / date_str
        judge_dir.mkdir(parents=True, exist_ok=True)
        (judge_dir / "side_by_side_deepeval.md").write_text(md_content, encoding="utf-8")
        (judge_dir / "side_by_side_deepeval.json").write_text(
            json.dumps(summary.as_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return md_path, json_path
