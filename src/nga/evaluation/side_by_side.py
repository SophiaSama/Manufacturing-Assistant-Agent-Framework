"""Offline judge-calibration harness: baseline evaluator vs DeepEval (RAG + JevEval).

Backward-compatibility shim re-exporting from enterprise_agent.evaluation.side_by_side.
"""

from enterprise_agent.evaluation.side_by_side import (
    DEFAULT_CONFLICT_SCENARIOS,
    DEFAULT_CONFLICTS_PATH,
    CriterionAgreement,
    SideBySideCaseComparison,
    SideBySideSummary,
    build_deepeval_baseline_evaluator,
    compute_criterion_agreement,
    format_side_by_side_markdown,
    load_conflict_scenarios,
    perturb_manufacturing_answer,
    run_side_by_side_comparison,
    save_side_by_side_report,
)

__all__ = [
    "DEFAULT_CONFLICT_SCENARIOS",
    "DEFAULT_CONFLICTS_PATH",
    "CriterionAgreement",
    "SideBySideCaseComparison",
    "SideBySideSummary",
    "build_deepeval_baseline_evaluator",
    "compute_criterion_agreement",
    "format_side_by_side_markdown",
    "load_conflict_scenarios",
    "perturb_manufacturing_answer",
    "run_side_by_side_comparison",
    "save_side_by_side_report",
]
