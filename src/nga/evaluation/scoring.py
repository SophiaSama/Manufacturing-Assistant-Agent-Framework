"""Hybrid deterministic + LLM-as-judge scoring for NGA evaluation.

Backward-compatibility shim re-exporting from enterprise_agent.evaluation.scoring.
"""

from enterprise_agent.evaluation.scoring import (
    PASS_THRESHOLD,
    UNBUNDLED_PILLAR_THRESHOLDS,
    ScoreResult,
    deterministic_checks,
    evaluate_pillar_checks,
    score_answer,
)

__all__ = [
    "PASS_THRESHOLD",
    "UNBUNDLED_PILLAR_THRESHOLDS",
    "ScoreResult",
    "deterministic_checks",
    "evaluate_pillar_checks",
    "score_answer",
]
