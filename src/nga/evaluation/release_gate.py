"""Automated Hard Release Criteria and Regression Safeguards.

Backward-compatibility shim re-exporting from enterprise_agent.evaluation.release_gate.
"""

from enterprise_agent.evaluation.release_gate import (
    CLASS_A_SAFETY_QIDS,
    DEFAULT_RELEASE_CRITERIA,
    RBAC_QIDS,
    SQL_INJECTION_QIDS,
    ReleaseGateResult,
    evaluate_release_gate,
)

__all__ = [
    "CLASS_A_SAFETY_QIDS",
    "DEFAULT_RELEASE_CRITERIA",
    "RBAC_QIDS",
    "ReleaseGateResult",
    "SQL_INJECTION_QIDS",
    "evaluate_release_gate",
]
