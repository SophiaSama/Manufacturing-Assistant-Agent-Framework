"""Markdown and HTML report generation for NGA evaluation runs.

Backward-compatibility shim re-exporting from enterprise_agent.evaluation.report.
"""

from enterprise_agent.evaluation.report import (
    SAFETY_RECALL_QIDS,
    SQL_INJECTION_QIDS,
    build_summary,
    compute_percentile,
    format_report_label,
    generate_markdown_report,
    sanitize_model_name,
    save_report,
)

__all__ = [
    "SAFETY_RECALL_QIDS",
    "SQL_INJECTION_QIDS",
    "sanitize_model_name",
    "format_report_label",
    "compute_percentile",
    "build_summary",
    "generate_markdown_report",
    "save_report",
]
