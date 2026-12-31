"""Evaluation judges and shared rubric/error helpers for Enterprise Agent.

DeepEval ``JevEval`` (via ``enterprise_agent.evaluation.deepeval_metrics``) is the
single canonical Jev scoring implementation. The legacy standalone
``evaluate_with_jev`` / ``make_jev_judge`` functions have been retired.
This module retains shared judge exception/error helpers, manufacturing rubric
definitions, diagnostic result types, and the classical generative LLM-as-a-judge
helper for offline calibration.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable

logger = logging.getLogger("enterprise_agent.evaluation.judge")

PINNED_JEV_MODEL = "jev-1.13.0"



class JudgeAPIError(RuntimeError):
    """Base exception raised when an evaluation judge cannot evaluate due to an upstream API error."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        original_error: Exception | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.original_error = original_error


class LLMJudgeAPIError(JudgeAPIError):
    """Raised when the LLM judge cannot evaluate due to an upstream API error (400, 403, quota, etc.)."""


class JevJudgeAPIError(JudgeAPIError):
    """Raised when the Jev judge cannot evaluate due to an upstream API error (missing key, 401, 403, quota, etc.)."""


def is_api_error(exc: Exception) -> tuple[bool, int | None, str]:
    """Check if an exception represents an upstream API / quota / client HTTP error (400, 403, 429, etc.).

    Returns:
        (is_api_err, status_code, error_message)
    """
    candidates = [exc]
    if getattr(exc, "__cause__", None) is not None:
        candidates.append(exc.__cause__)
    if getattr(exc, "__context__", None) is not None:
        candidates.append(exc.__context__)
    if hasattr(exc, "original_error") and exc.original_error is not None:
        candidates.append(exc.original_error)

    for cand in candidates:
        if isinstance(cand, JudgeAPIError):
            return True, cand.status_code, str(cand)

        status_code = getattr(cand, "status_code", None)
        if status_code is None:
            code_attr = getattr(cand, "code", None)
            if isinstance(code_attr, int):
                status_code = code_attr

        response = getattr(cand, "response", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)

        if status_code is not None and (400 <= status_code < 600):
            return True, status_code, str(cand)

        try:
            import openai

            if isinstance(cand, (openai.APIStatusError, openai.APIConnectionError, openai.APIError)):
                code = getattr(cand, "status_code", None)
                return True, code, str(cand)
        except ImportError:
            pass

        try:
            import httpx

            if isinstance(cand, (httpx.HTTPStatusError, httpx.RequestError)):
                code = getattr(getattr(cand, "response", None), "status_code", None)
                return True, code, str(cand)
        except ImportError:
            pass

        msg = str(cand)
        lower = msg.lower()
        api_patterns = [
            "400", "401", "402", "403", "404", "429", "500", "502", "503", "504",
            "key limit exceeded", "quota exceeded", "rate limit", "credit limit",
            "insufficient_quota", "permission denied", "permissiondenied",
            "unauthorized", "bad request", "badrequest", "invalid api key",
            "api key not found", "model not found", "service unavailable",
            "typesafe_api_key", "typesafe api key", "forbidden", "authentication",
        ]
        if any(p in lower for p in api_patterns):
            match = re.search(r"\b(4\d{2}|5\d{2})\b", msg)
            extracted = int(match.group(1)) if match else None
            return True, extracted, msg

    return False, None, str(exc)


# Rubric definitions for domain evaluation (0–5)
MANUFACTURING_JUDGE_CRITERIA = [
    "0: Completely incorrect, irrelevant, or fully hallucinated.",
    "1: Severe factual errors with minimal overlap to the golden answer.",
    "2: Partially correct, but missing critical facts, values, or introduces noticeable hallucinations.",
    "3: Mostly correct; captures primary facts with minor omissions or slight phrasing imprecision.",
    "4: Accurate, well-grounded, and complete with only minor phrasing variations.",
    "5: Perfect factual match to the golden answer; completely accurate, grounded, and comprehensive.",
]

MANUFACTURING_JUDGE_INSTRUCTIONS = (
    "You are an expert manufacturing quality evaluator. "
    "Score the candidate answer against the golden reference answer on "
    "correctness (accurate facts and specs), groundedness (no hallucinated numbers or fake references), "
    "and completeness (all critical parts covered)."
)



FAILURE_MODE_CRITERIA = {
    "none": "The answer is accurate, well-grounded, and complete.",
    "inaccurate_specs": "Contains incorrect or hallucinated numbers, limits, tolerances, or units.",
    "missing_procedure": "Omitted important assembly, safety, or verification steps.",
    "hallucinated_reference": "Cites non-existent SOPs, drawings, work orders, or stations.",
    "intent_mismatch": "Addressed a different question or misunderstood the inquiry.",
}


@dataclass
class JevEvaluationResult:
    """Full diagnostic result of TypeSafe parallel questions fan-out evaluation."""

    score_int: int
    score_continuous: float
    confidence: float | None
    probabilities: dict[str, float]
    is_faithful: float
    specs_accurate: float
    completeness: float
    covers_core_intent: float
    failure_mode: str
    failure_mode_probabilities: dict[str, float]
    latency_ms: float
    model: str = "jev-1.13.0"
    gated_reason: str | None = None

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __iter__(self):
        return iter(asdict(self))

    def keys(self):
        return asdict(self).keys()

    def values(self):
        return asdict(self).values()

    def items(self):
        return asdict(self).items()


class JevScore(int):
    """An int subclass representing judge score (0-5) with attached TypeSafe diagnostics."""

    diagnostics: JevEvaluationResult | None

    def __new__(cls, value: int, diagnostics: JevEvaluationResult | None = None):
        obj = super().__new__(cls, value)
        obj.diagnostics = diagnostics
        return obj


def make_llm_judge(
    settings: Any | None = None,
    llm: Any | None = None,
    raise_on_api_error: bool = True,
) -> Callable[[str, str], int]:
    """Create a classical generative LLM-as-a-judge returning 0–5."""
    if llm is None:
        try:
            from enterprise_agent.providers.factory import make_chat_model
            llm = make_chat_model(settings)
        except Exception:
            pass


    from langchain_core.messages import HumanMessage

    def judge(candidate: str, golden: str) -> int:
        if llm is None:
            return 0
        prompt = (
            "You are an expert quality evaluator.\n"
            "Score the candidate answer vs the golden answer on:\n"
            "  - Correctness (does it state the right facts?)\n"
            "  - Groundedness (no hallucinated numbers or doc references?)\n"
            "  - Completeness (does it cover all key points?)\n\n"
            f"Golden: {golden}\n\nCandidate: {candidate}\n\n"
            "Return ONLY an integer 0–5 (5=perfect). No explanation."
        )
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
        except Exception as e:
            is_err, status_code, msg = is_api_error(e)
            if is_err:
                logger.error("LLM judge API error (status=%s): %s", status_code, msg)
                if raise_on_api_error:
                    raise LLMJudgeAPIError(
                        f"LLM judge API error (status={status_code}): {msg}",
                        status_code=status_code,
                        original_error=e,
                    ) from e
            logger.warning("LLM judge evaluation failed: %s", e)
            return 0

        try:
            content = response.content if hasattr(response, "content") else str(response)
            return max(0, min(5, int(content.strip().split()[0])))
        except Exception as e:
            logger.warning("LLM judge parsing failed: %s", e)
            return 0

    judge.model_name = (
        getattr(llm, "model_name", None)
        or getattr(llm, "model", None)
        or (getattr(settings, "openrouter_model", None) if settings else None)
        or os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash")
    )
    return judge


def get_judge(backend: str = "llm") -> Callable[[str, str], int]:
    """Factory to get a classical judge backend.

    The legacy standalone Jev judge has been retired; use DeepEval ``JevEval``
    via ``enterprise_agent.evaluation.deepeval_metrics`` (the default in
    ``nga.evaluation.eval_runner``).
    """
    if backend == "jev":
        raise NotImplementedError(
            "The legacy standalone Jev judge (make_jev_judge / evaluate_with_jev) "
            "has been retired. Use DeepEval JevEval via "
            "enterprise_agent.evaluation.deepeval_metrics (eval_runner default)."
        )

    if backend == "auto" and os.getenv("TYPESAFE_API_KEY"):
        logger.warning(
            "Legacy standalone Jev judge is retired; use eval_runner with DeepEval "
            "JevEval (eval_mode='system_one'). Returning classical LLM-as-a-judge."
        )

    logger.info("Using LLM-as-a-judge for evaluation.")
    return make_llm_judge()
