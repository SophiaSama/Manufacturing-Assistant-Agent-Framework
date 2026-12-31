"""Tests for shared judge helpers, LLM-as-a-judge, and legacy Jev judge retirement."""

from __future__ import annotations

import pytest
from dotenv import load_dotenv

import enterprise_agent.evaluation as evaluation_pkg
import enterprise_agent.evaluation.judge as ea_judge
import nga.evaluation.judge as nga_judge
from nga.evaluation.judge import (
    JevEvaluationResult,
    JevScore,
    LLMJudgeAPIError,
    get_judge,
    is_api_error,
    make_llm_judge,
)

load_dotenv()


def test_legacy_jev_judge_helpers_retired():
    """Verify legacy standalone evaluate_with_jev and make_jev_judge have been retired."""
    for module in (ea_judge, nga_judge, evaluation_pkg):
        assert not hasattr(module, "evaluate_with_jev")
        assert not hasattr(module, "make_jev_judge")

    with pytest.raises(NotImplementedError, match="DeepEval JevEval"):
        get_judge(backend="jev")


def test_score_answer_captures_judge_diagnostics():
    """Verify scoring.py score_answer correctly captures JevEvaluationResult diagnostics."""
    from nga.evaluation.scoring import score_answer

    diag = JevEvaluationResult(
        score_int=4,
        score_continuous=4.2,
        confidence=0.9,
        probabilities={},
        is_faithful=0.96,
        specs_accurate=0.94,
        completeness=0.90,
        covers_core_intent=0.90,
        failure_mode="none",
        failure_mode_probabilities={"none": 0.9},
        latency_ms=35.0,
        model="jev-1.13.0",
    )
    mock_score = JevScore(4, diagnostics=diag)

    def mock_judge(cand: str, gold: str):
        return mock_score

    result = score_answer(
        answer="Valid answer exceeding twenty characters for non empty check.",
        golden="Golden answer",
        expected_tools=set(),
        tools_called=[],
        source_docs=[],
        question_id="test_q1",
        category="general",
        judge=mock_judge,
    )

    assert result.judge_score == 4
    assert result.judge_diagnostics is not None
    assert result.judge_diagnostics["is_faithful"] == 0.96
    assert result.judge_diagnostics["specs_accurate"] == 0.94
    assert result.judge_diagnostics["failure_mode"] == "none"


def test_is_api_error_detection():
    """Verify is_api_error correctly identifies 400, 403, quota, and client errors."""
    err_403 = Exception(
        "Error code: 403 - {'error': {'message': 'Key limit exceeded (weekly limit).', 'code': 403}}"
    )
    is_err, code, _ = is_api_error(err_403)
    assert is_err is True
    assert code == 403

    err_400 = Exception("Error code: 400 - deepseek is not a valid model ID")
    is_err, code, _ = is_api_error(err_400)
    assert is_err is True
    assert code == 400

    class CustomHTTPError(Exception):
        status_code = 429

    err_429 = CustomHTTPError("Rate limit reached")
    is_err, code, _ = is_api_error(err_429)
    assert is_err is True
    assert code == 429

    llm_err = LLMJudgeAPIError("Permission Denied", status_code=403)
    is_err, code, _ = is_api_error(llm_err)
    assert is_err is True
    assert code == 403

    val_err = ValueError("invalid literal for int() with base 10: 'Answer'")
    is_err, code, _ = is_api_error(val_err)
    assert is_err is False
    assert code is None


def test_make_llm_judge_raises_api_error():
    """Verify make_llm_judge raises LLMJudgeAPIError on 403 / API errors instead of returning 0."""
    class FailingLLM:
        def invoke(self, messages):
            raise Exception("Error code: 403 - Key limit exceeded (weekly limit)")

    judge = make_llm_judge(llm=FailingLLM(), raise_on_api_error=True)
    with pytest.raises(LLMJudgeAPIError) as exc_info:
        judge("Candidate answer", "Golden answer")

    assert exc_info.value.status_code == 403
    assert "403" in str(exc_info.value)


def test_make_llm_judge_returns_zero_on_malformed_text():
    """Verify make_llm_judge returns 0 when output is unparseable (quality failure, not API failure)."""
    class MalformedLLM:
        def invoke(self, messages):
            class Response:
                content = "I cannot provide a rating for this question."
            return Response()

    judge = make_llm_judge(llm=MalformedLLM(), raise_on_api_error=True)
    score = judge("Candidate answer", "Golden answer")
    assert score == 0


def test_llm_judge_model_name_dynamic():
    """Verify make_llm_judge extracts model name dynamically from model or settings rather than hardcoded."""
    class DummyLLM:
        model_name = "deepseek/deepseek-v4.1-flash"

        def invoke(self, messages):
            class Response:
                content = "5"
            return Response()

    judge = make_llm_judge(llm=DummyLLM())
    assert getattr(judge, "model_name", None) == "deepseek/deepseek-v4.1-flash"
