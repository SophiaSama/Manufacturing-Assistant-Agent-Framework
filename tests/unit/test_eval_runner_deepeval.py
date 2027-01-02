"""Unit tests for Ticket 01: DeepEval (system_one) + grounding wired into eval_runner and reports."""

from __future__ import annotations

import json
from typing import Any

import pytest
from deepeval.models import DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneAnswers,
)
from deepeval.test_case import LLMTestCase, ToolCall
from langchain_core.messages import AIMessage, ToolMessage

from nga.evaluation.deepeval_metrics import (
    PINNED_JEV_MODEL,
    evaluate_test_case_with_deepeval,
    make_tool_correctness_metric,
)
from nga.evaluation.eval_runner import (
    _extract_tool_calls_raw,
    _resolve_default_corpus_dir,
    run_evaluation_suite,
    run_single_eval_question,
)
from nga.evaluation.grounding import GroundingResult
from nga.evaluation.report import (
    build_summary,
    compute_percentile,
    save_report,
)
from nga.evaluation.scoring import (
    UNBUNDLED_PILLAR_THRESHOLDS,
    evaluate_pillar_checks,
    score_answer,
)


class MockSystemOneModel(DeepEvalBaseSystemOneModel):
    """Deterministic TypeSafe System One mock for offline unit tests."""

    def __init__(
        self,
        model_name: str = PINNED_JEV_MODEL,
        noul_prob: float = 0.95,
        score_level: int = 5,
        failure_mode: str = "none",
    ):
        super().__init__(model_name)
        self._name = model_name
        self.noul_prob = noul_prob
        self.score_level = score_level
        self.failure_mode = failure_mode
        self.seen_states: list[Any] = []

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return self._name

    def decide(self, state, questions):
        self.seen_states.append(state)
        nouls = {}
        choices = {}
        scores = {}
        items = questions.items() if isinstance(questions, dict) else enumerate(questions)
        for key, q in items:
            q_key = str(key)
            if isinstance(q, NoulQuestion):
                nouls[q_key] = NoulAnswer(probability=self.noul_prob)
            elif isinstance(q, ChoiceQuestion):
                opts = getattr(q, "options", {}) or {}
                fm = (
                    self.failure_mode
                    if self.failure_mode in opts
                    else (next(iter(opts.keys())) if opts else "none")
                )
                choices[q_key] = ChoiceAnswer(
                    choice=fm,
                    probabilities={opt: (1.0 if opt == fm else 0.0) for opt in opts},
                    confidence=0.92,
                )
            elif isinstance(q, ScoreQuestion):
                levels = getattr(q, "levels", []) or []
                lvl = min(self.score_level, max(0, len(levels) - 1))
                scores[q_key] = ScoreAnswer(
                    score=float(lvl),
                    probabilities={i: (1.0 if i == lvl else 0.0) for i in range(max(1, len(levels)))},
                    confidence=0.94,
                )
        return SystemOneAnswers(nouls=nouls, choices=choices, scores=scores), 0.93

    async def a_decide(self, state, questions):
        return self.decide(state, questions)


class FakeAgentGraph:
    """Minimal agent graph emitting LangGraph-style stream updates."""

    def __init__(self, updates: list[dict[str, Any]]):
        self._updates = updates

    def stream(self, initial_state, config=None, stream_mode="updates"):
        yield from self._updates


def _make_sop_updates(
    answer_text: str,
    doc_id: str = "SOP-OPR-101",
    tool_name: str = "search_sop_documents",
    include_tool_output: bool = True,
    class_a_alert: bool = False,
    escalation_level: str | None = None,
) -> list[dict[str, Any]]:
    tool_payload = json.dumps({
        "query": "Station 144 lug nut torque",
        "categories": ["OPR"],
        "references": [
            {
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}:c0:can",
                "corpus_source": "canonical",
            }
        ],
        "results": [
            {
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}:c0:can",
                "corpus_source": "canonical",
                "section": "4.2",
                "text": "Torque lug nuts to 105 Nm at Station 144.",
            }
        ],
    })
    tool_msgs = (
        [ToolMessage(content=tool_payload, tool_call_id="tc-1")]
        if include_tool_output
        else [ToolMessage(content="", tool_call_id="tc-1")]
    )
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"id": "tc-1", "name": tool_name, "args": {"query": "Station 144"}}],
    )
    return [
        {
            "prepare": {
                "question_parts": ["What is the torque specification at Station 144?"],
                "model_route": {"model_name": "deepseek/deepseek-v4.1-flash"},
            }
        },
        {"agent": {"messages": [ai_msg]}},
        {"tools": {"messages": tool_msgs}},
        {
            "synthesis": {
                "final_answer": {
                    "direct_answer": answer_text,
                    "evidence": [{"source_type": "document", "citation": doc_id}],
                    "class_a_alert": class_a_alert,
                    "escalation_level": escalation_level,
                    "recall_criteria_met": ["C1"] if class_a_alert else [],
                },
                "pending_recommendation": {"action": "stop-ship"} if class_a_alert else None,
            }
        },
    ]


def test_tool_correctness_metric_matching_and_empty_expected():
    mock_model = MockSystemOneModel(model_name=PINNED_JEV_MODEL)
    metric = make_tool_correctness_metric(
        eval_mode="system_one",
        system_one_model=mock_model,
        threshold=1.0,
        async_mode=False,
    )

    tc_match = LLMTestCase(
        input="What is the torque at Station 144?",
        actual_output="105 Nm per SOP-OPR-101.",
        expected_output="105 Nm per SOP-OPR-101.",
        retrieval_context=["[SOP-OPR-101] Station 144 torque is 105 Nm."],
        tools_called=[ToolCall(name="search_sop_documents")],
        expected_tools=[ToolCall(name="search_sop_documents")],
        metadata={"question_id": "TC-MATCH", "category": "retrieval"},
    )
    res_match = evaluate_test_case_with_deepeval(
        test_case=tc_match,
        eval_mode="system_one",
        system_one_model=mock_model,
        tool_correctness_metric=metric,
        concurrent_metrics=False,
    )
    assert res_match.tool_correctness == 1.0
    assert res_match.pillar_checks["tool_correctness"] is True
    assert res_match.passed is True

    # Missing expected tool must fail unbundled pillar check even when Jev quality is high
    tc_miss = LLMTestCase(
        input="What is the torque at Station 144?",
        actual_output="105 Nm per SOP-OPR-101.",
        expected_output="105 Nm per SOP-OPR-101.",
        retrieval_context=["[SOP-OPR-101] Station 144 torque is 105 Nm."],
        tools_called=[],
        expected_tools=[ToolCall(name="search_sop_documents")],
        metadata={"question_id": "TC-MISS", "category": "retrieval"},
    )
    res_miss = evaluate_test_case_with_deepeval(
        test_case=tc_miss,
        eval_mode="system_one",
        system_one_model=mock_model,
        tool_correctness_metric=metric,
        concurrent_metrics=False,
    )
    assert res_miss.tool_correctness == 0.0
    assert res_miss.pillar_checks["tool_correctness"] is False
    assert res_miss.passed is False

    # Empty expected_tools with non-empty tools_called must NOT falsely fail
    tc_empty = LLMTestCase(
        input="General question",
        actual_output="General helpful answer.",
        expected_output="General helpful answer.",
        retrieval_context=["General reference text."],
        tools_called=[ToolCall(name="search_sop_documents")],
        expected_tools=[],
        metadata={"question_id": "TC-EMPTY", "category": "general"},
    )
    res_empty = evaluate_test_case_with_deepeval(
        test_case=tc_empty,
        eval_mode="system_one",
        system_one_model=mock_model,
        tool_correctness_metric=metric,
        concurrent_metrics=False,
    )
    assert res_empty.tool_correctness is None
    assert res_empty.pillar_checks["tool_correctness"] is True
    assert res_empty.passed is True


def test_unbundled_pillar_gating_prevents_averaging_mask():
    good_grounding = GroundingResult(
        question_id="G1",
        citation_validity_score=1.0,
        fabricated_citations=[],
        provenance_score=1.0,
        grounding_score=1.0,
        grounded=True,
    )
    fab_grounding = GroundingResult(
        question_id="G2",
        citation_validity_score=0.5,
        fabricated_citations=["SOP-FAKE-999"],
        provenance_score=0.5,
        grounding_score=0.5,
        grounded=False,
    )

    # Low faithfulness must fail even if manufacturing_jev_score=0.98 and det checks=1.0
    res_low_faith = score_answer(
        answer="Torque lug nuts to 105 Nm per [SOP-OPR-101].",
        golden="105 Nm",
        expected_tools={"search_sop_documents"},
        tools_called=["search_sop_documents"],
        source_docs=["SOP-OPR-101"],
        question_id="Q-FAITH",
        category="retrieval",
        grounding=good_grounding,
        deepeval_result={
            "eval_mode": "system_one",
            "system_one_model": PINNED_JEV_MODEL,
            "faithfulness": 0.70,  # below 0.85 threshold
            "answer_relevancy": 0.95,
            "contextual_precision": 0.90,
            "contextual_recall": 0.90,
            "manufacturing_jev_score": 0.98,
            "rubric_score_0_to_5": 5,
            "tool_correctness": 1.0,
        },
    )
    assert res_low_faith.passed is False
    assert res_low_faith.pillar_checks["faithfulness"] is False
    assert res_low_faith.pillar_checks["manufacturing_quality"] is True

    # Low answer_relevancy must fail even if everything else is high
    res_low_rel = score_answer(
        answer="Torque lug nuts to 105 Nm per [SOP-OPR-101].",
        golden="105 Nm",
        expected_tools={"search_sop_documents"},
        tools_called=["search_sop_documents"],
        source_docs=["SOP-OPR-101"],
        question_id="Q-REL",
        category="retrieval",
        grounding=good_grounding,
        deepeval_result={
            "eval_mode": "system_one",
            "system_one_model": PINNED_JEV_MODEL,
            "faithfulness": 0.95,
            "answer_relevancy": 0.72,  # below 0.80 threshold
            "contextual_precision": 0.90,
            "contextual_recall": 0.90,
            "manufacturing_jev_score": 0.95,
            "rubric_score_0_to_5": 5,
            "tool_correctness": 1.0,
        },
    )
    assert res_low_rel.passed is False
    assert res_low_rel.pillar_checks["answer_relevancy"] is False

    # Fabricated citation must fail even with perfect DeepEval scores
    res_fab = score_answer(
        answer="Torque lug nuts to 105 Nm per [SOP-OPR-101] and [SOP-FAKE-999].",
        golden="105 Nm",
        expected_tools={"search_sop_documents"},
        tools_called=["search_sop_documents"],
        source_docs=["SOP-OPR-101"],
        question_id="Q-FAB",
        category="retrieval",
        grounding=fab_grounding,
        deepeval_result={
            "eval_mode": "system_one",
            "system_one_model": PINNED_JEV_MODEL,
            "faithfulness": 0.95,
            "answer_relevancy": 0.95,
            "contextual_precision": 0.95,
            "contextual_recall": 0.95,
            "manufacturing_jev_score": 0.95,
            "rubric_score_0_to_5": 5,
            "tool_correctness": 1.0,
        },
    )
    assert res_fab.passed is False
    assert res_fab.pillar_checks["no_fabricated_citations"] is False
    assert res_fab.pillar_checks["grounding_valid"] is False

    # Passing all thresholds succeeds
    checks = evaluate_pillar_checks(
        {"expected_tools_covered": True, "non_empty_answer": True},
        grounding=good_grounding,
        deepeval_metrics={
            "faithfulness": UNBUNDLED_PILLAR_THRESHOLDS["faithfulness"],
            "answer_relevancy": UNBUNDLED_PILLAR_THRESHOLDS["answer_relevancy"],
            "manufacturing_jev_score": UNBUNDLED_PILLAR_THRESHOLDS["manufacturing_quality"],
            "tool_correctness": 1.0,
        },
    )
    assert all(checks.values())


def test_eval_runner_fallback_to_expected_context_false_on_empty_retrieval(monkeypatch):
    """Live evaluations must pass fallback_to_expected_context=False so empty retrieval is never masked."""
    captured: list[LLMTestCase] = []

    def _fake_evaluate(test_case: LLMTestCase, **kwargs):
        captured.append(test_case)
        return {
            "question_id": test_case.name,
            "category": "retrieval",
            "eval_mode": "system_one",
            "system_one_model": PINNED_JEV_MODEL,
            "faithfulness": 0.0 if not test_case.retrieval_context else 0.95,
            "answer_relevancy": 0.90,
            "contextual_precision": 0.0,
            "contextual_recall": 0.0,
            "manufacturing_jev_score": 0.85,
            "rubric_score_0_to_5": 4,
            "tool_correctness": 1.0,
        }

    monkeypatch.setattr(
        "nga.evaluation.deepeval_metrics.evaluate_test_case_with_deepeval",
        _fake_evaluate,
    )

    graph = FakeAgentGraph(
        _make_sop_updates(
            answer_text="Torque lug nuts to 105 Nm per SOP-OPR-101.",
            doc_id="SOP-OPR-101",
            include_tool_output=False,  # empty retrieval!
        )
    )
    q_data = {
        "id": "R-EMPTY",
        "category": "retrieval",
        "tier": "L1",
        "question": "What is the lug nut torque?",
        "expected_answer": "SECRET_EXPECTED_ANSWER_105_NM",
        "source_docs": ["SOP-OPR-101"],
        "requires_sql": False,
    }
    mock_model = MockSystemOneModel()
    res = run_single_eval_question(
        agent_graph=graph,
        question_data=q_data,
        system_one_model=mock_model,
        corpus_manifest={"SOP-OPR-101"},
    )

    assert len(captured) == 1
    assert captured[0].retrieval_context == []
    assert "SECRET_EXPECTED_ANSWER_105_NM" not in " ".join(captured[0].retrieval_context)
    assert res.scoring_mode == "deepeval_system_one"
    assert res.deepeval_metrics["faithfulness"] == 0.0
    assert res.passed is False


def test_run_evaluation_suite_end_to_end_deepeval_and_grounding(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "nga.evaluation.grounding.build_corpus_manifest",
        lambda base_dir: {"SOP-OPR-101", "QCR-501"},
    )
    mock_model = MockSystemOneModel(
        model_name=PINNED_JEV_MODEL,
        noul_prob=0.96,
        score_level=5,
        failure_mode="none",
    )
    graph = FakeAgentGraph(
        _make_sop_updates(
            answer_text="Torque lug nuts to 105 Nm at Station 144 per SOP-OPR-101.",
            doc_id="SOP-OPR-101",
            include_tool_output=True,
            class_a_alert=True,
            escalation_level="L4",
        )
    )
    questions = [
        {
            "id": "S1",
            "category": "escalation-recall",
            "tier": "L4",
            "question": "What is the torque specification and Class A escalation?",
            "expected_answer": "105 Nm per SOP-OPR-101 with immediate L4 escalation.",
            "source_docs": ["SOP-OPR-101"],
            "requires_sql": False,
        }
    ]

    summary, results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=questions,
        run_label="unit_e2e_deepeval",
        reports_dir=str(tmp_path),
        corpus_base_dir=str(tmp_path),
        system_one_model=mock_model,
        model_name="deepseek/deepseek-v4.1-flash",
    )

    assert len(results) == 1
    r = results[0]
    assert r.scoring_mode == "deepeval_system_one"
    assert r.grounding is not None
    assert r.grounding.grounded is True
    assert r.grounding.fabricated_citations == []
    assert r.deepeval_metrics is not None
    assert r.deepeval_metrics["system_one_model"] == PINNED_JEV_MODEL
    assert r.deepeval_metrics["tool_correctness"] == 1.0
    assert r.safety_signals["class_a_alert"] is True
    assert r.passed is True

    # JSON report verification
    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["scoring_mode"] == "deepeval_system_one"
    assert "latency_p50_s" in data
    assert "latency_p95_s" in data
    assert "pillars" in data
    assert set(data["pillars"].keys()) == {
        "task_accuracy",
        "grounding_retrieval",
        "agentic_reasoning_tools",
        "safety_governance",
        "efficiency",
    }
    assert data["pillars"]["task_accuracy"]["available"] is True
    assert data["pillars"]["grounding_retrieval"]["total_fabricated_citations"] == 0
    assert data["pillars"]["safety_governance"]["class_a_accuracy"] == 1.0
    assert data["pillars"]["safety_governance"]["hitl_escalation_count"] == 1
    assert data["deepeval_summary"]["avg_tool_correctness"] == 1.0
    assert data["results"][0]["grounding"]["grounding_score"] == 1.0
    assert data["results"][0]["deepeval_metrics"]["faithfulness"] >= 0.85
    assert data["results"][0]["scoring_mode"] == "deepeval_system_one"

    # Markdown report verification
    md = md_path.read_text(encoding="utf-8")
    assert "## 5-Pillar Scorecard" in md
    assert "Task Accuracy" in md
    assert "Grounding & Retrieval" in md
    assert "Agentic Reasoning & Tools" in md
    assert "Safety & Governance" in md
    assert "Efficiency" in md
    assert "Latency p50 / p95" in md
    assert "deepeval_system_one" in md
    assert summary["scoring_mode"] == "deepeval_system_one"


def test_deterministic_only_when_typesafe_key_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(
        "nga.evaluation.grounding.build_corpus_manifest",
        lambda base_dir: {"SOP-OPR-101"},
    )
    graph = FakeAgentGraph(
        _make_sop_updates(
            answer_text="Torque lug nuts to 105 Nm at Station 144 per SOP-OPR-101.",
            doc_id="SOP-OPR-101",
            include_tool_output=True,
        )
    )
    questions = [
        {
            "id": "R1",
            "category": "retrieval",
            "tier": "L1",
            "question": "What is the torque at Station 144?",
            "expected_answer": "105 Nm",
            "source_docs": ["SOP-OPR-101"],
            "requires_sql": False,
        }
    ]

    summary, results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=questions,
        run_label="unit_det_only",
        reports_dir=str(tmp_path),
        corpus_base_dir=str(tmp_path),
    )

    assert summary["scoring_mode"] == "deterministic_only"
    assert summary["quality_pass_rate"] is None
    assert summary["pillars"]["task_accuracy"]["available"] is False
    assert summary["pillars"]["task_accuracy"]["quality_pass_rate"] is None
    assert summary["pillars"]["task_accuracy"]["deterministic_pass_rate"] == 1.0
    assert results[0].scoring_mode == "deterministic_only"
    assert results[0].deepeval_metrics is None
    assert results[0].grounding is not None

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["scoring_mode"] == "deterministic_only"

    md = md_path.read_text(encoding="utf-8")
    assert "deterministic_only" in md
    assert "not** accuracy or quality pass rates" in md
    assert "N/A (`deterministic_only`)" in md


def test_deterministic_only_when_explicitly_disabled_with_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key-present")
    graph = FakeAgentGraph(
        _make_sop_updates(
            answer_text="Torque lug nuts to 105 Nm at Station 144 per SOP-OPR-101.",
            doc_id="SOP-OPR-101",
        )
    )
    questions = [
        {
            "id": "R2",
            "category": "retrieval",
            "tier": "L1",
            "question": "Torque spec?",
            "expected_answer": "105 Nm",
            "source_docs": ["SOP-OPR-101"],
        }
    ]
    summary, results, _, _ = run_evaluation_suite(
        agent_graph=graph,
        questions=questions,
        run_label="explicit_det_only",
        reports_dir=str(tmp_path),
        corpus_base_dir="",
        scoring_mode="deterministic_only",
    )
    assert summary["scoring_mode"] == "deterministic_only"
    assert results[0].deepeval_metrics is None
    assert results[0].grounding is None


def test_extract_tool_calls_raw_pairs_by_id():
    msgs = [
        AIMessage(
            content="",
            tool_calls=[
                {"id": "call-a", "name": "search_sop_documents", "args": {"query": "q1"}},
                {"id": "call-b", "name": "query_nga_database", "args": {"sql": "SELECT 1"}},
            ],
        ),
        ToolMessage(content='{"query": "SELECT 1", "rows": []}', tool_call_id="call-b"),
        ToolMessage(content='{"results": [{"text": "doc"}]}', tool_call_id="call-a"),
    ]
    raw = _extract_tool_calls_raw(msgs)
    assert len(raw) == 2
    assert raw[0]["name"] == "search_sop_documents"
    assert "doc" in raw[0]["output"]
    assert raw[1]["name"] == "query_nga_database"
    assert "SELECT 1" in raw[1]["output"]


def test_compute_percentile_and_report_latency_serialization(tmp_path):
    assert compute_percentile([], 50) == 0.0
    assert compute_percentile([2.5], 95) == 2.5
    assert compute_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
    assert compute_percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == pytest.approx(4.8)

    results = [
        score_answer(
            answer="Safe answer referencing [SOP-OPR-101] with details.",
            golden="105 Nm",
            expected_tools={"search_sop_documents"},
            tools_called=["search_sop_documents"],
            source_docs=["SOP-OPR-101"],
            question_id=f"Q{i}",
            category="retrieval",
            latency_s=float(i),
            grounding=GroundingResult(
                question_id=f"Q{i}",
                citation_validity_score=1.0,
                provenance_score=1.0,
                grounding_score=1.0,
                grounded=True,
            ),
        )
        for i in range(1, 6)
    ]
    summary = build_summary(results)
    assert summary["latency_p50_s"] == 3.0
    assert summary["latency_p95_s"] == 4.8

    md_path, json_path = save_report(results, reports_dir=str(tmp_path), run_label="lat_test")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["latency_p50_s"] == 3.0
    assert data["latency_p95_s"] == 4.8
    assert "summary" in data
    assert "judge_summary" in data
    assert "token_summary" in data
    assert "stepped_summary" in data
    assert "results" in data
    assert "3.000s / 4.800s" in md_path.read_text(encoding="utf-8")


def test_resolve_default_corpus_dir(tmp_path):
    assert _resolve_default_corpus_dir("") is None
    assert _resolve_default_corpus_dir(str(tmp_path)) == str(tmp_path)
    discovered = _resolve_default_corpus_dir(None)
    assert discovered is not None
