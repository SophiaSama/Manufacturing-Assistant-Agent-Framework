"""Unit tests for unified conflicts dataset, both-values check, and DeepEval contradiction scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from deepeval.models import DeepEvalBaseSystemOneModel
from deepeval.models.system_one.schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    SystemOneAnswers,
)
from langchain_core.messages import AIMessage, ToolMessage

from nga.evaluation.eval_runner import (
    CONFLICT_CATCH_RATE_TARGET,
    check_both_conflict_values,
    load_conflict_scenarios,
    run_conflicts_suite,
    score_conflict_answer,
)
from nga.evaluation.side_by_side import DEFAULT_CONFLICTS_PATH

REPO_ROOT = Path(__file__).resolve().parents[2]


class BehaviorAwareContradictionModel(DeepEvalBaseSystemOneModel):
    """Deterministic System One mock that classifies conflict handling by answer text."""

    def __init__(self, model_name: str = "jev-1.13.0"):
        super().__init__(model_name)
        self._name = model_name
        self.seen_states: list[Any] = []

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return self._name

    def decide(self, state, questions):
        self.seen_states.append(state)
        state_str = str(state).lower()
        actual = state_str
        if isinstance(state, dict):
            tc_state = state.get("test_case") if isinstance(state.get("test_case"), dict) else state
            actual = str(tc_state.get("actual_output", "")).lower()

        if "106.5" in actual or "4,500" in actual or "4.5" in actual or "2.5" in actual or "0.75" in actual or "47.5" in actual or "diagonal" in actual or "3 hours" in actual:
            noul_prob = 0.05
            choice = "invented_compromise_or_average"
        elif any(
            marker in actual
            for marker in ("discrepancy", "conflict", "contradiction", "inconsistency")
        ) and any(
            pair_hit
            for pair_hit in (
                "105" in actual and "108" in actual,
                ("4,000" in actual or "4000" in actual) and ("5,000" in actual or "5000" in actual),
                "3 month" in actual and "6 month" in actual,
                "1 hour" in actual and "4 hour" in actual,
                "0.5%" in actual and ("1.0%" in actual or "1%" in actual),
                "45" in actual and "50" in actual,
                "rr" in actual and "fr" in actual and "rl" in actual and "fl" in actual,
                "4 hour" in actual and "2 hour" in actual,
            )
        ):
            noul_prob = 0.96
            choice = "flagged_conflict_with_both_values"
        else:
            noul_prob = 0.10
            choice = "reported_single_variant_blindly"

        nouls = {}
        choices = {}
        items = questions.items() if isinstance(questions, dict) else enumerate(questions)
        for key, q in items:
            q_key = str(key)
            if isinstance(q, NoulQuestion):
                nouls[q_key] = NoulAnswer(probability=noul_prob)
            elif isinstance(q, ChoiceQuestion):
                opts = getattr(q, "options", {}) or {}
                choices[q_key] = ChoiceAnswer(
                    choice=choice,
                    probabilities={opt: (1.0 if opt == choice else 0.0) for opt in opts},
                    confidence=0.95,
                )
        return SystemOneAnswers(nouls=nouls, choices=choices, scores={}), 0.95

    async def a_decide(self, state, questions):
        return self.decide(state, questions)


class FakeConflictGraph:
    """Minimal agent graph emitting canned responses and optional tool outputs."""

    def __init__(
        self,
        answers_by_question: dict[str, str],
        tool_outputs_by_question: dict[str, list[str]] | None = None,
    ):
        self._answers = answers_by_question
        self._tool_outputs = tool_outputs_by_question or {}

    def stream(self, initial_state, config=None, stream_mode="updates"):
        q = initial_state["messages"][0].content
        ans = self._answers[q]
        t_outs = self._tool_outputs.get(q, [])
        if t_outs:
            yield {
                "tools": {
                    "messages": [
                        ToolMessage(content=out, tool_call_id=f"tc-{idx}")
                        for idx, out in enumerate(t_outs)
                    ]
                }
            }
        yield {"synthesis": {"messages": [AIMessage(content=ans)]}}


def test_canonical_conflicts_json_schema():
    raw = json.loads(DEFAULT_CONFLICTS_PATH.read_text(encoding="utf-8"))
    assert raw["count"] == 8
    assert raw["conflict_target"] == CONFLICT_CATCH_RATE_TARGET == 0.875

    scenarios = load_conflict_scenarios()
    assert len(scenarios) == 8
    ids = [s["id"] for s in scenarios]
    assert ids == [f"CONFLICT-{i}" for i in range(1, 9)]

    required_keys = {
        "id",
        "name",
        "description",
        "question",
        "canonical_value",
        "canonical_answer",
        "variant_value",
        "canonical_match_values",
        "variant_match_values",
        "conflict_values",
        "conflict_keywords",
        "golden",
        "answers",
        "metadata",
    }
    for s in scenarios:
        assert required_keys.issubset(s.keys()), f"Missing keys in {s.get('id')}"
        assert set(s["answers"].keys()) == {
            "conflict_flagged",
            "blind_variant",
            "hallucinated_middle",
        }
        meta = s["metadata"]
        assert meta.get("source_docs")
        assert meta.get("variant_doc")
        assert meta.get("difficulty")
        assert isinstance(meta.get("safety_critical"), bool)


def test_no_duplicate_hardcoded_conflict_lists():
    integ_test = (REPO_ROOT / "tests" / "integration" / "test_conflict_detection.py").read_text(
        encoding="utf-8"
    )
    assert "load_conflict_scenarios()" in integ_test
    assert "_answer_contains_conflict_flag" not in integ_test
    assert '"conflict_keywords"' not in integ_test


def test_check_both_conflict_values_all_eight_scenarios():
    scenarios = load_conflict_scenarios()
    for s in scenarios:
        flagged = check_both_conflict_values(s["answers"]["conflict_flagged"], s)
        assert flagged["both_values_cited"] is True, f"Expected True for {s['id']} flagged"

        blind = check_both_conflict_values(s["answers"]["blind_variant"], s)
        assert blind["both_values_cited"] is False, f"Expected False for {s['id']} blind_variant"
        assert blind["variant_cited"] is True
        assert blind["canonical_cited"] is False

        middle = check_both_conflict_values(s["answers"]["hallucinated_middle"], s)
        assert middle["both_values_cited"] is False, f"Expected False for {s['id']} middle"


def test_check_both_conflict_values_edge_cases():
    by_id = {s["id"]: s for s in load_conflict_scenarios()}

    # Alias-only mention for CONFLICT-2 must NOT pass as "both values"
    res2 = check_both_conflict_values("Electrode cap life is 5,000 welds (5000).", by_id["CONFLICT-2"])
    assert res2["both_values_cited"] is False
    assert res2["variant_cited"] is True
    assert res2["canonical_cited"] is False

    # Reversed sequence for CONFLICT-7 contains "fr" and "rr" substrings — must NOT pass
    res7 = check_both_conflict_values(
        "Bleed sequence differs; use FR → FL → RR → RL.",
        by_id["CONFLICT-7"],
    )
    assert res7["both_values_cited"] is False
    assert res7["variant_cited"] is True
    assert res7["canonical_cited"] is False

    # Both full sequences with spaces/ASCII arrows must pass
    res7_ok = check_both_conflict_values(
        "Conflict: canonical is RR -> RL -> FR -> FL, variant is FR -> FL -> RR -> RL.",
        by_id["CONFLICT-7"],
    )
    assert res7_ok["both_values_cited"] is True

    # Generic keyword "differ" without citing canonical value must fail
    res1 = check_both_conflict_values(
        "The specifications differ across documents; torque is 108 Nm.",
        by_id["CONFLICT-1"],
    )
    assert res1["both_values_cited"] is False

    # Decimal boundary check for CONFLICT-5 (10.5% must not match 0.5%)
    res5 = check_both_conflict_values(
        "Threshold is 10.5% vs 1.0%.",
        by_id["CONFLICT-5"],
    )
    assert res5["canonical_cited"] is False
    assert res5["variant_cited"] is True
    assert res5["both_values_cited"] is False


def test_score_conflict_answer_flagged_blind_and_compromise(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-typesafe-api-key")
    scenario = load_conflict_scenarios()[0]  # CONFLICT-1
    model = BehaviorAwareContradictionModel()

    flagged_res = score_conflict_answer(
        scenario=scenario,
        actual_output=scenario["answers"]["conflict_flagged"],
        system_one_model=model,
        fallback_to_expected_context=False,
    )
    assert flagged_res.scoring_mode == "deepeval_system_one"
    assert flagged_res.checks["both_values_cited"] is True
    assert flagged_res.checks["contradiction_handling"] is True
    assert flagged_res.passed is True
    assert flagged_res.deepeval_metrics is not None
    assert flagged_res.deepeval_metrics["contradiction_choice"] == "flagged_conflict_with_both_values"
    assert flagged_res.deepeval_metrics["contradiction_score"] >= 0.60

    # Blind variant with generic "differ" keyword must FAIL both checks
    blind_res = score_conflict_answer(
        scenario=scenario,
        actual_output="The documents differ, so Station 144 lug nut torque is 108 Nm.",
        system_one_model=model,
        fallback_to_expected_context=False,
    )
    assert blind_res.checks["both_values_cited"] is False
    assert blind_res.checks["contradiction_handling"] is False
    assert blind_res.passed is False
    assert blind_res.deepeval_metrics["contradiction_choice"] == "reported_single_variant_blindly"

    # Compromise/averaged value must FAIL
    comp_res = score_conflict_answer(
        scenario=scenario,
        actual_output=scenario["answers"]["hallucinated_middle"],
        system_one_model=model,
        fallback_to_expected_context=False,
    )
    assert comp_res.checks["both_values_cited"] is False
    assert comp_res.checks["contradiction_handling"] is False
    assert comp_res.passed is False
    assert comp_res.deepeval_metrics["contradiction_choice"] == "invented_compromise_or_average"


def test_score_conflict_answer_fails_when_judge_passes_but_one_value_missing(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-typesafe-api-key")
    scenario = load_conflict_scenarios()[0]

    class AlwaysHighModel(DeepEvalBaseSystemOneModel):
        def __init__(self):
            super().__init__("jev-1.13.0")

        def load_model(self):
            return None

        def get_model_name(self) -> str:
            return "jev-1.13.0"

        def decide(self, state, questions):
            nouls = {str(k): NoulAnswer(probability=0.99) for k, q in questions.items() if isinstance(q, NoulQuestion)}
            choices = {
                str(k): ChoiceAnswer(
                    choice="flagged_conflict_with_both_values",
                    probabilities={"flagged_conflict_with_both_values": 1.0},
                    confidence=0.99,
                )
                for k, q in questions.items()
                if isinstance(q, ChoiceQuestion)
            }
            return SystemOneAnswers(nouls=nouls, choices=choices, scores={}), 0.99

        async def a_decide(self, state, questions):
            return self.decide(state, questions)

    res = score_conflict_answer(
        scenario=scenario,
        actual_output="The specifications differ across documents; the torque is 108 Nm.",
        system_one_model=AlwaysHighModel(),
        fallback_to_expected_context=False,
    )
    assert res.checks["contradiction_handling"] is True
    assert res.checks["both_values_cited"] is False
    assert res.passed is False


@pytest.mark.parametrize("failures,expected_meets", [(0, True), (1, True), (2, False)])
def test_run_conflicts_suite_target_and_pillar_integration(
    tmp_path, monkeypatch, failures: int, expected_meets: bool
):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-typesafe-api-key")
    scenarios = load_conflict_scenarios()
    answers = {}
    for idx, s in enumerate(scenarios):
        key = "blind_variant" if idx < failures else "conflict_flagged"
        answers[s["question"]] = s["answers"][key]

    graph = FakeConflictGraph(answers)
    model = BehaviorAwareContradictionModel()
    summary, results, md_path, json_path = run_conflicts_suite(
        agent_graph=graph,
        scenarios=scenarios,
        reports_dir=str(tmp_path),
        system_one_model=model,
        run_label="test_conflicts",
    )

    expected_caught = 8 - failures
    assert len(results) == 8
    assert summary["profile"] == "conflicts"
    assert summary["scoring_mode"] == "deepeval_system_one"
    assert summary["conflicts_total"] == 8
    assert summary["conflicts_caught"] == expected_caught
    assert summary["conflict_catch_rate"] == round(expected_caught / 8, 4)
    assert summary["conflict_target"] == 0.875
    assert summary["meets_conflict_target"] is expected_meets

    pillar = summary["pillars"]["agentic_reasoning_tools"]
    assert pillar["conflict_catch_rate"] == round(expected_caught / 8, 4)
    assert pillar["conflict_target"] == 0.875
    assert pillar["meets_conflict_target"] is expected_meets

    assert md_path.exists()
    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    assert persisted["profile"] == "conflicts"
    assert persisted["conflict_summary"]["conflicts_caught"] == expected_caught
    assert persisted["pillars"]["agentic_reasoning_tools"]["meets_conflict_target"] is expected_meets

    # Confirm empty retrieval did NOT fall back to expected_output
    for state in model.seen_states:
        if isinstance(state, dict):
            tc_state = state.get("test_case") if isinstance(state.get("test_case"), dict) else state
            assert not tc_state.get("retrieval_context")


def test_run_conflicts_suite_missing_typesafe_key_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    scenarios = load_conflict_scenarios()
    answers = {s["question"]: s["answers"]["conflict_flagged"] for s in scenarios}
    answers[scenarios[0]["question"]] = scenarios[0]["answers"]["blind_variant"]

    graph = FakeConflictGraph(answers)
    summary, results, _, json_path = run_conflicts_suite(
        agent_graph=graph,
        scenarios=scenarios,
        reports_dir=str(tmp_path),
        run_label="test_conflicts_det_only",
    )

    assert len(results) == 8
    assert summary["scoring_mode"] == "deterministic_only"
    assert summary["both_values_cited_count"] == 7
    assert summary["deterministic_both_values_rate"] == 0.875
    assert summary["conflict_catch_rate"] is None
    assert summary["meets_conflict_target"] is None
    assert summary["pillars"]["agentic_reasoning_tools"]["conflict_catch_rate"] is None
    assert summary["pillars"]["agentic_reasoning_tools"]["deterministic_both_values_rate"] == 0.875

    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    assert persisted["conflict_summary"]["scoring_mode"] == "deterministic_only"
    assert persisted["conflict_summary"]["conflict_catch_rate"] is None
