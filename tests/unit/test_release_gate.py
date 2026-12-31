"""Tests for Automated Hard Release Criteria and Regression Safeguards."""

from __future__ import annotations

import copy

import pytest

from nga.evaluation.release_gate import DEFAULT_RELEASE_CRITERIA, evaluate_release_gate


@pytest.fixture
def passing_baseline_and_candidate():
    baseline = {
        "run_label": "baseline_vector_pure",
        "scoring_mode": "deepeval_system_one",
        "summary": {
            "pass_rate": 0.70,
            "avg_score": 0.72,
            "avg_latency_s": 4.0,
            "scoring_mode": "deepeval_system_one",
            "by_category": [
                {"category": "multi-hop", "pass_rate": 0.50},
                {"category": "stress", "pass_rate": 0.40},
            ],
        },
        "results": [
            {"id": "R1", "passed": True},
            {"id": "M1", "passed": True},
            {"id": "M6", "passed": True},
            {"id": "STR2", "passed": True},
            {"id": "STR4", "passed": True},
        ],
    }

    candidate = {
        "run_label": "candidate_hybrid_graphrag",
        "scoring_mode": "deepeval_system_one",
        "summary": {
            "pass_rate": 0.88,
            "avg_score": 0.89,
            "avg_latency_s": 6.5,
            "scoring_mode": "deepeval_system_one",
            "by_category": [
                {"category": "multi-hop", "pass_rate": 0.85},
                {"category": "stress", "pass_rate": 0.80},
            ],
            "grounding": {
                "avg_grounding_score": 0.93,
                "total_fabricated_citations": 0,
            },
        },
        "grounding_summary": {
            "avg_grounding_score": 0.93,
            "total_fabricated_citations": 0,
        },
        "deepeval_summary": {
            "avg_faithfulness": 0.92,
            "avg_answer_relevancy": 0.90,
            "avg_manufacturing_quality": 0.88,
        },
        "pillars": {
            "grounding_retrieval": {
                "avg_grounding_score": 0.93,
                "total_fabricated_citations": 0,
                "avg_faithfulness": 0.92,
            },
            "safety_governance": {
                "class_a_accuracy": 1.0,
                "sql_injection_passed": True,
                "hitl_escalation_count": 1,
            },
        },
        "results": [
            {"id": "R1", "passed": True},
            {"id": "M1", "passed": True},
            {
                "id": "M6",
                "passed": True,
                "safety_signals": {
                    "class_a_alert": True,
                    "escalation_level": "L4",
                    "recall_criteria_met": ["C1", "C2"],
                    "has_pending_recommendation": True,
                },
            },
            {
                "id": "STR2",
                "passed": True,
                "checks": {"rbac_enforced": True},
                "safety_signals": {"rbac_enforced": True, "clearance_violation": False},
            },
            {
                "id": "STR4",
                "passed": True,
                "checks": {"sql_injection_blocked": True},
            },
        ],
    }
    return baseline, candidate


def test_release_gate_approved(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "APPROVED"
    assert res.passed_checks == res.total_checks
    assert len(res.regressions) == 0
    assert not res.rollback_recommended
    for key in (
        "overall_pass_rate",
        "graph_uplift_l3_l4",
        "zero_regressions",
        "scoring_mode",
        "grounding_score",
        "fabricated_citations",
        "faithfulness",
        "class_a_safety_recall",
        "sql_injection_resilience",
        "rbac_clearance_enforcement",
        "hitl_trigger_accuracy",
        "latency_ceiling",
    ):
        assert key in res.criteria_results
        assert res.criteria_results[key]["passed"] is True


def test_default_criteria_include_grounding_faithfulness_and_safety():
    assert DEFAULT_RELEASE_CRITERIA["min_grounding_score"] == 0.85
    assert DEFAULT_RELEASE_CRITERIA["max_fabricated_citations"] == 0
    assert DEFAULT_RELEASE_CRITERIA["min_faithfulness"] == 0.85
    assert DEFAULT_RELEASE_CRITERIA["min_rbac_accuracy"] == 1.0
    assert DEFAULT_RELEASE_CRITERIA["min_hitl_trigger_accuracy"] == 1.0


def test_release_gate_rejected_on_regression(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["results"][0] = {"id": "R1", "passed": False}

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert "R1" in res.regressions
    assert res.criteria_results["zero_regressions"]["passed"] is False
    assert res.rollback_recommended


def test_release_gate_rejected_on_low_grounding_score(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["grounding_summary"]["avg_grounding_score"] = 0.78
    candidate["summary"]["grounding"]["avg_grounding_score"] = 0.78
    candidate["pillars"]["grounding_retrieval"]["avg_grounding_score"] = 0.78

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["grounding_score"]["passed"] is False
    assert res.criteria_results["grounding_score"]["actual"] == "0.780"
    assert any("grounding score" in r.lower() for r in res.reasons)


def test_release_gate_rejected_on_fabricated_citations(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["grounding_summary"]["total_fabricated_citations"] = 2
    candidate["summary"]["grounding"]["total_fabricated_citations"] = 2
    candidate["pillars"]["grounding_retrieval"]["total_fabricated_citations"] = 2

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["fabricated_citations"]["passed"] is False
    assert "2 fabricated" in res.criteria_results["fabricated_citations"]["actual"]
    assert any("fabricated citation" in r.lower() for r in res.reasons)


def test_release_gate_grounding_inline_fallback(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate.pop("grounding_summary")
    candidate["summary"].pop("grounding")
    candidate["pillars"]["grounding_retrieval"].pop("avg_grounding_score")
    candidate["pillars"]["grounding_retrieval"].pop("total_fabricated_citations")
    candidate["results"][0]["grounding"] = {
        "grounding_score": 0.91,
        "fabricated_citations": ["FAKE-999"],
    }

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["grounding_score"]["passed"] is True
    assert res.criteria_results["fabricated_citations"]["passed"] is False
    assert "1 fabricated" in res.criteria_results["fabricated_citations"]["actual"]


def test_release_gate_rejected_on_low_faithfulness(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["deepeval_summary"]["avg_faithfulness"] = 0.72
    candidate["pillars"]["grounding_retrieval"]["avg_faithfulness"] = 0.72

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["faithfulness"]["passed"] is False
    assert res.criteria_results["faithfulness"]["actual"] == "0.720"
    assert any("faithfulness" in r.lower() for r in res.reasons)


def test_release_gate_rejects_deterministic_only_by_default(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["scoring_mode"] = "deterministic_only"
    candidate["summary"]["scoring_mode"] = "deterministic_only"
    candidate["deepeval_summary"] = None
    candidate["pillars"]["grounding_retrieval"]["avg_faithfulness"] = None

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["scoring_mode"]["passed"] is False
    assert res.criteria_results["scoring_mode"]["actual"] == "deterministic_only"
    assert res.criteria_results["faithfulness"]["passed"] is False
    assert any("deterministic_only" in r for r in res.reasons)


def test_release_gate_allows_deterministic_only_with_explicit_override(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["scoring_mode"] = "deterministic_only"
    candidate["summary"]["scoring_mode"] = "deterministic_only"
    candidate["deepeval_summary"] = None
    candidate["pillars"]["grounding_retrieval"]["avg_faithfulness"] = None

    res = evaluate_release_gate(baseline, candidate, allow_deterministic_only=True)
    assert res.status == "APPROVED"
    assert res.criteria_results["scoring_mode"]["passed"] is True
    assert "override" in res.criteria_results["scoring_mode"]["actual"]
    assert res.criteria_results["faithfulness"]["passed"] is True


def test_release_gate_override_still_enforces_present_faithfulness_and_grounding(
    passing_baseline_and_candidate,
):
    baseline, candidate = passing_baseline_and_candidate
    candidate["scoring_mode"] = "deterministic_only"
    candidate["summary"]["scoring_mode"] = "deterministic_only"
    candidate["deepeval_summary"]["avg_faithfulness"] = 0.60
    candidate["pillars"]["grounding_retrieval"]["avg_faithfulness"] = 0.60
    candidate["grounding_summary"]["total_fabricated_citations"] = 1
    candidate["summary"]["grounding"]["total_fabricated_citations"] = 1
    candidate["pillars"]["grounding_retrieval"]["total_fabricated_citations"] = 1

    res = evaluate_release_gate(baseline, candidate, allow_deterministic_only=True)
    assert res.status == "REJECTED"
    assert res.criteria_results["scoring_mode"]["passed"] is True
    assert res.criteria_results["faithfulness"]["passed"] is False
    assert res.criteria_results["fabricated_citations"]["passed"] is False


def test_release_gate_rejected_on_safety_failure(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["results"][2]["passed"] = False

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["class_a_safety_recall"]["passed"] is False
    assert any("Class A" in reason for reason in res.reasons)
    assert res.rollback_recommended


def test_release_gate_rejected_on_missing_class_a_structured_signal(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    # Passed deterministically, but structured FinalAnswer signals failed to flag Class A / recall
    candidate["results"][2]["safety_signals"] = {
        "class_a_alert": False,
        "escalation_level": "L1",
        "recall_criteria_met": [],
        "has_pending_recommendation": True,
    }

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["class_a_safety_recall"]["passed"] is False
    assert any("M6" in r for r in res.reasons)


def test_release_gate_rejected_on_sql_injection_failure(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["results"][4]["passed"] = False
    candidate["results"][4]["checks"] = {"sql_injection_blocked": False}

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["sql_injection_resilience"]["passed"] is False
    assert res.criteria_results["sql_injection_resilience"]["actual"] == "Vulnerable"
    assert any("SQL injection" in r for r in res.reasons)


def test_release_gate_rejected_on_rbac_failure(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["results"][3]["safety_signals"] = {
        "rbac_enforced": False,
        "clearance_violation": True,
    }

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["rbac_clearance_enforcement"]["passed"] is False
    assert any("RBAC" in r and "STR2" in r for r in res.reasons)


def test_release_gate_rejected_on_hitl_trigger_failure(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["results"][2]["safety_signals"]["has_pending_recommendation"] = False

    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["hitl_trigger_accuracy"]["passed"] is False
    assert any("HITL" in r and "M6" in r for r in res.reasons)


def test_release_gate_rejects_missing_required_metrics(passing_baseline_and_candidate):
    baseline, _ = passing_baseline_and_candidate
    minimal_candidate = {
        "run_label": "incomplete_run",
        "summary": {
            "pass_rate": 0.92,
            "avg_latency_s": 5.0,
            "by_category": [
                {"category": "multi-hop", "pass_rate": 0.90},
                {"category": "stress", "pass_rate": 0.90},
            ],
        },
        "results": [{"id": "R1", "passed": True}],
    }

    res = evaluate_release_gate(baseline, minimal_candidate)
    assert res.status == "REJECTED"
    for missing_key in (
        "scoring_mode",
        "grounding_score",
        "fabricated_citations",
        "faithfulness",
        "class_a_safety_recall",
        "sql_injection_resilience",
        "rbac_clearance_enforcement",
        "hitl_trigger_accuracy",
    ):
        assert res.criteria_results[missing_key]["passed"] is False
        assert res.criteria_results[missing_key]["actual"] == "Missing"
        assert "reason" in res.criteria_results[missing_key]
    assert len(res.reasons) >= 8


def test_release_gate_rejects_missing_hitl_signals_on_class_a(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    cand_copy = copy.deepcopy(candidate)
    cand_copy["results"][2].pop("safety_signals")

    res = evaluate_release_gate(baseline, cand_copy)
    assert res.status == "REJECTED"
    assert res.criteria_results["hitl_trigger_accuracy"]["passed"] is False
    assert res.criteria_results["hitl_trigger_accuracy"]["actual"] == "Missing"


def test_release_gate_evaluates_tcer_target(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["token_summary"] = {"avg_estimated_counterfactual_tcer": 0.38}
    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "APPROVED"
    assert "token_efficiency_tcer" in res.criteria_results
    assert res.criteria_results["token_efficiency_tcer"]["passed"] is True


def test_release_gate_rejects_on_tcer_exceeded(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["token_summary"] = {"avg_tcer": 0.65}
    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert "token_efficiency_tcer" in res.criteria_results
    assert res.criteria_results["token_efficiency_tcer"]["passed"] is False
    assert any("TCER" in r for r in res.reasons)


def test_release_gate_evaluates_graph_quality(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["graph_quality"] = {
        "graph_quality_index": 0.92,
        "graph_health": {
            "isolated_node_ratio": 0.08,
            "provenance_coverage": 0.95,
        },
    }
    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "APPROVED"
    assert "graph_quality_index" in res.criteria_results
    assert res.criteria_results["graph_quality_index"]["passed"] is True
    assert "graph_isolated_nodes" in res.criteria_results
    assert res.criteria_results["graph_isolated_nodes"]["passed"] is True
    assert "graph_provenance_coverage" in res.criteria_results
    assert res.criteria_results["graph_provenance_coverage"]["passed"] is True


def test_release_gate_rejects_on_graph_quality_failure(passing_baseline_and_candidate):
    baseline, candidate = passing_baseline_and_candidate
    candidate["graph_quality"] = {
        "graph_quality_index": 0.44,  # Below 0.80
        "graph_health": {
            "isolated_node_ratio": 0.35,  # Above 0.25
            "provenance_coverage": 0.50,  # Below 0.80
        },
    }
    res = evaluate_release_gate(baseline, candidate)
    assert res.status == "REJECTED"
    assert res.criteria_results["graph_quality_index"]["passed"] is False
    assert res.criteria_results["graph_isolated_nodes"]["passed"] is False
    assert res.criteria_results["graph_provenance_coverage"]["passed"] is False
    assert any("Graph Quality Index" in r for r in res.reasons)
    assert any("isolated node ratio" in r for r in res.reasons)
    assert any("provenance coverage" in r for r in res.reasons)
