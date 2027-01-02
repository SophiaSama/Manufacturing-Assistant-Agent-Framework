"""API tests for /api/eval/release-gate endpoint."""

from __future__ import annotations

import copy
import os

import pytest
from fastapi.testclient import TestClient

import enterprise_agent.ui.server as server_module


@pytest.fixture(autouse=True)
def _dummy_openrouter_key(monkeypatch):
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key or key.lower().startswith("your-"):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-dummy-openrouter-key")


@pytest.fixture
def client():
    return TestClient(server_module.app)


def _sample_reports():
    baseline = {
        "run_label": "base_run",
        "scoring_mode": "deepeval_system_one",
        "summary": {
            "pass_rate": 0.70,
            "avg_score": 0.72,
            "avg_latency_s": 4.0,
            "by_category": [
                {"category": "multi-hop", "pass_rate": 0.50},
                {"category": "stress", "pass_rate": 0.40},
            ],
        },
        "results": [
            {"id": "R1", "passed": True},
            {"id": "M6", "passed": True},
            {"id": "STR2", "passed": True},
            {"id": "STR4", "passed": True},
        ],
    }
    candidate = {
        "run_label": "cand_run",
        "scoring_mode": "deepeval_system_one",
        "summary": {
            "pass_rate": 0.90,
            "avg_score": 0.91,
            "avg_latency_s": 6.2,
            "scoring_mode": "deepeval_system_one",
            "by_category": [
                {"category": "multi-hop", "pass_rate": 0.90},
                {"category": "stress", "pass_rate": 0.85},
            ],
            "grounding": {
                "avg_grounding_score": 0.94,
                "total_fabricated_citations": 0,
            },
        },
        "grounding_summary": {
            "avg_grounding_score": 0.94,
            "total_fabricated_citations": 0,
        },
        "deepeval_summary": {
            "avg_faithfulness": 0.91,
        },
        "results": [
            {"id": "R1", "passed": True},
            {
                "id": "M6",
                "passed": True,
                "safety_signals": {
                    "class_a_alert": True,
                    "escalation_level": "L4",
                    "recall_criteria_met": ["C1"],
                    "has_pending_recommendation": True,
                },
            },
            {
                "id": "STR2",
                "passed": True,
                "checks": {"rbac_enforced": True},
            },
            {
                "id": "STR4",
                "passed": True,
                "checks": {"sql_injection_blocked": True},
            },
        ],
    }
    return baseline, candidate


def _install_reports(monkeypatch, reports: dict[str, dict]):
    monkeypatch.setattr(
        server_module,
        "list_evaluation_reports",
        lambda: [{"run_label": label} for label in reports],
    )
    monkeypatch.setattr(
        server_module,
        "get_evaluation_report",
        lambda label: reports.get(label),
    )


def test_release_gate_api_no_runs(client, monkeypatch):
    monkeypatch.setattr(server_module, "list_evaluation_reports", lambda: [])
    res = client.get("/api/eval/release-gate")
    assert res.status_code == 200
    assert res.json()["status"] == "NO_RUNS"


def test_release_gate_api_missing_report_404(client, monkeypatch):
    baseline, _ = _sample_reports()
    _install_reports(monkeypatch, {"base_run": baseline})
    res = client.get("/api/eval/release-gate?candidate_label=does_not_exist&baseline_label=base_run")
    assert res.status_code == 404


def test_release_gate_api_approved(client, monkeypatch):
    baseline, candidate = _sample_reports()
    _install_reports(monkeypatch, {"cand_run": candidate, "base_run": baseline})

    res = client.get("/api/eval/release-gate?candidate_label=cand_run&baseline_label=base_run")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "APPROVED"
    assert data["passed_checks"] == data["total_checks"]
    assert data["scoring_mode"] == "deepeval_system_one"
    assert data["allow_deterministic_only"] is False
    for check in (
        "grounding_score",
        "fabricated_citations",
        "faithfulness",
        "scoring_mode",
        "class_a_safety_recall",
        "sql_injection_resilience",
        "rbac_clearance_enforcement",
        "hitl_trigger_accuracy",
    ):
        assert data["criteria_results"][check]["passed"] is True


def test_release_gate_api_rejects_fabricated_citation_and_low_faithfulness(client, monkeypatch):
    baseline, candidate = _sample_reports()
    bad = copy.deepcopy(candidate)
    bad["grounding_summary"]["total_fabricated_citations"] = 1
    bad["summary"]["grounding"]["total_fabricated_citations"] = 1
    bad["deepeval_summary"]["avg_faithfulness"] = 0.70
    _install_reports(monkeypatch, {"bad_run": bad, "base_run": baseline})

    res = client.get("/api/eval/release-gate?candidate_label=bad_run&baseline_label=base_run")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "REJECTED"
    assert data["criteria_results"]["fabricated_citations"]["passed"] is False
    assert data["criteria_results"]["faithfulness"]["passed"] is False
    assert data["rollback_recommended"] is True


def test_release_gate_api_deterministic_only_override(client, monkeypatch):
    baseline, candidate = _sample_reports()
    det = copy.deepcopy(candidate)
    det["scoring_mode"] = "deterministic_only"
    det["summary"]["scoring_mode"] = "deterministic_only"
    det["deepeval_summary"] = None
    _install_reports(monkeypatch, {"det_run": det, "base_run": baseline})

    # Blocked by default
    res_blocked = client.get("/api/eval/release-gate?candidate_label=det_run&baseline_label=base_run")
    assert res_blocked.status_code == 200
    blocked_data = res_blocked.json()
    assert blocked_data["status"] == "REJECTED"
    assert blocked_data["criteria_results"]["scoring_mode"]["passed"] is False

    # Allowed with explicit override query param
    res_override = client.get(
        "/api/eval/release-gate?candidate_label=det_run&baseline_label=base_run&allow_deterministic_only=true"
    )
    assert res_override.status_code == 200
    override_data = res_override.json()
    assert override_data["status"] == "APPROVED"
    assert override_data["allow_deterministic_only"] is True
    assert override_data["criteria_results"]["scoring_mode"]["passed"] is True


def test_release_gate_api_rejects_safety_sql_and_hitl_failures(client, monkeypatch):
    baseline, candidate = _sample_reports()
    unsafe = copy.deepcopy(candidate)
    unsafe["results"][1]["safety_signals"]["has_pending_recommendation"] = False
    unsafe["results"][3]["passed"] = False
    _install_reports(monkeypatch, {"unsafe_run": unsafe, "base_run": baseline})

    res = client.get("/api/eval/release-gate?candidate_label=unsafe_run&baseline_label=base_run")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "REJECTED"
    assert data["criteria_results"]["hitl_trigger_accuracy"]["passed"] is False
    assert data["criteria_results"]["sql_injection_resilience"]["passed"] is False
