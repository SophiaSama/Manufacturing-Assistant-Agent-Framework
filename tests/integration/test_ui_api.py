"""Tests for NGA Manufacturing Assistant Web Interface endpoints."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nga.evaluation.eval_runner import compare_evaluation_runs, load_eval_questions
from nga.memory.decision_log import (
    get_decision_by_id,
    get_decisions,
    init_decision_log,
    insert_recommendation,
    update_decision,
)
from nga.ui.server import app


@pytest.fixture(autouse=True)
def _dummy_openrouter_key(monkeypatch):
    """Provide a dummy OpenRouter key when none is configured.

    These endpoint tests never call the LLM, but ``ctx.setup()`` runs
    ``Settings.from_env()``, which rejects a missing/placeholder key in
    Cloud mode (e.g., CI runs without secrets).
    """
    import os

    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key or key.lower().startswith("your-"):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-dummy-openrouter-key")


@pytest.fixture
def client():
    return TestClient(app)


def test_get_roles(client):
    response = client.get("/api/roles")
    assert response.status_code == 200
    data = response.json()
    assert "roles" in data
    role_ids = [r["id"] for r in data["roles"]]
    assert "operator" in role_ids
    assert "technician" in role_ids
    assert "engineer" in role_ids
    assert "manager" in role_ids


def test_get_domain_bootstrap(client):
    response = client.get("/api/domain/bootstrap")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "display_name" in data
    assert "metrics" in data
    metric_ids = [m["id"] for m in data["metrics"]]
    assert "faithfulness" in metric_ids
    assert "domain_quality" in metric_ids
    assert data["eval_engine"] == "deepeval"



def test_get_status(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "environment" in data
    assert "database" in data


def test_decision_log_and_hil_flow():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "app_state.db")
        init_decision_log(db_path)

        # Insert a standard recommendation
        d1_id = insert_recommendation(
            db_path,
            question="What is the torque spec on Station 144?",
            recommendation="Quarantine batch AU25-0015 per SOP-OPR-158.",
            category="TORQUE",
            user_role="technician",
            class_a_alert=False,
            escalation_level="L2",
        )
        assert d1_id > 0

        # Insert a Class A recommendation
        d2_id = insert_recommendation(
            db_path,
            question="Brake fluid moisture is 2.1%.",
            recommendation="Immediate stop-ship and Level 4 escalation.",
            category="BRAKE_SAFETY",
            user_role="engineer",
            class_a_alert=True,
            escalation_level="L4",
        )
        assert d2_id > d1_id

        # Query all
        all_decs = get_decisions(db_path)
        assert len(all_decs) == 2

        # Query single
        d2 = get_decision_by_id(db_path, d2_id)
        assert d2 is not None
        assert d2["class_a_alert"] == 1
        assert d2["status"] == "pending"

        # Update decision
        update_decision(db_path, d2_id, status="approved", approver="Eng-101 (Elena Rostova)")
        d2_updated = get_decision_by_id(db_path, d2_id)
        assert d2_updated["status"] == "approved"
        assert "Elena Rostova" in d2_updated["approver"]


def test_hil_action_api(client, monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "app_state.db")
        init_decision_log(db_path)

        dec_id = insert_recommendation(
            db_path,
            question="Engine mount bolt torque drift",
            recommendation="Halt line station 127 and re-audit 10 units",
            category="ASSEMBLY",
            user_role="operator",
            class_a_alert=True,
            escalation_level="L4",
        )

        import dataclasses

        from nga.ui.server import ctx
        ctx.setup()
        new_settings = dataclasses.replace(ctx.settings, app_state_db_path=db_path)
        monkeypatch.setattr(ctx, "settings", new_settings)

        # 1. Reject without justification on Class A should fail (HTTP 400)
        res_fail = client.post(
            f"/api/decisions/{dec_id}/action",
            json={"action": "rejected", "approver": "Op-42", "reason": ""},
        )
        assert res_fail.status_code == 400

        # 2. Reject without approver on Class A should fail (HTTP 400)
        res_fail2 = client.post(
            f"/api/decisions/{dec_id}/action",
            json={"action": "approved", "approver": "", "reason": "Looks good"},
        )
        assert res_fail2.status_code == 400

        # 3. Valid authorization
        res_ok = client.post(
            f"/api/decisions/{dec_id}/action",
            json={"action": "approved", "approver": "MGR-01 (Marcus Vance)", "reason": "Containment verified"},
        )
        assert res_ok.status_code == 200
        data = res_ok.json()
        assert data["success"] is True
        assert data["decision"]["status"] == "approved"


def test_eval_questions_loading():
    all_q = load_eval_questions()
    assert len(all_q) >= 70

    retrieval_q = load_eval_questions(category="retrieval")
    assert len(retrieval_q) > 0
    assert all(q["category"] == "retrieval" for q in retrieval_q)

    smoke_q = load_eval_questions(smoke_test=True)
    assert len(smoke_q) == 6
    # Distinct categories in smoke test
    categories = {q["category"] for q in smoke_q}
    assert len(categories) == 6


def test_eval_compare_logic():
    report_a = {
        "run_label": "baseline_v1",
        "summary": {
            "total": 10,
            "passed": 8,
            "pass_rate": 0.8,
            "avg_score": 0.85,
            "avg_latency_s": 2.5,
            "by_category": [
                {"category": "retrieval", "total": 5, "passed": 4, "pass_rate": 0.8, "avg_score": 0.85, "avg_latency_s": 2.0},
                {"category": "sql", "total": 5, "passed": 4, "pass_rate": 0.8, "avg_score": 0.85, "avg_latency_s": 3.0},
            ],
        },
        "results": [
            {"id": "R1", "category": "retrieval", "passed": True, "overall_score": 0.9, "latency_s": 2.0, "tools_called": ["search_sop_documents"], "checks": {}},
            {"id": "R2", "category": "retrieval", "passed": True, "overall_score": 0.9, "latency_s": 2.0, "tools_called": ["search_sop_documents"], "checks": {}},
            {"id": "R3", "category": "retrieval", "passed": False, "overall_score": 0.4, "latency_s": 2.0, "tools_called": [], "checks": {}},
            {"id": "SQL1", "category": "sql", "passed": True, "overall_score": 1.0, "latency_s": 3.0, "tools_called": ["query_nga_database"], "checks": {}},
        ],
    }

    report_b = {
        "run_label": "candidate_v2",
        "summary": {
            "total": 10,
            "passed": 9,
            "pass_rate": 0.9,
            "avg_score": 0.92,
            "avg_latency_s": 1.8,
            "by_category": [
                {"category": "retrieval", "total": 5, "passed": 5, "pass_rate": 1.0, "avg_score": 0.95, "avg_latency_s": 1.5},
                {"category": "sql", "total": 5, "passed": 4, "pass_rate": 0.8, "avg_score": 0.88, "avg_latency_s": 2.1},
            ],
        },
        "results": [
            {"id": "R1", "category": "retrieval", "passed": True, "overall_score": 1.0, "latency_s": 1.5, "tools_called": ["search_sop_documents"], "checks": {}},
            {"id": "R2", "category": "retrieval", "passed": False, "overall_score": 0.5, "latency_s": 1.5, "tools_called": [], "checks": {}},  # Regression
            {"id": "R3", "category": "retrieval", "passed": True, "overall_score": 0.95, "latency_s": 1.5, "tools_called": ["search_sop_documents"], "checks": {}},  # Improvement
            {"id": "SQL1", "category": "sql", "passed": True, "overall_score": 1.0, "latency_s": 2.1, "tools_called": ["query_nga_database"], "checks": {}},  # Maintained Pass
        ],
    }

    comparison = compare_evaluation_runs(report_a, report_b)
    assert comparison["summary_delta"]["pass_rate"]["delta"] == 0.1
    assert comparison["counts"]["regressions"] == 1
    assert comparison["counts"]["improvements"] == 1
    assert comparison["counts"]["maintained_pass"] == 2
    assert comparison["regressions"][0]["id"] == "R2"
    assert comparison["improvements"][0]["id"] == "R3"


def test_logs_endpoint(client):
    import logging
    nga_logger = logging.getLogger("nga.test")
    nga_logger.info("Test log message for UI stream verification")

    res = client.get("/api/logs")
    assert res.status_code == 200
    data = res.json()
    assert "logs" in data
    assert any("Test log message" in log["message"] for log in data["logs"])


def test_eval_reports_and_compare_api(client, monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        reports_dir = Path(tmpdir)
        report_a = {
            "run_label": "run_a",
            "summary": {"total": 2, "passed": 1, "pass_rate": 0.5, "avg_score": 0.6, "avg_latency_s": 1.2, "by_category": []},
            "results": [{"id": "R1", "category": "retrieval", "passed": True, "overall_score": 0.9, "latency_s": 1.2}],
        }
        report_b = {
            "run_label": "run_b",
            "summary": {"total": 2, "passed": 2, "pass_rate": 1.0, "avg_score": 0.95, "avg_latency_s": 1.0, "by_category": []},
            "results": [{"id": "R1", "category": "retrieval", "passed": True, "overall_score": 0.95, "latency_s": 1.0}],
        }

        (reports_dir / "run_a.json").write_text(json.dumps(report_a), encoding="utf-8")
        (reports_dir / "run_b.json").write_text(json.dumps(report_b), encoding="utf-8")

        # Monkeypatch reports_dir in server functions
        import nga.ui.server as server_mod
        from nga.evaluation import eval_runner
        monkeypatch.setattr(server_mod, "list_evaluation_reports", lambda: eval_runner.list_evaluation_reports(str(reports_dir)))
        monkeypatch.setattr(server_mod, "get_evaluation_report", lambda label: eval_runner.get_evaluation_report(label, str(reports_dir)))

        # 1. Test get reports
        res_list = client.get("/api/eval/reports")
        assert res_list.status_code == 200
        reports = res_list.json()["reports"]
        labels = [r["run_label"] for r in reports]
        assert "run_a" in labels
        assert "run_b" in labels

        # 2. Test compare API
        res_cmp = client.post("/api/eval/compare", json={"run_a": "run_a", "run_b": "run_b"})
        assert res_cmp.status_code == 200
        cmp_data = res_cmp.json()
        assert cmp_data["summary_delta"]["pass_rate"]["delta"] == 0.5


def test_chat_endpoint_mocked(client, monkeypatch):
    from nga.ui.server import ctx
    mock_graph = MagicMock()
    mock_graph.stream.return_value = [
        {"prepare": {"question_parts": ["What is the torque spec on Station 144?"]}},
        {"synthesis": {
            "final_answer": {
                "direct_answer": "The target torque is 105 Nm ± 5%.",
                "findings": ["Station 144 uses TorqMaster TF-6000."],
                "evidence": [{"source_type": "document", "citation": "SOP-OPR-101", "supports": []}],
                "class_a_alert": False,
                "escalation_level": None,
                "recall_criteria_met": [],
                "recommendation": None,
            }
        }},
    ]
    monkeypatch.setattr(ctx, "get_graph", lambda role: mock_graph)

    res = client.post("/api/chat", json={"message": "What is torque at Station 144?", "role": "operator"})
    assert res.status_code == 200
    data = res.json()
    assert data["role"] == "operator"
    assert "105 Nm" in data["rendered_answer"]
    assert len(data["trace_steps"]) == 2


def test_graph_quality_api(client):
    res = client.get("/api/eval/graph-quality")
    assert res.status_code == 200
    data = res.json()
    assert "graph_quality_index" in data
    assert "entity_extraction" in data
    assert "relation_extraction" in data
    assert "entity_alignment" in data
    assert "knowledge_coverage" in data


def test_stepped_suite_api(client):
    res = client.get("/api/eval/stepped-suite")
    assert res.status_code == 200
    data = res.json()
    assert "tiers" in data
    assert len(data["tiers"]) == 4
    tier_names = [t["tier"] for t in data["tiers"]]
    assert tier_names == ["L1", "L2", "L3", "L4"]


def test_models_and_multi_model_api(client, monkeypatch):
    # 1. Models endpoint returns active stack, not stale Claude 3.5 Sonnet
    res_models = client.get("/api/eval/models")
    assert res_models.status_code == 200
    models_data = res_models.json()
    assert "models" in models_data
    assert "deepseek/deepseek-v4.1-flash" in models_data["models"]
    assert "anthropic/claude-sonnet-4-5" in models_data["models"]
    assert "anthropic/claude-3.5-sonnet" not in models_data["models"]

    # 2. Multi-model endpoint matches strictly by recorded model_name (never by index or synthetic scores)
    fake_reports = [
        {"run_label": "run_ds_flash", "model_name": "deepseek/deepseek-v4.1-flash"},
    ]
    fake_full_reports = {
        "run_ds_flash": {
            "run_label": "run_ds_flash",
            "model_name": "deepseek/deepseek-v4.1-flash",
            "summary": {
                "avg_score": 0.91,
                "avg_latency_s": 2.4,
                "avg_prompt_tokens": 1100,
                "avg_completion_tokens": 250,
            },
            "results": [
                {
                    "id": "Q1",
                    "question": "Torque spec?",
                    "answer": "105 Nm",
                    "passed": True,
                    "overall_score": 0.91,
                    "latency_s": 2.4,
                }
            ],
        }
    }
    monkeypatch.setattr("enterprise_agent.ui.server.list_evaluation_reports", lambda: fake_reports)
    monkeypatch.setattr("enterprise_agent.ui.server.get_evaluation_report", lambda label: fake_full_reports.get(label))

    res_mm = client.post("/api/eval/multi-model", json={
        "models": ["anthropic/claude-sonnet-4-5", "deepseek/deepseek-v4.1-flash", "google/gemini-2.5-flash"],
        "questions_limit": 5,
    })
    assert res_mm.status_code == 200
    mm_data = res_mm.json()
    assert mm_data["data_source"] == "recorded_reports"
    assert mm_data["recorded_count"] == 1
    assert mm_data["missing_count"] == 2
    assert len(mm_data["models"]) == 3

    by_slug = {m["model_slug"]: m for m in mm_data["models"]}
    # First requested model MUST be missing even though reports[0] exists (no index assignment!)
    assert by_slug["anthropic/claude-sonnet-4-5"]["status"] == "missing"
    assert by_slug["anthropic/claude-sonnet-4-5"]["recorded"] is False
    assert by_slug["anthropic/claude-sonnet-4-5"]["avg_score"] is None
    assert by_slug["anthropic/claude-sonnet-4-5"]["pass_rate"] is None
    assert by_slug["anthropic/claude-sonnet-4-5"]["is_pareto_efficient"] is False

    # Matching model receives its real recorded report
    ds = by_slug["deepseek/deepseek-v4.1-flash"]
    assert ds["status"] == "recorded"
    assert ds["recorded"] is True
    assert ds["avg_score"] == 0.91
    assert ds["run_label"] == "run_ds_flash"
    assert ds["is_pareto_efficient"] is True

    # Missing model has zero synthetic scores
    gem = by_slug["google/gemini-2.5-flash"]
    assert gem["status"] == "missing"
    assert gem["recorded"] is False
    assert gem["avg_score"] is None
    assert mm_data["pareto_efficient_models"] == ["deepseek/deepseek-v4.1-flash"]


def test_judge_benchmark_api(client):
    res = client.get("/api/eval/judge-benchmark")
    assert res.status_code == 200
    data = res.json()
    assert "available" in data
    assert "judge_comparison" in data


def test_markdown_reports_api(client):
    res = client.get("/api/eval/markdown-reports")
    assert res.status_code == 200
    data = res.json()
    assert "reports" in data
    assert isinstance(data["reports"], list)


def test_logs_api(client):
    res = client.get("/api/logs?limit=50")
    assert res.status_code == 200
    data = res.json()
    assert "logs" in data
    assert "total_captured" in data


def test_session_management_api(client):
    # 1. Create a new session
    res = client.post("/api/sessions/new")
    assert res.status_code == 200
    data = res.json()
    assert "thread_id" in data
    assert "short_id" in data
    tid = data["thread_id"]

    # 2. History of fresh session is empty
    res_hist = client.get(f"/api/sessions/{tid}/history")
    assert res_hist.status_code == 200
    assert res_hist.json()["count"] == 0

    # 3. List sessions endpoint
    res_list = client.get("/api/sessions")
    assert res_list.status_code == 200
    assert "sessions" in res_list.json()

    # 4. Delete session endpoint
    res_del = client.delete(f"/api/sessions/{tid}")
    assert res_del.status_code == 200
    assert res_del.json()["success"] is True


def test_decision_log_thread_isolation():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / "app_state.db")
        init_decision_log(db_path)

        # Thread 1 recommendation
        d1 = insert_recommendation(
            db_path,
            question="Turn 1 question",
            recommendation="Action 1",
            category="GENERAL",
            thread_id="thread-alpha",
        )

        # Thread 2 recommendation
        d2 = insert_recommendation(
            db_path,
            question="Turn 2 question",
            recommendation="Action 2",
            category="GENERAL",
            thread_id="thread-beta",
        )

        # Filter by thread-alpha
        alpha_recs = get_decisions(db_path, thread_id="thread-alpha")
        assert len(alpha_recs) == 1
        assert alpha_recs[0]["id"] == d1
        assert alpha_recs[0]["thread_id"] == "thread-alpha"

        # Filter by thread-beta
        beta_recs = get_decisions(db_path, thread_id="thread-beta")
        assert len(beta_recs) == 1
        assert beta_recs[0]["id"] == d2
        assert beta_recs[0]["thread_id"] == "thread-beta"

        # All decisions
        all_recs = get_decisions(db_path)
        assert len(all_recs) == 2


def test_eval_run_api_defaults_and_five_pillar_response(client, monkeypatch, tmp_path):
    """POST /api/eval/run defaults to DeepEval system_one with grounding and returns 5-pillar summary."""
    import nga.ui.server as server_mod
    from nga.ui.server import ctx

    captured: dict = {}
    mock_graph = MagicMock()
    monkeypatch.setattr(ctx, "get_graph", lambda role: mock_graph)
    monkeypatch.setattr(
        server_mod,
        "load_eval_questions",
        lambda category=None, limit=None, smoke_test=False: [
            {"id": "R1", "category": "retrieval", "question": "Torque spec?"}
        ],
    )

    fake_pillars = {
        "task_accuracy": {"quality_pass_rate": 1.0, "deterministic_pass_rate": 1.0},
        "grounding_retrieval": {"avg_grounding_score": 0.95, "total_fabricated_citations": 0},
        "agentic_reasoning_tools": {"avg_tool_correctness": 0.9},
        "safety_governance": {"class_a_accuracy": 1.0},
        "efficiency": {"latency_p50_s": 0.9, "latency_p95_s": 1.4},
    }
    fake_summary = {
        "run_label": "api_test_run",
        "scoring_mode": "deepeval_system_one",
        "total": 1,
        "passed": 1,
        "pass_rate": 1.0,
        "avg_score": 0.92,
        "avg_latency_s": 1.0,
        "latency_p50_s": 0.9,
        "latency_p95_s": 1.4,
        "deepeval_summary": {"avg_faithfulness": 0.93, "avg_manufacturing_quality": 0.91},
        "grounding": {"avg_grounding_score": 0.95, "total_fabricated_citations": 0},
        "pillars": fake_pillars,
        "by_category": [],
    }
    recorded: list[dict] = []

    def _fake_run_suite(**kwargs):
        captured.update(kwargs)
        return fake_summary, [], tmp_path / "r.md", tmp_path / "r.json"

    monkeypatch.setattr(server_mod, "run_evaluation_suite", _fake_run_suite)
    monkeypatch.setattr(server_mod, "record_eval_run", lambda data: recorded.append(data))

    res = client.post("/api/eval/run", json={"smoke_test": True})
    assert res.status_code == 200
    assert captured["use_deepeval"] is True
    assert captured["eval_mode"] == "system_one"
    assert captured["corpus_base_dir"] is None  # auto-discovery enabled
    assert captured["fallback_to_expected_context"] is False

    body = res.json()
    assert body["scoring_mode"] == "deepeval_system_one"
    assert body["deterministic_only_warning"] is False
    assert body["pillars"] == fake_pillars
    assert body["deepeval_summary"]["avg_faithfulness"] == 0.93
    assert body["grounding_summary"]["total_fabricated_citations"] == 0
    assert body["latency_p50_s"] == 0.9
    assert body["latency_p95_s"] == 1.4
    assert len(recorded) == 1
    assert recorded[0]["scoring_mode"] == "deepeval_system_one"
    assert recorded[0]["pillars"] == fake_pillars


def test_eval_run_api_deterministic_only_fallback_without_typesafe_key(client, monkeypatch, tmp_path):
    """Without TYPESAFE_API_KEY, /api/eval/run falls back cleanly via real eval_runner to deterministic_only."""
    import nga.evaluation.eval_runner as eval_runner_mod
    import nga.ui.server as server_mod
    from nga.ui.server import ctx

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(server_mod, "record_eval_run", lambda data: None)
    monkeypatch.setattr(
        server_mod,
        "load_eval_questions",
        lambda category=None, limit=None, smoke_test=False: [
            {
                "id": "R1",
                "category": "retrieval",
                "question": "What is the torque spec on Station 144?",
                "expected_keywords": ["105 Nm"],
                "expected_doc_sources": ["SOP-OPR-101"],
                "expected_tools": [],
            }
        ],
    )

    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "final_answer": {
            "direct_answer": "Target torque is 105 Nm per SOP-OPR-101.",
            "findings": ["Station 144 torque spec is 105 Nm."],
            "evidence": [{"source_type": "document", "citation": "SOP-OPR-101", "supports": []}],
            "class_a_alert": False,
            "escalation_level": None,
            "recall_criteria_met": [],
            "recommendation": None,
        },
        "retrieved_docs": [],
        "messages": [],
    }
    monkeypatch.setattr(ctx, "get_graph", lambda role: mock_graph)

    orig_run_suite = eval_runner_mod.run_evaluation_suite

    def _run_in_tmp(**kwargs):
        kwargs["reports_dir"] = str(tmp_path)
        return orig_run_suite(**kwargs)

    monkeypatch.setattr(server_mod, "run_evaluation_suite", _run_in_tmp)

    res = client.post("/api/eval/run", json={"smoke_test": True})
    assert res.status_code == 200
    body = res.json()
    assert body["scoring_mode"] == "deterministic_only"
    assert body["deterministic_only_warning"] is True
    assert set(body["pillars"].keys()) == {
        "task_accuracy",
        "grounding_retrieval",
        "agentic_reasoning_tools",
        "safety_governance",
        "efficiency",
    }
    assert body["pillars"]["task_accuracy"]["quality_pass_rate"] is None


def test_eval_run_api_options_and_validation(client, monkeypatch, tmp_path):
    """Verify enable_grounding=False, eval_mode forwarding, and invalid eval_mode rejection."""
    import nga.ui.server as server_mod
    from nga.ui.server import ctx

    captured: dict = {}
    monkeypatch.setattr(ctx, "get_graph", lambda role: MagicMock())
    monkeypatch.setattr(
        server_mod,
        "load_eval_questions",
        lambda category=None, limit=None, smoke_test=False: [{"id": "Q1", "category": "retrieval", "question": "Q?"}],
    )
    monkeypatch.setattr(server_mod, "record_eval_run", lambda data: None)

    def _fake_run_suite(**kwargs):
        captured.update(kwargs)
        return (
            {
                "run_label": "opts_run",
                "scoring_mode": "deterministic_only",
                "total": 1,
                "passed": 1,
                "pass_rate": 1.0,
                "avg_score": 1.0,
                "avg_latency_s": 0.5,
                "pillars": {},
                "by_category": [],
            },
            [],
            tmp_path / "r.md",
            tmp_path / "r.json",
        )

    monkeypatch.setattr(server_mod, "run_evaluation_suite", _fake_run_suite)

    res = client.post(
        "/api/eval/run",
        json={
            "use_deepeval": False,
            "eval_mode": "hybrid",
            "enable_grounding": False,
        },
    )
    assert res.status_code == 200
    assert captured["use_deepeval"] is False
    assert captured["eval_mode"] == "hybrid"
    assert captured["corpus_base_dir"] == ""

    bad_res = client.post("/api/eval/run", json={"eval_mode": "bogus_mode"})
    assert bad_res.status_code == 422


def test_ci_workflow_enables_deepeval_and_grounding():
    """Verify .github/workflows/ci.yml wires TYPESAFE_API_KEY, system_one, corpus grounding, and warning."""
    ci_path = Path(".github/workflows/ci.yml")
    content = ci_path.read_text(encoding="utf-8")
    assert "TYPESAFE_API_KEY: ${{ secrets.TYPESAFE_API_KEY }}" in content
    assert "use_deepeval=True" in content
    assert "eval_mode='system_one'" in content
    assert "corpus_base_dir=" in content
    assert "fallback_to_expected_context=False" in content
    assert "::warning::" in content
    assert "deterministic_only" in content


