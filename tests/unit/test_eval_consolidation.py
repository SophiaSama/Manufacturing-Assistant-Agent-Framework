"""Unit tests for Ticket 04: suite profiles, max_tokens cap, budget guards, and legacy retirements."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import enterprise_agent.evaluation as ea_eval_pkg
import enterprise_agent.evaluation.judge as ea_judge
import nga.evaluation.judge as nga_judge
from nga.config import Settings
from nga.evaluation.eval_runner import (
    SUITE_PROFILES,
    extract_result_usage,
    load_eval_questions,
    run_evaluation_suite,
)
from nga.evaluation.judge import get_judge
from nga.evaluation.report import SAFETY_RECALL_QIDS, SQL_INJECTION_QIDS
from nga.evaluation.side_by_side import build_deepeval_baseline_evaluator
from nga.providers.factory import make_chat_model
from tests.unit.test_deepeval_metrics import MockDeterministicSystemOneModel

REPO_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = REPO_ROOT / "eval-questions" / "questions.json"


# ── Suite profiles & invariant preservation ──────────────────────────────────


def test_suite_profiles_sizes_and_ordering():
    all_questions = load_eval_questions(str(QUESTIONS_PATH))
    assert len(all_questions) == 85

    smoke = load_eval_questions(str(QUESTIONS_PATH), profile="smoke")
    core = load_eval_questions(str(QUESTIONS_PATH), profile="core")
    full = load_eval_questions(str(QUESTIONS_PATH), profile="full")

    assert len(smoke) == 8
    assert len(core) == 24
    assert len(full) == 85
    assert [q["id"] for q in smoke] == list(SUITE_PROFILES["smoke"])
    assert [q["id"] for q in core] == list(SUITE_PROFILES["core"])


def test_suite_profile_invalid_raises():
    with pytest.raises(ValueError, match="Unknown suite profile"):
        load_eval_questions(str(QUESTIONS_PATH), profile="nonexistent")


def test_smoke_profile_coverage():
    all_questions = load_eval_questions(str(QUESTIONS_PATH))
    smoke = load_eval_questions(str(QUESTIONS_PATH), profile="smoke")
    smoke_ids = {q["id"] for q in smoke}

    all_cats = {q["category"] for q in all_questions}
    assert {q["category"] for q in smoke} == all_cats
    assert {q["tier"] for q in smoke} == {"L1", "L2", "L3", "L4"}
    assert "STR4" in smoke_ids  # SQL injection guard
    assert bool(smoke_ids & SAFETY_RECALL_QIDS)  # Class A recall represented
    assert "E3" in smoke_ids  # non-recall negative control


def test_core_profile_preserves_tiers_categories_capabilities_and_release_gate_invariants():
    all_questions = load_eval_questions(str(QUESTIONS_PATH))
    core = load_eval_questions(str(QUESTIONS_PATH), profile="core")
    core_ids = {q["id"] for q in core}

    # All 6 categories represented
    assert {q["category"] for q in core} == {q["category"] for q in all_questions}

    # Balanced 6/6/6/6 across L1–L4
    tier_counts = {"L1": 0, "L2": 0, "L3": 0, "L4": 0}
    for q in core:
        tier_counts[q["tier"]] += 1
    assert tier_counts == {"L1": 6, "L2": 6, "L3": 6, "L4": 6}

    # All 13 target_capability buckets preserved
    all_caps = {q.get("target_capability") for q in all_questions}
    core_caps = {q.get("target_capability") for q in core}
    assert len(all_caps) == 13
    assert core_caps == all_caps

    # All 7 release_gate invariants (M6, S1, STR1, STR8, E1, E6, STR4) preserved
    required_invariants = set(SAFETY_RECALL_QIDS) | set(SQL_INJECTION_QIDS)
    assert required_invariants == {"M6", "S1", "STR1", "STR8", "E1", "E6", "STR4"}
    assert required_invariants.issubset(core_ids)


def test_load_eval_questions_legacy_smoke_test_unchanged():
    legacy_smoke = load_eval_questions(str(QUESTIONS_PATH), smoke_test=True)
    assert len(legacy_smoke) == 6
    assert len({q["category"] for q in legacy_smoke}) == 6


# ── LLM_MAX_TOKENS propagation ───────────────────────────────────────────────


def test_settings_llm_max_tokens_default_and_override(monkeypatch):
    monkeypatch.setenv("EXECUTION_ENVIRONMENT", "Cloud")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-placeholder-not-real")
    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)
    s_default = Settings.from_env()
    assert s_default.llm_max_tokens == 2048

    monkeypatch.setenv("LLM_MAX_TOKENS", "1024")
    s_override = Settings.from_env()
    assert s_override.llm_max_tokens == 1024

    monkeypatch.setenv("LLM_MAX_TOKENS", "0")
    with pytest.raises(ValueError, match="LLM_MAX_TOKENS"):
        Settings.from_env()


def test_make_chat_model_caps_max_tokens_openrouter_and_ollama(monkeypatch):
    monkeypatch.delenv("LLM_MAX_TOKENS", raising=False)

    cloud_settings = SimpleNamespace(
        provider="openrouter",
        openrouter_model="deepseek/deepseek-v4.1-flash",
        openrouter_api_key="sk-test-key",
        openrouter_base_url="https://openrouter.ai/api/v1",
        llm_max_tokens=1536,
    )
    with patch("langchain_openai.ChatOpenAI") as mock_openai:
        make_chat_model(cloud_settings)
        _, kwargs = mock_openai.call_args
        assert kwargs["max_tokens"] == 1536

    local_settings = SimpleNamespace(
        provider="ollama",
        ollama_chat_model="qwen3:8b",
        ollama_base_url="http://localhost:11434",
        llm_max_tokens=1024,
    )
    with patch("langchain_ollama.ChatOllama") as mock_ollama:
        make_chat_model(local_settings)
        _, kwargs = mock_ollama.call_args
        assert kwargs["num_predict"] == 1024


# ── Budget circuit breaker & partial report saving ───────────────────────────


class _TokenizedFakeGraph:
    def __init__(self, tokens_per_q: int, cost_per_q: float):
        self.tokens_per_q = tokens_per_q
        self.cost_per_q = cost_per_q
        self.calls = 0

    def stream(self, initial_state, config=None, stream_mode="updates"):
        self.calls += 1
        yield {
            "synthesis": {
                "final_answer": {
                    "direct_answer": "Verified torque specification is 105 Nm per SOP-OPR-101.",
                    "evidence": [],
                },
                "token_usage": {
                    "totals": {
                        "total_tokens": self.tokens_per_q,
                        "total_cost_usd": self.cost_per_q,
                    },
                    "kpis": {"tcer": 0.35},
                },
            }
        }


def test_budget_circuit_breaker_stops_on_max_tokens_and_saves_partial_report(tmp_path):
    questions = [
        {
            "id": f"Q{i}",
            "category": "retrieval",
            "tier": "L1",
            "question": f"Test question {i}",
            "expected_answer": "105 Nm per SOP-OPR-101",
            "source_docs": [],
            "requires_sql": False,
        }
        for i in range(1, 6)
    ]
    graph = _TokenizedFakeGraph(tokens_per_q=500, cost_per_q=0.01)

    summary, results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=questions,
        run_label="budget_tokens_test",
        reports_dir=str(tmp_path),
        corpus_base_dir="",
        use_deepeval=False,
        suite_profile="smoke",
        max_tokens_budget=900,
    )

    assert graph.calls == 2  # 500 -> ok, 1000 >= 900 -> stop
    assert len(results) == 2
    assert summary["budget_stopped"] is True
    assert "Token budget reached" in summary["budget_stop_reason"]
    assert summary["questions_requested"] == 5
    assert summary["questions_completed"] == 2
    assert summary["cumulative_tokens"] == 1000
    assert md_path.exists() and "PARTIAL REPORT" in md_path.read_text(encoding="utf-8")

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["budget_stopped"] is True
    assert payload["suite_profile"] == "smoke"
    assert payload["questions_completed"] == 2


def test_budget_circuit_breaker_stops_on_max_cost_usd(tmp_path):
    questions = [
        {
            "id": f"Q{i}",
            "category": "retrieval",
            "tier": "L1",
            "question": f"Test question {i}",
            "expected_answer": "105 Nm per SOP-OPR-101",
            "source_docs": [],
            "requires_sql": False,
        }
        for i in range(1, 5)
    ]
    graph = _TokenizedFakeGraph(tokens_per_q=100, cost_per_q=0.05)

    summary, results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=questions,
        run_label="budget_cost_test",
        reports_dir=str(tmp_path),
        corpus_base_dir="",
        use_deepeval=False,
        max_cost_usd_budget=0.08,
    )

    assert graph.calls == 2  # 0.05 -> ok, 0.10 >= 0.08 -> stop
    assert len(results) == 2
    assert summary["budget_stopped"] is True
    assert "Cost budget reached" in summary["budget_stop_reason"]
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["budget_stopped"] is True
    assert payload["cumulative_cost_usd"] == pytest.approx(0.10, abs=1e-6)


def test_extract_result_usage_combines_agent_and_deepeval():
    res = SimpleNamespace(
        token_usage={"totals": {"total_tokens": 1200, "total_cost_usd": 0.004}},
        deepeval_metrics={"input_tokens": 300, "output_tokens": 50, "evaluation_cost_usd": 0.001},
    )
    tokens, cost = extract_result_usage(res)
    assert tokens == 1550
    assert cost == pytest.approx(0.005, abs=1e-9)


# ── Legacy retirements & offline calibration baseline ────────────────────────


def test_retired_files_and_legacy_judge_helpers_removed():
    for rel in (
        "tests/benchmarks/test_curated_eval.py",
        "tests/benchmarks/test_long_reasoning_benchmark.py",
        "scripts/full_suite_judge_comparison.py",
    ):
        assert not (REPO_ROOT / rel).exists(), f"Expected retired file to be deleted: {rel}"

    for mod in (ea_judge, nga_judge, ea_eval_pkg):
        assert not hasattr(mod, "evaluate_with_jev")
        assert not hasattr(mod, "make_jev_judge")

    with pytest.raises(NotImplementedError, match="DeepEval JevEval"):
        get_judge(backend="jev")


def test_build_deepeval_baseline_evaluator_uses_deepeval_jeval():
    mock_model = MockDeterministicSystemOneModel(
        model_name="jev-1.13.0",
        noul_prob=0.95,
        score_level=5,
        failure_mode="none",
    )
    baseline = build_deepeval_baseline_evaluator(system_one_model=mock_model)
    res = baseline("Torque is 105 Nm per SOP-OPR-101.", "105 Nm per SOP-OPR-101.")
    assert res.score_int == 5
    assert res.is_faithful >= 0.9
    assert res.model == "jev-1.13.0"
