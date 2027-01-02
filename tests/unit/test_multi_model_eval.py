"""Tests for Multi-Model Evaluation Arena & Pareto calculations."""

from nga.evaluation.multi_model_eval import (
    DEFAULT_ARENA_MODELS,
    MODEL_REGISTRY,
    calculate_query_cost,
    compute_pareto_frontier,
    generate_multi_model_analysis,
    get_model_pricing,
)


def test_model_registry_active_stack():
    """MODEL_REGISTRY contains the active OpenRouter stack and excludes stale Claude 3.5 Sonnet."""
    expected_slugs = {
        "deepseek/deepseek-v4.1-flash",
        "deepseek/deepseek-v4-flash-0731",
        "deepseek/deepseek-v4-pro",
        "anthropic/claude-sonnet-4-5",
        "anthropic/claude-haiku-4-5",
        "anthropic/claude-opus-4-5",
        "openai/gpt-4.1",
        "google/gemini-2.5-flash",
    }
    assert expected_slugs.issubset(set(MODEL_REGISTRY.keys()))
    assert "anthropic/claude-3.5-sonnet" not in MODEL_REGISTRY
    for slug in DEFAULT_ARENA_MODELS:
        assert slug in MODEL_REGISTRY
    assert get_model_pricing("unknown/nonexistent-model") is None


def test_calculate_query_cost():
    # Claude Sonnet 4.5: $3.00/M in, $15.00/M out
    # 1,000 prompt tokens = $0.003, 500 completion tokens = $0.0075 -> $0.0105
    cost = calculate_query_cost("anthropic/claude-sonnet-4-5", 1000, 500)
    assert cost == 0.0105

    # DeepSeek V4.1 Flash: $0.05/M in, $0.24/M out -> $0.00005 + $0.00012 = $0.00017
    ds_cost = calculate_query_cost("deepseek/deepseek-v4.1-flash", 1000, 500)
    assert ds_cost == 0.00017

    # Unknown model must return None instead of silently billing at a fallback rate
    assert calculate_query_cost("unknown/model-x", 1000, 500) is None


def test_pareto_frontier_identification():
    models = [
        {"model_slug": "cheap-fast", "recorded": True, "status": "recorded", "avg_score": 0.85, "cost_per_1k": 0.50},
        {"model_slug": "expensive-accurate", "recorded": True, "status": "recorded", "avg_score": 0.95, "cost_per_1k": 10.00},
        {"model_slug": "dominated-bad", "recorded": True, "status": "recorded", "avg_score": 0.80, "cost_per_1k": 12.00},
        {"model_slug": "missing-model", "recorded": False, "status": "missing", "avg_score": None, "cost_per_1k": None},
    ]

    frontier = compute_pareto_frontier(models)
    assert "cheap-fast" in frontier
    assert "expensive-accurate" in frontier
    assert "dominated-bad" not in frontier
    assert "missing-model" not in frontier


def test_multi_model_analysis_generation(tmp_path):
    mock_runs = {
        "anthropic/claude-sonnet-4-5": {
            "run_label": "sonnet_run_1",
            "summary": {"avg_score": 0.92, "avg_latency_s": 5.0, "avg_prompt_tokens": 1200, "avg_completion_tokens": 300},
            "results": [{"id": "R1", "question": "What is torque?", "answer": "105 Nm", "passed": True, "overall_score": 1.0, "latency_s": 4.5}],
        },
        "deepseek/deepseek-v4.1-flash": {
            "run_label": "ds_run_1",
            "summary": {"avg_score": 0.88, "avg_latency_s": 6.5, "avg_prompt_tokens": 1300, "avg_completion_tokens": 320},
            "results": [{"id": "R1", "question": "What is torque?", "answer": "105 Nm", "passed": True, "overall_score": 0.9, "latency_s": 6.0}],
        },
    }

    analysis = generate_multi_model_analysis(mock_runs, reports_dir=str(tmp_path))
    assert analysis["data_source"] == "recorded_reports"
    assert analysis["recorded_count"] == 2
    assert analysis["missing_count"] == 0
    assert len(analysis["models"]) == 2
    assert len(analysis["pareto_efficient_models"]) > 0
    assert len(analysis["question_matrix"]) == 1
    assert (tmp_path / "multi_model_benchmark.json").exists()


def test_multi_model_analysis_missing_and_unknown_pricing(tmp_path):
    """Missing models return explicit unrecorded states with zero synthetic metrics."""
    mock_runs = {
        "deepseek/deepseek-v4-pro": None,
        "custom/unpriced-model": {
            "run_label": "custom_run",
            "summary": {"avg_score": 0.90, "avg_latency_s": 3.0, "avg_prompt_tokens": 1000, "avg_completion_tokens": 200},
            "results": [],
        },
    }

    analysis = generate_multi_model_analysis(mock_runs, reports_dir=str(tmp_path), save=False)
    assert not (tmp_path / "multi_model_benchmark.json").exists()
    assert analysis["recorded_count"] == 1
    assert analysis["missing_count"] == 1

    by_slug = {m["model_slug"]: m for m in analysis["models"]}
    missing = by_slug["deepseek/deepseek-v4-pro"]
    assert missing["status"] == "missing"
    assert missing["recorded"] is False
    assert missing["avg_score"] is None
    assert missing["avg_latency_s"] is None
    assert missing["pass_rate"] is None
    assert missing["cost_per_1k"] is None
    assert missing["is_pareto_efficient"] is False

    unpriced = by_slug["custom/unpriced-model"]
    assert unpriced["status"] == "recorded"
    assert unpriced["recorded"] is True
    assert unpriced["pricing_known"] is False
    assert unpriced["pricing_source"] == "unknown"
    assert unpriced["cost_per_query_usd"] is None
    assert unpriced["cost_per_1k"] is None
    assert unpriced["is_pareto_efficient"] is False


def test_multi_model_analysis_with_token_summary(tmp_path):
    mock_runs = {
        "anthropic/claude-sonnet-4-5": {
            "token_summary": {
                "avg_prompt_tokens": 1150,
                "avg_completion_tokens": 280,
                "avg_tcer": 0.36,
            },
            "summary": {"avg_score": 0.94, "avg_latency_s": 4.8},
            "results": [],
        }
    }
    analysis = generate_multi_model_analysis(mock_runs, reports_dir=str(tmp_path))
    m = analysis["models"][0]
    assert m["avg_prompt_tokens"] == 1150
    assert m["avg_completion_tokens"] == 280
    assert m["avg_estimated_counterfactual_tcer"] == 0.36
    assert m["tcer_basis"] == "estimated_counterfactual"
