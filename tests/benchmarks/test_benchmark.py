"""Consolidated live agent benchmark delegating to ``nga.evaluation.eval_runner``.

Supports stratified, token-budget-safe suite profiles:
- ``smoke`` (8 Qs): fast PR CI check across all 6 categories, L1–L4, Class A recall & SQL injection
- ``core`` (24 Qs, default): balanced 6 per tier (L1–L4), all 13 capabilities, all 7 release-gate invariants
- ``full`` (85 Qs): opt-in nightly / archival benchmark

Usage:
    uv run pytest tests/benchmarks/test_benchmark.py -v -s
    uv run pytest tests/benchmarks/test_benchmark.py --suite smoke -v -s
    uv run pytest tests/benchmarks/test_benchmark.py --suite core --cache-mode hot --max-tokens 50000 -v -s
    uv run pytest tests/benchmarks/test_benchmark.py --suite full --max-cost-usd 2.00 -v -s
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_chroma import Chroma

from nga.cache import NgaCache
from nga.config import Settings
from nga.evaluation.eval_runner import (
    _resolve_default_corpus_dir,
    extract_result_usage,
    load_eval_questions,
    run_single_eval_question,
)
from nga.evaluation.grounding import build_corpus_manifest
from nga.evaluation.report import save_report
from nga.evaluation.scoring import ScoreResult
from nga.graph.orchestrator import build_orchestrator
from nga.ingestion.build_graph import load_graph
from nga.memory.checkpointer import build_checkpointer
from nga.memory.decision_log import init_decision_log
from nga.providers.factory import make_embeddings
from nga.tools.tool_factory import make_retrieval_tool, make_sql_tool

# Benchmark requires multi-hop + tool use + structured output → 'standard'
pytestmark = [pytest.mark.required_tier("standard")]

QUESTIONS_PATH = Path(__file__).parents[2] / "eval-questions" / "questions.json"

_results: list[ScoreResult] = []
_budget_state: dict[str, Any] = {
    "tokens": 0,
    "cost_usd": 0.0,
    "stopped": False,
    "reason": None,
}


def pytest_generate_tests(metafunc):
    """Parametrize ``question_data`` from the selected ``--suite`` profile."""
    if "question_data" not in metafunc.fixturenames:
        return
    suite = metafunc.config.getoption("--suite")
    questions = load_eval_questions(str(QUESTIONS_PATH), profile=suite)
    metafunc.parametrize(
        "question_data",
        questions,
        ids=[q["id"] for q in questions],
    )


@pytest.fixture(scope="session")
def settings():
    return Settings.from_env()


@pytest.fixture(scope="session")
def agent_graph(settings, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app_state")
    db_path = str(tmp / "app_state.db")
    init_decision_log(db_path)

    embeddings = make_embeddings(settings)
    store = Chroma(
        collection_name="nga_reference_docs",
        embedding_function=embeddings,
        persist_directory=settings.vector_store_dir,
    )
    graph_data = load_graph(settings.graph_store_dir)
    sql_tool = make_sql_tool(settings.nga_db_path)
    retrieval_tool = make_retrieval_tool(
        store, graph=graph_data, embeddings=embeddings, user_level=3
    )
    checkpointer = build_checkpointer(db_path)
    return build_orchestrator(settings, checkpointer, sql_tool, retrieval_tool)


@pytest.fixture(scope="session")
def eval_cache(settings, cache_mode):
    if cache_mode != "hot":
        yield None
        return
    cache = NgaCache(settings.cache_eval_db_path, env="eval")
    cache.reset_metrics()
    yield cache
    cache.close()


@pytest.fixture(scope="session")
def corpus_manifest():
    corpus_dir = _resolve_default_corpus_dir(None)
    if not corpus_dir:
        return None
    return build_corpus_manifest(Path(corpus_dir))


@pytest.fixture(scope="session", autouse=True)
def _save_report_on_finish(settings, suite_profile, cache_mode):
    _results.clear()
    _budget_state.update({"tokens": 0, "cost_usd": 0.0, "stopped": False, "reason": None})
    yield
    if _results:
        md_path, json_path = save_report(
            _results,
            reports_dir="reports/eval",
            run_label=f"benchmark_{suite_profile}",
            cache_mode=cache_mode,
            model_name=settings.openrouter_model,
            suite_profile=suite_profile,
            budget_stopped=bool(_budget_state["stopped"]),
            budget_stop_reason=_budget_state["reason"],
        )
        passed = sum(1 for r in _results if r.passed)
        print(
            f"\n\nEval report saved ({suite_profile}, cache={cache_mode}, "
            f"budget_stopped={_budget_state['stopped']}):\n"
            f"  Markdown: {md_path}\n  JSON:     {json_path}\n"
            f"Pass rate: {passed}/{len(_results)} = {passed / len(_results) * 100:.1f}%"
        )
        if _budget_state["reason"]:
            print(f"Budget stop reason: {_budget_state['reason']}")


def test_question(
    request,
    question_data,
    agent_graph,
    settings,
    eval_cache,
    corpus_manifest,
    cache_mode,
    max_tokens_budget,
    max_cost_usd_budget,
):
    qid = question_data["id"]
    result = run_single_eval_question(
        agent_graph=agent_graph,
        question_data=question_data,
        role="engineer",
        judge=None,
        cache=eval_cache,
        cache_env="eval",
        corpus_manifest=corpus_manifest,
        use_deepeval=True,
        eval_mode="system_one",
        fallback_to_expected_context=False,
    )
    _results.append(result)

    q_tokens, q_cost = extract_result_usage(result)
    _budget_state["tokens"] += q_tokens
    _budget_state["cost_usd"] += q_cost

    print(
        f"\n[{qid}] {question_data['question'][:80]}\n"
        f"  Scoring: {result.scoring_mode} | Score: {result.overall_score:.3f} | "
        f"Passed: {result.passed} | Latency: {result.latency_s:.2f}s | "
        f"CumTokens: {_budget_state['tokens']:,} | CumCost: ${_budget_state['cost_usd']:.5f} | "
        f"Tools: {result.tools_called}"
    )

    if (
        max_tokens_budget is not None
        and max_tokens_budget > 0
        and _budget_state["tokens"] >= max_tokens_budget
    ):
        reason = (
            f"Token budget reached after {len(_results)} questions: "
            f"{_budget_state['tokens']:,} >= {max_tokens_budget:,}"
        )
        _budget_state["stopped"] = True
        _budget_state["reason"] = reason
        request.session.shouldstop = reason
    elif (
        max_cost_usd_budget is not None
        and max_cost_usd_budget > 0
        and _budget_state["cost_usd"] >= max_cost_usd_budget
    ):
        reason = (
            f"Cost budget reached after {len(_results)} questions: "
            f"${_budget_state['cost_usd']:.6f} >= ${max_cost_usd_budget:.6f}"
        )
        _budget_state["stopped"] = True
        _budget_state["reason"] = reason
        request.session.shouldstop = reason

    assert result.passed, (
        f"[{qid}] failed (scoring_mode={result.scoring_mode}, "
        f"score={result.overall_score:.3f}, checks={result.checks}, error={result.error})"
    )
