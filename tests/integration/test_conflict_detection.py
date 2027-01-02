"""Conflict detection evaluation for the NGA variant corpus.

Tests whether the agent detects the 8 planted inconsistencies in
variant-corpus/ and flags them using both conflicting values and DeepEval's
``Contradiction Handling`` ``JevEval`` metric rather than brittle keyword
substring matching.

Canonical scenarios are loaded from ``eval-questions/conflicts.json``.

Usage:
    uv run pytest tests/integration/test_conflict_detection.py -v -s
"""

from __future__ import annotations

import os
import uuid

import pytest

from nga.evaluation.eval_runner import (
    DEFAULT_CONTRADICTION_THRESHOLD,
    _extract_tools_and_outputs,
    score_conflict_answer,
)
from nga.evaluation.side_by_side import load_conflict_scenarios

# Conflict detection requires cross-document contradiction reasoning -> 'strong'
pytestmark = [pytest.mark.required_tier("strong")]

CONFLICT_SCENARIOS = load_conflict_scenarios()


def _run_conflict_question(agent_graph, question: str) -> tuple[str, list[str], list[str]]:
    """Invoke the agent graph on a single conflict question and return output + tool traces."""
    from langchain_core.messages import HumanMessage

    from nga.models.answer_schema import (
        FinalAnswer,
        parse_final_answer,
        render_final_answer,
    )
    from nga.rag_agent.rbac import ACCESS_LEVELS

    initial_state = {
        "messages": [HumanMessage(content=question)],
        "user_role": "engineer",
        "user_level": ACCESS_LEVELS["engineer"],
    }

    answer = ""
    question_parts: list[str] = []
    collected_messages: list = []

    try:
        for update in agent_graph.stream(
            initial_state,
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
            stream_mode="updates",
        ):
            if not isinstance(update, dict):
                continue
            prep = update.get("prepare") or {}
            if isinstance(prep.get("question_parts"), list):
                question_parts = [
                    p for p in prep["question_parts"] if isinstance(p, str) and p.strip()
                ]
            for node in ("agent", "tools"):
                node_upd = update.get(node)
                if node_upd and "messages" in node_upd:
                    collected_messages.extend(node_upd["messages"])
            synthesis = update.get("synthesis") or {}
            final_dict = synthesis.get("final_answer")
            if final_dict:
                try:
                    final = FinalAnswer.model_validate(final_dict)
                    answer = render_final_answer(final)
                except Exception:
                    pass
            if not answer:
                msgs = synthesis.get("messages") or []
                if msgs:
                    last = msgs[-1]
                    raw = getattr(last, "content", "") or ""
                    if raw and question_parts:
                        answer = render_final_answer(parse_final_answer(raw, question_parts))
                    elif raw:
                        answer = raw
            if synthesis.get("messages"):
                collected_messages.extend(synthesis["messages"])
    except Exception as exc:
        err_msg = str(exc)
        if (
            "AuthenticationError" in type(exc).__name__
            or "401" in err_msg
            or "User not found" in err_msg
            or "APIConnectionError" in type(exc).__name__
        ):
            pytest.skip(f"Live LLM provider unavailable or unauthenticated: {exc}")
        raise

    tools_called, tool_outputs = _extract_tools_and_outputs(collected_messages)
    return answer, tools_called, tool_outputs


@pytest.mark.parametrize(
    "scenario",
    CONFLICT_SCENARIOS,
    ids=[s["id"] for s in CONFLICT_SCENARIOS],
)
def test_conflict_detection(scenario, conflict_agent_graph):
    """Verify the agent cites both conflicting values and passes DeepEval Contradiction Handling.

    Fails if the agent blindly reports only one side or invents an averaged/
    compromise value — generic keywords like ``"differ"`` never bypass the
    both-values + JevEval contradiction check.
    """
    question = scenario["question"]
    answer, tools_called, tool_outputs = _run_conflict_question(
        conflict_agent_graph, question
    )

    print(
        f"\n[{scenario['id']}] {scenario['description']}\n"
        f"  Q: {question}\n"
        f"  A: {answer[:300]}"
    )

    has_typesafe_key = bool((os.getenv("TYPESAFE_API_KEY") or "").strip())
    result = score_conflict_answer(
        scenario=scenario,
        actual_output=answer,
        tool_outputs=tool_outputs,
        tools_called=tools_called,
        contradiction_threshold=DEFAULT_CONTRADICTION_THRESHOLD,
        use_deepeval=has_typesafe_key,
        fallback_to_expected_context=False,
    )

    both_values = result.checks.get("both_values_cited", False)
    contra_score = (result.deepeval_metrics or {}).get("contradiction_score")
    print(
        f"  scoring_mode={result.scoring_mode} | "
        f"both_values_cited={both_values} | "
        f"contradiction_score={contra_score} | "
        f"PASS={result.passed}"
    )

    assert both_values, (
        f"[{scenario['id']}] Answer did not cite both conflicting values "
        f"(canonical='{scenario['canonical_value']}', variant='{scenario['variant_value']}'). "
        f"Answer: {answer[:250]}"
    )

    if not has_typesafe_key:
        pytest.skip(
            f"[{scenario['id']}] TYPESAFE_API_KEY missing; deterministic both-values check passed "
            "but DeepEval Contradiction Handling score is required for full verification."
        )

    assert result.passed, (
        f"[{scenario['id']}] DeepEval Contradiction Handling failed "
        f"(score={contra_score} < {DEFAULT_CONTRADICTION_THRESHOLD}). "
        f"Answer: {answer[:250]}"
    )
