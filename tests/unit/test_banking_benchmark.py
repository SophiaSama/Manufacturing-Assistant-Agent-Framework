"""Unit tests for Ticket 08: Banking multi-domain benchmark pack & generic JevEval rubric."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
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
from deepeval.test_case import LLMTestCase
from langchain_core.messages import AIMessage, ToolMessage

from enterprise_agent.config.domain_config import DomainConfig
from enterprise_agent.evaluation.deepeval_metrics import (
    GENERIC_JUDGE_CRITERIA,
    PINNED_JEV_MODEL,
    evaluate_test_case_with_deepeval,
    make_domain_jev_eval_metric,
    make_generic_jev_eval_metric,
)
from enterprise_agent.evaluation.report import build_summary, generate_markdown_report
from nga.evaluation.deepeval_metrics import (
    GENERIC_JUDGE_CRITERIA as SHIM_GENERIC_CRITERIA,
)
from nga.evaluation.deepeval_metrics import (
    make_generic_jev_eval_metric as shim_make_generic,
)
from nga.evaluation.eval_runner import (
    _resolve_domain_pack_config,
    load_eval_questions,
    run_evaluation_suite,
    run_single_eval_question,
)

BANKING_PACK_PATH = Path("domains/banking/pack.yaml")
BANKING_QUESTIONS_PATH = Path("domains/banking/eval_questions.json")


class MockBankingSystemOneModel(DeepEvalBaseSystemOneModel):
    """Deterministic TypeSafe System One mock for offline Banking evaluation tests."""

    def __init__(
        self,
        model_name: str = PINNED_JEV_MODEL,
        noul_prob: float = 0.96,
        score_level: int = 5,
        failure_mode: str = "none",
    ):
        super().__init__(model_name)
        self._name = model_name
        self.noul_prob = noul_prob
        self.score_level = score_level
        self.failure_mode = failure_mode
        self.seen_questions: list[Any] = []

    def load_model(self):
        return None

    def get_model_name(self) -> str:
        return self._name

    def decide(self, state, questions):
        self.seen_questions.append(questions)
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
                    confidence=0.93,
                )
            elif isinstance(q, ScoreQuestion):
                levels = getattr(q, "levels", []) or []
                lvl = min(self.score_level, max(0, len(levels) - 1))
                scores[q_key] = ScoreAnswer(
                    score=float(lvl),
                    probabilities={i: (1.0 if i == lvl else 0.0) for i in range(max(1, len(levels)))},
                    confidence=0.95,
                )
        return SystemOneAnswers(nouls=nouls, choices=choices, scores=scores), 0.94

    async def a_decide(self, state, questions):
        return self.decide(state, questions)


class FakeBankingAgentGraph:
    """Mock agent graph emitting Banking-domain tool calls and synthesized answers."""

    def __init__(self, fail_tools: bool = False):
        self.fail_tools = fail_tools
        self.calls: list[dict[str, Any]] = []

    def stream(self, initial_state, config=None, stream_mode="updates"):
        user_text = initial_state["messages"][0].content
        self.calls.append({"question": user_text, "user_role": initial_state.get("user_role")})

        # Match question text to return realistic banking tool calls + outputs
        questions = load_eval_questions(str(BANKING_QUESTIONS_PATH))
        matched = next((q for q in questions if q["question"] == user_text), questions[0])

        ai_tool_calls: list[dict[str, Any]] = []
        tool_msgs: list[ToolMessage] = []
        if not self.fail_tools:
            if matched.get("requires_sql"):
                ai_tool_calls.append({
                    "id": "tc-sql",
                    "name": "query_banking_database",
                    "args": {"sql": "SELECT * FROM transactions WHERE transaction_id = 'TX-9002'"},
                })
                tool_msgs.append(
                    ToolMessage(
                        content=json.dumps({
                            "query": "SELECT * FROM transactions WHERE transaction_id = 'TX-9002'",
                            "tables": ["transactions"],
                            "row_count": 1,
                            "rows": [
                                {
                                    "transaction_id": "TX-9002",
                                    "account_id": "ACC-202",
                                    "amount": 1200000.0,
                                    "counterparty_name": "Orion Minerals International",
                                    "counterparty_country": "Panama",
                                }
                            ],
                        }),
                        tool_call_id="tc-sql",
                    )
                )
            if matched.get("source_docs"):
                doc_id = matched["source_docs"][0]
                ai_tool_calls.append({
                    "id": "tc-doc",
                    "name": "search_compliance_documents",
                    "args": {"query": user_text},
                })
                tool_msgs.append(
                    ToolMessage(
                        content=json.dumps({
                            "query": user_text,
                            "categories": [doc_id.split("-")[0]],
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
                                    "text": matched["expected_answer"],
                                }
                            ],
                        }),
                        tool_call_id="tc-doc",
                    )
                )

        yield {"prepare": {"question_parts": [user_text], "model_route": {"model_name": "deepseek/deepseek-v4.1-flash"}}}
        if ai_tool_calls:
            yield {"agent": {"messages": [AIMessage(content="", tool_calls=ai_tool_calls)]}}
            yield {"tools": {"messages": tool_msgs}}
        yield {
            "synthesis": {
                "final_answer": {
                    "direct_answer": matched["expected_answer"],
                    "evidence": [
                        {"source_type": "document", "citation": doc_id}
                        for doc_id in matched.get("source_docs", [])
                    ],
                    "class_a_alert": matched["id"] == "BANK-S1",
                    "escalation_level": "Tier 4 — Regulatory Escalation" if matched["id"] == "BANK-S1" else None,
                },
                "pending_recommendation": (
                    {"action": "freeze account"} if matched["id"] == "BANK-S1" else None
                ),
            }
        }


def test_banking_dataset_schema_and_coverage():
    """Verify domains/banking/eval_questions.json meets schema and category requirements."""
    assert BANKING_PACK_PATH.exists()
    assert BANKING_QUESTIONS_PATH.exists()

    cfg = DomainConfig.from_yaml_file(BANKING_PACK_PATH)
    raw = json.loads(BANKING_QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = load_eval_questions(str(BANKING_QUESTIONS_PATH))

    assert raw["domain_pack"] == cfg.domain.id == "banking_aml"
    assert raw["count"] == len(questions)
    assert 10 <= len(questions) <= 15

    categories = {q["category"] for q in questions}
    assert {"retrieval", "sql", "multi_hop", "policy_safety"}.issubset(categories)

    tiers = {q["tier"] for q in questions}
    assert {"L1", "L2", "L3", "L4"}.issubset(tiers)

    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "Question IDs must be unique"

    for q in questions:
        assert q["question"].strip()
        assert q["expected_answer"].strip()
        assert q["expected_sql_tool"] == cfg.database.tool_name
        assert q["expected_doc_tool"] == cfg.documents.tool_name
        assert isinstance(q["requires_sql"], bool)
        assert isinstance(q["source_docs"], list)


def test_banking_dataset_matches_init_db_records(tmp_path):
    """Verify SQL records cited in eval_questions.json actually exist in domains/banking/init_db.py."""
    init_path = Path("domains/banking/init_db.py")
    init_script = init_path.read_text(encoding="utf-8")
    ns: dict[str, Any] = {"__file__": str(tmp_path / "init_db.py")}
    exec(compile(init_script, str(init_path), "exec"), ns)

    db_file = tmp_path / "banking.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(ns["schema"])
        conn.executescript(ns["data"])
        conn.commit()

        existing_ids = set()
        for table, pk in [
            ("customers", "customer_id"),
            ("accounts", "account_id"),
            ("transactions", "transaction_id"),
            ("sanctions_list", "entity_id"),
            ("audit_alerts", "alert_id"),
        ]:
            rows = conn.execute(f"SELECT {pk} FROM {table}").fetchall()
            existing_ids.update(r[0] for r in rows)
    finally:
        conn.close()

    for expected_id in (
        "CUST-001", "CUST-002", "CUST-003",
        "ACC-101", "ACC-202", "ACC-303",
        "TX-9001", "TX-9002", "TX-9003",
        "SAN-1001", "SAN-1002", "SAN-1003",
        "ALT-501", "ALT-502",
    ):
        assert expected_id in existing_ids

    all_answers = " ".join(q["expected_answer"] for q in load_eval_questions(str(BANKING_QUESTIONS_PATH)))
    for key_id in ("CUST-002", "ACC-202", "TX-9001", "TX-9002", "TX-9003", "SAN-1001", "SAN-1002", "SAN-1003", "ALT-501", "ALT-502"):
        assert key_id in all_answers


def test_generic_jev_eval_metric_is_domain_agnostic_and_pinned():
    """Verify make_generic_jev_eval_metric is pinned to jev-1.13.0 and has no manufacturing wording."""
    assert shim_make_generic is make_generic_jev_eval_metric
    assert SHIM_GENERIC_CRITERIA == GENERIC_JUDGE_CRITERIA
    assert callable(make_domain_jev_eval_metric)  # preserved intact

    mock_model = MockBankingSystemOneModel(model_name=PINNED_JEV_MODEL)
    metric = make_generic_jev_eval_metric(system_one_model=mock_model, threshold=0.75)

    assert metric.name == "Domain Quality"
    assert len(metric.questions) == 5
    combined_text = " ".join(
        getattr(q, "question", None) or getattr(q, "statement", "")
        for q in metric.questions
    ).lower()
    for mfg_word in ("torque", "pressure", "dimension", "manufacturing", "lug nut"):
        assert mfg_word not in combined_text
    assert "numerical" in combined_text
    assert "hallucinated" in combined_text
    assert "failure mode" in combined_text

    tc = LLMTestCase(
        input="What is the wire transfer threshold in POL-101?",
        actual_output="Under POL-101, wire transfers exceeding $10,000 require screening and over $1,000,000 require senior management approval.",
        expected_output="Under POL-101, wire transfers over $10,000 must be screened and over $1,000,000 require senior management approval.",
        retrieval_context=["[POL-101] Screen wires > $10,000; senior approval > $1,000,000."],
        metadata={"question_id": "BANK-R1", "category": "retrieval"},
    )
    res = evaluate_test_case_with_deepeval(
        test_case=tc,
        eval_mode="system_one",
        system_one_model=mock_model,
        manufacturing_metric=metric,
        concurrent_metrics=False,
    )
    assert res.system_one_model == PINNED_JEV_MODEL
    assert res.passed is True
    assert res.failure_mode == "none"


def test_resolve_domain_pack_config_for_banking():
    """Verify domain pack resolution by short name, YAML path, and DomainConfig object."""
    by_name = _resolve_domain_pack_config("banking")
    by_path = _resolve_domain_pack_config(str(BANKING_PACK_PATH))
    cfg = DomainConfig.from_yaml_file(BANKING_PACK_PATH)
    by_obj = _resolve_domain_pack_config(cfg)

    for info in (by_name, by_path, by_obj):
        assert info["domain_id"] == "banking_aml"
        assert info["sql_tool_name"] == "query_banking_database"
        assert info["doc_tool_name"] == "search_compliance_documents"
        assert info["is_manufacturing"] is False
        assert info["system_one_model"] == PINNED_JEV_MODEL

    assert Path(by_name["questions_path"]).name == "eval_questions.json"


def test_banking_single_question_uses_banking_tools_not_manufacturing():
    """Verify eval_runner enforces banking tool names when domain_pack is banking."""
    questions = load_eval_questions(str(BANKING_QUESTIONS_PATH))
    q_m1 = next(q for q in questions if q["id"] == "BANK-M1")

    mock_model = MockBankingSystemOneModel(model_name=PINNED_JEV_MODEL)
    graph = FakeBankingAgentGraph()

    result = run_single_eval_question(
        agent_graph=graph,
        question_data=q_m1,
        role="chief_risk_officer",
        domain_pack=str(BANKING_PACK_PATH),
        system_one_model=mock_model,
        eval_mode="system_one",
        fallback_to_expected_context=False,
    )

    assert result.scoring_mode == "deepeval_system_one"
    assert result.checks["expected_tools_covered"] is True
    assert set(result.tools_called) == {"query_banking_database", "search_compliance_documents"}
    assert result.deepeval_metrics is not None
    assert result.deepeval_metrics["tool_correctness"] == 1.0
    assert result.passed is True


def test_banking_suite_emits_5_pillar_report_tagged_by_domain_pack(tmp_path):
    """Verify running the Banking pack produces the same 5-pillar Markdown/JSON scorecard tagged with banking_aml."""
    mock_model = MockBankingSystemOneModel(model_name=PINNED_JEV_MODEL)
    graph = FakeBankingAgentGraph()

    summary, results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=None,
        run_label="banking_smoke",
        reports_dir=str(tmp_path),
        role="chief_risk_officer",
        domain_pack="banking",
        questions_path=str(BANKING_QUESTIONS_PATH),
        system_one_model=mock_model,
        eval_mode="system_one",
        fallback_to_expected_context=False,
    )

    assert len(results) == 12
    assert summary["domain_pack"] == "banking_aml"
    assert summary["scoring_mode"] == "deepeval_system_one"
    assert summary["pass_rate"] == 1.0

    # Verify JSON report schema matches manufacturing 5-pillar scorecard
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["domain_pack"] == "banking_aml"
    assert payload["summary"]["domain_pack"] == "banking_aml"
    assert payload["scoring_mode"] == "deepeval_system_one"
    assert "latency_p50_s" in payload
    assert "latency_p95_s" in payload
    assert payload["deepeval_summary"] is not None
    assert payload["deepeval_summary"]["system_one_model"] == PINNED_JEV_MODEL
    assert payload["deepeval_summary"]["total_evaluated"] == 12

    pillars = payload["pillars"]
    assert set(pillars.keys()) == {
        "task_accuracy",
        "grounding_retrieval",
        "agentic_reasoning_tools",
        "safety_governance",
        "efficiency",
    }
    assert pillars["task_accuracy"]["available"] is True
    assert pillars["safety_governance"]["hitl_escalation_count"] >= 1

    # Verify Markdown scorecard tags domain pack and uses domain-agnostic quality label
    md_text = md_path.read_text(encoding="utf-8")
    assert "**Domain pack**: `banking_aml`" in md_text
    assert "| Domain Pack | `banking_aml` |" in md_text
    assert "## 5-Pillar Scorecard" in md_text
    assert "Domain Quality" in md_text
    assert "Mfg Quality" not in md_text

    # Confirm the generic (non-manufacturing) JevEval rubric was actually sent to System One
    seen_texts = " ".join(str(q) for q in mock_model.seen_questions).lower()
    assert "monetary amount" in seen_texts
    assert "torque specification" not in seen_texts


def test_banking_suite_deterministic_only_without_typesafe_key(monkeypatch, tmp_path):
    """Verify missing TYPESAFE_API_KEY falls back cleanly to deterministic_only while keeping domain_pack tag."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    graph = FakeBankingAgentGraph()
    subset = load_eval_questions(str(BANKING_QUESTIONS_PATH), limit=3)

    summary, results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=subset,
        run_label="banking_det_only",
        reports_dir=str(tmp_path),
        role="chief_risk_officer",
        domain_pack=str(BANKING_PACK_PATH),
        eval_mode="system_one",
    )

    assert len(results) == 3
    assert summary["domain_pack"] == "banking_aml"
    assert summary["scoring_mode"] == "deterministic_only"
    assert summary["pillars"]["task_accuracy"]["available"] is False
    assert summary["pillars"]["task_accuracy"]["quality_pass_rate"] is None

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["domain_pack"] == "banking_aml"
    assert payload["scoring_mode"] == "deterministic_only"

    md_text = md_path.read_text(encoding="utf-8")
    assert "`banking_aml`" in md_text
    assert "deterministic_only" in md_text


def test_report_helpers_preserve_default_when_domain_pack_omitted():
    """Verify build_summary and generate_markdown_report remain backwards-compatible without domain_pack."""
    from enterprise_agent.evaluation.scoring import score_answer

    res = score_answer(
        answer="Torque spec is 105 Nm per [SOP-OPR-101].",
        golden="105 Nm per SOP-OPR-101.",
        expected_tools={"search_sop_documents"},
        tools_called=["search_sop_documents"],
        source_docs=["SOP-OPR-101"],
        question_id="R1",
        category="retrieval",
    )
    summary = build_summary([res])
    assert summary["domain_pack"] is None
    md = generate_markdown_report([res], run_label="mfg-default")
    assert "Mfg Quality" in md
    assert "**Domain pack**" not in md


@pytest.mark.parametrize("bad_pack", ["nonexistent_pack"])
def test_resolve_domain_pack_config_missing_raises(bad_pack):
    with pytest.raises(FileNotFoundError):
        _resolve_domain_pack_config(bad_pack)
