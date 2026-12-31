"""Unit tests for Jev reasoning controller and token telemetry."""

from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from nga.graph.orchestrator import _route_after_agent
from nga.graph.state import AgentState
from nga.rag_agent.jev_reasoning import (
    calculate_reasoning_token_telemetry,
    detect_cross_source_contradiction,
    evaluate_evidence_sufficiency,
    evaluate_fact_groundedness,
    get_typesafe_api_key,
    plan_speculative_fanout,
)


def test_typesafe_api_key_resolution(monkeypatch):
    """Test environment resolution for TYPESAFE_API_KEY."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert get_typesafe_api_key() is None

    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_live_key_999")
    assert get_typesafe_api_key() == "ts_live_key_999"

    monkeypatch.setenv("TYPESAFE_API_KEY", "your-key-here")
    assert get_typesafe_api_key() is None


def test_sufficiency_fallback_when_unconfigured(monkeypatch):
    """When API key is not configured, sufficiency check should gracefully fall back."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    res = evaluate_evidence_sufficiency(
        query="What is the torque for station 3?",
        question_parts=["What is the torque for station 3?"],
        evidence="Some evidence",
    )
    assert res.is_complete is False
    assert res.source == "fallback"


def test_sufficiency_empty_evidence():
    """Empty evidence should return incomplete without making API calls."""
    res = evaluate_evidence_sufficiency(
        query="What is the torque?",
        question_parts=["What is the torque?"],
        evidence="",
        api_key="ts_mock_key",
    )
    assert res.is_complete is False
    assert res.source == "fallback"


def test_sufficiency_with_mocked_jev_complete():
    """Test Jev sufficiency check when evidence is complete (early exit)."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    # Mock Noul, Score, Choice answers
    mock_noul = MagicMock()
    mock_noul.probability = 0.92

    mock_score = MagicMock()
    mock_score.score = 4

    mock_choice = MagicMock()
    mock_choice.choice = "proceed_to_synthesis"
    mock_choice.confidence = 0.90

    mock_resp.answers = {
        "is_sufficient": mock_noul,
        "evidence_completeness": mock_score,
        "next_action": mock_choice,
    }
    mock_client.system_one.return_value = mock_resp

    res = evaluate_evidence_sufficiency(
        query="What is the torque specification?",
        question_parts=["What is the torque specification?"],
        evidence="SOP-OPR-101: Torque is 105 Nm ± 5%.",
        client=mock_client,
    )

    assert res.is_complete is True
    assert res.completeness_score == 4
    assert res.is_sufficient_prob == 0.92
    assert res.next_action == "proceed_to_synthesis"
    assert res.source == "typesafe_jev"


def test_sufficiency_with_mocked_jev_incomplete():
    """Test Jev sufficiency check when evidence is incomplete."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    mock_noul = MagicMock()
    mock_noul.probability = 0.35

    mock_score = MagicMock()
    mock_score.score = 2

    mock_choice = MagicMock()
    mock_choice.choice = "search_documents"
    mock_choice.confidence = 0.85

    mock_resp.answers = {
        "is_sufficient": mock_noul,
        "evidence_completeness": mock_score,
        "next_action": mock_choice,
    }
    mock_client.system_one.return_value = mock_resp

    res = evaluate_evidence_sufficiency(
        query="What is the torque specification?",
        question_parts=["What is the torque specification?"],
        evidence="General maintenance overview with no numbers.",
        client=mock_client,
    )

    assert res.is_complete is False
    assert res.completeness_score == 2
    assert res.next_action == "search_documents"


def test_token_telemetry_calculation():
    """Test Token Consumption & Cost Telemetry KPIs using active model pricing."""
    telemetry = calculate_reasoning_token_telemetry(
        llm_prompt_tokens=2400,
        llm_completion_tokens=400,
        jev_calls_count=2,
        jev_input_tokens=800,
        tool_rounds_executed=2,
        early_exit_triggered=True,
        model_name="deepseek/deepseek-v4.1-flash",
    )

    # 1. Output tokens for Jev must be strictly 0
    assert telemetry["system_one_jev"]["output_tokens"] == 0
    assert telemetry["kpis"]["output_token_elimination_rate_pct"] == 100.0

    # 2. Pricing resolved from active MODEL_REGISTRY
    assert telemetry["system_two_llm"]["model_name"] == "deepseek/deepseek-v4.1-flash"
    assert telemetry["system_two_llm"]["pricing_known"] is True
    assert telemetry["system_two_llm"]["pricing_source"] == "openrouter_list_approx"
    # 2400 * $0.05/1M + 400 * $0.24/1M = 0.00012 + 0.000096 = 0.000216
    assert telemetry["system_two_llm"]["cost_usd"] == 0.000216

    # 3. Estimated counterfactual TCER labeled explicitly and < 0.50 on early exit
    assert telemetry["kpis"]["tcer_basis"] == "estimated_counterfactual"
    assert "Estimated Counterfactual TCER" in telemetry["kpis"]["tcer_label"]
    assert telemetry["kpis"]["estimated_counterfactual_tcer"] < 0.50
    assert telemetry["kpis"]["tcer"] == telemetry["kpis"]["estimated_counterfactual_tcer"]

    # 4. Cost savings % must be positive and explicitly marked estimated counterfactual
    assert telemetry["kpis"]["savings_basis"] == "estimated_counterfactual"
    assert telemetry["kpis"]["estimated_counterfactual_cost_savings_pct"] > 50.0
    assert telemetry["kpis"]["cost_savings_pct"] == telemetry["kpis"]["estimated_counterfactual_cost_savings_pct"]
    assert telemetry["kpis"]["early_exit_triggered"] is True


def test_token_telemetry_unknown_model_pricing():
    """Unknown or omitted models must flag unknown pricing instead of billing at Claude 3.5 rates."""
    telemetry = calculate_reasoning_token_telemetry(
        llm_prompt_tokens=2400,
        llm_completion_tokens=400,
        jev_calls_count=2,
        jev_input_tokens=800,
        tool_rounds_executed=2,
        early_exit_triggered=True,
        model_name="unknown/custom-model",
    )

    assert telemetry["system_two_llm"]["pricing_known"] is False
    assert telemetry["system_two_llm"]["pricing_source"] == "unknown"
    assert telemetry["system_two_llm"]["cost_usd"] is None
    assert telemetry["totals"]["pricing_known"] is False
    assert telemetry["totals"]["pricing_source"] == "unknown"
    # Total reflects only known Jev cost (800 * $0.042/1M = 0.000034)
    assert telemetry["totals"]["total_cost_usd"] == telemetry["system_one_jev"]["cost_usd"]
    assert telemetry["kpis"]["pricing_known"] is False
    assert telemetry["kpis"]["estimated_counterfactual_cost_usd"] is None
    assert telemetry["kpis"]["estimated_counterfactual_cost_savings_pct"] is None
    assert telemetry["kpis"]["tcer_basis"] == "estimated_counterfactual"


def test_route_after_agent_layer1_circuit_breaker():
    """Layer 1 mechanical circuit breaker must trip at MAX_TOOL_CALL_ROUNDS."""
    tool_call_msg = AIMessage(
        content="I will call a tool",
        tool_calls=[{"name": "search_sop_documents", "args": {"query": "torque"}, "id": "1"}],
    )
    # Simulate 8 rounds of tool calling
    messages = []
    for _ in range(8):
        messages.append(tool_call_msg)
        messages.append(ToolMessage(content="Some result", tool_call_id="1"))
    messages.append(tool_call_msg)

    state: AgentState = {
        "messages": messages,
        "question_parts": ["q"],
        "answered_parts": [],
        "unanswered_parts": [],
        "sql_results": [],
        "retrieved_docs": [],
        "final_answer": None,
        "pending_recommendation": None,
        "user_role": "operator",
        "user_level": 1,
        "model_route": None,
        "evidence_sufficiency": None,
        "token_usage": None,
    }

    # Should force route to synthesis unconditionally
    route = _route_after_agent(state)
    assert route == "synthesis"


def test_route_after_agent_layer2_semantic_early_exit():
    """Layer 2 semantic sufficiency gate triggers early exit before round 8."""
    human = HumanMessage(content="What is the torque for Station 3?")
    tool_call = AIMessage(
        content="Calling search",
        tool_calls=[{"name": "search_sop_documents", "args": {"query": "torque"}, "id": "tc1"}],
    )
    tool_resp = ToolMessage(content="SOP-101: 105 Nm", tool_call_id="tc1")
    agent_msg = AIMessage(
        content="Calling search again",
        tool_calls=[{"name": "search_sop_documents", "args": {"query": "tolerance"}, "id": "tc2"}],
    )

    state: AgentState = {
        "messages": [human, tool_call, tool_resp, agent_msg],
        "question_parts": ["What is the torque for Station 3?"],
        "answered_parts": [],
        "unanswered_parts": [],
        "sql_results": [],
        "retrieved_docs": [],
        "final_answer": None,
        "pending_recommendation": None,
        "user_role": "operator",
        "user_level": 1,
        "model_route": None,
        "evidence_sufficiency": None,
        "token_usage": None,
    }

    # Mock Jev evaluating evidence as complete
    with patch("nga.graph.orchestrator.evaluate_evidence_sufficiency") as mock_eval:
        from nga.rag_agent.jev_reasoning import SufficiencyResult
        mock_eval.return_value = SufficiencyResult(
            is_complete=True,
            completeness_score=4,
            is_sufficient_prob=0.95,
            next_action="proceed_to_synthesis",
            confidence=0.92,
            source="typesafe_jev",
        )

        route = _route_after_agent(state)
        # Should early exit to synthesis even though only 1 tool round ran
        assert route == "synthesis"


def test_groundedness_fallback_when_unconfigured(monkeypatch):
    """When API key is not configured, groundedness check should gracefully fall back."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    res = evaluate_fact_groundedness(
        query="What is the torque for station 3?",
        evidence="SOP-101 states 105 Nm.",
        generated_answer="The torque is 105 Nm per SOP-101.",
    )
    assert res.is_grounded is True
    assert res.groundedness_score == 4
    assert res.source == "fallback"


def test_groundedness_empty_evidence():
    """Empty evidence should fail grounding check immediately."""
    res = evaluate_fact_groundedness(
        query="What is the torque?",
        evidence="",
        generated_answer="The torque is 999 Nm.",
        api_key="ts_mock_key",
    )
    assert res.is_grounded is False
    assert res.groundedness_score == 1
    assert res.source == "fallback"


def test_groundedness_with_mocked_jev_pass():
    """Test Jev grounding check when answer is fully supported."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    mock_noul = MagicMock()
    mock_noul.probability = 0.95

    mock_score = MagicMock()
    mock_score.score = 5

    mock_choice = MagicMock()
    mock_choice.choice = "none"
    mock_choice.confidence = 0.92

    mock_resp.answers = {
        "is_faithful": mock_noul,
        "groundedness": mock_score,
        "unsupported_claim_type": mock_choice,
    }
    mock_client.system_one.return_value = mock_resp

    res = evaluate_fact_groundedness(
        query="What is the wheel torque specification?",
        evidence="SOP-CHASSIS-04: Torque is 105 Nm ± 5%.",
        generated_answer="The wheel torque specification is 105 Nm ± 5% per SOP-CHASSIS-04.",
        client=mock_client,
    )

    assert res.is_grounded is True
    assert res.groundedness_score == 5
    assert res.is_faithful_prob == 0.95
    assert res.unsupported_claim_type == "none"
    assert res.source == "typesafe_jev"


def test_groundedness_with_mocked_jev_hallucination():
    """Test Jev grounding check catching hallucinated specs."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    mock_noul = MagicMock()
    mock_noul.probability = 0.08

    mock_score = MagicMock()
    mock_score.score = 1

    mock_choice = MagicMock()
    mock_choice.choice = "invented_numeric_spec"
    mock_choice.confidence = 0.91

    mock_resp.answers = {
        "is_faithful": mock_noul,
        "groundedness": mock_score,
        "unsupported_claim_type": mock_choice,
    }
    mock_client.system_one.return_value = mock_resp

    res = evaluate_fact_groundedness(
        query="What is the torque specification?",
        evidence="SOP-CHASSIS-04: Torque is 105 Nm.",
        generated_answer="The torque is 250 Nm and must be checked every 10 minutes.",
        client=mock_client,
    )

    assert res.is_grounded is False
    assert res.groundedness_score == 1
    assert res.is_faithful_prob == 0.08
    assert res.unsupported_claim_type == "invented_numeric_spec"
    assert res.source == "typesafe_jev"


def test_synthesis_node_with_jev_grounding_quarantine(monkeypatch):
    """Synthesis node quarantines response if Jev detects ungrounded claims."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter-key")
    from nga.config import Settings
    from nga.graph.orchestrator import _make_synthesis_node
    from nga.rag_agent.jev_reasoning import FactGroundednessResult

    settings = Settings.from_env()
    synthesis_fn = _make_synthesis_node(settings)

    human = HumanMessage(content="What is the torque?")
    tool_call = AIMessage(
        content="Calling search",
        tool_calls=[{"name": "search_sop_documents", "args": {"query": "torque"}, "id": "tc1"}],
    )
    tool_resp = ToolMessage(content="SOP-101: 105 Nm", tool_call_id="tc1")
    agent_msg = AIMessage(content="DIRECT ANSWER: The torque is 500 Nm.\nFINDINGS:\n- Fake spec\nEVIDENCE:\n- doc_id: SOP-101")

    state: AgentState = {
        "messages": [human, tool_call, tool_resp, agent_msg],
        "question_parts": ["What is the torque?"],
        "answered_parts": [],
        "unanswered_parts": [],
        "sql_results": [],
        "retrieved_docs": [],
        "final_answer": None,
        "pending_recommendation": None,
        "user_role": "operator",
        "user_level": 1,
        "model_route": None,
        "evidence_sufficiency": None,
        "token_usage": None,
        "fact_groundedness": None,
    }

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = {
        "direct_answer": "The torque is 500 Nm.",
        "findings": ["Fake spec"],
        "evidence": [{"source_type": "document", "citation": "SOP-101"}],
    }
    mock_llm.with_structured_output.return_value = mock_structured

    with patch("nga.graph.orchestrator.make_chat_model", return_value=mock_llm), \
         patch("nga.graph.orchestrator.evaluate_fact_groundedness") as mock_ground:
        mock_ground.return_value = FactGroundednessResult(
            is_faithful=False,
            is_faithful_prob=0.10,
            groundedness_score=1,
            unsupported_claim_type="invented_numeric_spec",
            unsupported_claim_conf=0.92,
            is_grounded=False,
            source="typesafe_jev",
        )

        result = synthesis_fn(state)
        final_answer = result["final_answer"]
        assert "Grounding Verification Alert" in final_answer["direct_answer"]
        assert "Quarantined ungrounded assertion" in final_answer["findings"][0]
        assert result["fact_groundedness"]["is_grounded"] is False
        assert result["token_usage"]["system_one_jev"]["eval_calls"] == 2


def test_plan_speculative_fanout_fallback(monkeypatch):
    """Fallback keyword heuristic identifies target domains without API key."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    plan = plan_speculative_fanout(
        query="What is the torque specification for the caliper and how many units were assembled today at Station 3?",
    )
    assert plan.needs_sql_db is True
    assert plan.needs_sop_procedures is True
    assert "sql_database" in plan.recommended_sources
    assert "sop_procedures" in plan.recommended_sources
    assert plan.cross_source_depth == "dual_source"
    assert plan.source == "fallback"


def test_plan_speculative_fanout_with_mocked_jev():
    """Mocked Jev predicts multi-source fan-out requirements."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    noul_sql = MagicMock(probability=0.91)
    noul_sop = MagicMock(probability=0.88)
    noul_qual = MagicMock(probability=0.78)
    noul_maint = MagicMock(probability=0.15)
    choice_depth = MagicMock(choice="triangulation")

    mock_resp.answers = {
        "needs_sql_db": noul_sql,
        "needs_sop_procedures": noul_sop,
        "needs_supplier_quality": noul_qual,
        "needs_maintenance_logs": noul_maint,
        "cross_source_depth": choice_depth,
    }
    mock_client.system_one.return_value = mock_resp

    plan = plan_speculative_fanout(
        query="Investigate root cause of caliper bolt failures including SCAR reports and build yields.",
        client=mock_client,
    )

    assert plan.needs_sql_db is True
    assert plan.needs_sop_procedures is True
    assert plan.needs_supplier_quality is True
    assert plan.needs_maintenance_logs is False
    assert plan.cross_source_depth == "triangulation"
    assert "supplier_quality" in plan.recommended_sources
    assert plan.source == "typesafe_jev"


def test_detect_cross_source_contradiction_precedence_scar_over_sop():
    """SCAR containment notice takes precedence over standard SOP specification."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    noul_contra = MagicMock(probability=0.94)
    choice_nature = MagicMock(choice="numeric_tolerance")

    mock_resp.answers = {
        "has_contradiction": noul_contra,
        "conflict_nature": choice_nature,
    }
    mock_client.system_one.return_value = mock_resp

    source_sop = {
        "type": "SOP",
        "citation": "SOP-CHASSIS-04",
        "content": "Wheel lug nut nominal torque: 105 Nm ± 5%.",
    }
    source_scar = {
        "type": "SCAR",
        "citation": "SCAR-2025-007",
        "content": "Interim containment: tighten lug nuts to 108 Nm pending supplier investigation.",
    }

    res = detect_cross_source_contradiction(source_sop, source_scar, client=mock_client)
    assert res.has_contradiction is True
    assert res.conflict_nature == "numeric_tolerance"
    # SCAR (Rank 1) must override SOP (Rank 3)
    assert "SCAR-2025-007 (Rank 1) overrides SOP-CHASSIS-04 (Rank 3)" in res.precedence_rule
    assert "[DETECTED SPECIFICATION CONFLICT]" in res.resolution_guidance


def test_detect_cross_source_contradiction_no_conflict():
    """Compatible sources evaluate to no contradiction."""
    mock_client = MagicMock()
    mock_resp = MagicMock()

    noul_contra = MagicMock(probability=0.08)
    choice_nature = MagicMock(choice="none")

    mock_resp.answers = {
        "has_contradiction": noul_contra,
        "conflict_nature": choice_nature,
    }
    mock_client.system_one.return_value = mock_resp

    source_a = {
        "type": "SOP",
        "citation": "SOP-101",
        "content": "Torque: 105 Nm.",
    }
    source_b = {
        "type": "database",
        "citation": "torque_logs",
        "content": "Recorded torque 104.8 Nm on station 3.",
    }

    res = detect_cross_source_contradiction(source_a, source_b, client=mock_client)
    assert res.has_contradiction is False
    assert res.conflict_nature == "none"
    assert res.resolution_guidance == ""


def test_prepare_node_with_speculative_fanout(monkeypatch):
    """Prepare node initializes fanout_plan in state."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter-key")
    from nga.config import Settings
    from nga.graph.orchestrator import _make_prepare_node

    settings = Settings.from_env()
    prep_fn = _make_prepare_node(settings)

    state: AgentState = {
        "messages": [HumanMessage(content="What is the torque specification and defect rate at Station 3?")],
        "question_parts": [],
        "answered_parts": [],
        "unanswered_parts": [],
        "sql_results": [],
        "retrieved_docs": [],
        "final_answer": None,
        "pending_recommendation": None,
        "user_role": "operator",
        "user_level": 1,
        "model_route": None,
        "evidence_sufficiency": None,
        "token_usage": None,
        "fact_groundedness": None,
        "fanout_plan": None,
        "contradiction_resolution": None,
    }

    result = prep_fn(state)
    assert "fanout_plan" in result
    assert result["fanout_plan"]["cross_source_depth"] in ("single_source", "dual_source", "triangulation")
    assert "recommended_sources" in result["fanout_plan"]


def test_synthesis_node_follows_routed_model_and_fallback(monkeypatch):
    """Synthesis node dynamically resolves model from state['model_route'] or falls back to openrouter_model."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter-key")
    from nga.config import Settings
    from nga.graph.orchestrator import _make_synthesis_node

    settings = Settings.from_env()
    synthesis_fn = _make_synthesis_node(settings)

    base_state: AgentState = {
        "messages": [
            HumanMessage(content="What is the torque?"),
            AIMessage(content="DIRECT ANSWER: The torque is 45 Nm.\nFINDINGS:\n- Spec is 45 Nm"),
        ],
        "question_parts": ["What is the torque?"],
        "answered_parts": [],
        "unanswered_parts": [],
        "sql_results": [],
        "retrieved_docs": [],
        "final_answer": None,
        "pending_recommendation": None,
        "user_role": "operator",
        "user_level": 1,
        "model_route": None,
        "evidence_sufficiency": None,
        "token_usage": None,
        "fact_groundedness": None,
        "fanout_plan": None,
        "contradiction_resolution": None,
    }

    created_overrides = []

    def mock_make_chat_model(cfg, model_override=None):
        created_overrides.append(model_override)
        mock_llm = MagicMock()
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = {"direct_answer": "45 Nm", "findings": []}
        mock_llm.with_structured_output.return_value = mock_structured
        return mock_llm

    with patch("nga.graph.orchestrator.make_chat_model", side_effect=mock_make_chat_model):
        # 1. When model_route is None, should use settings.openrouter_model
        state_fallback = dict(base_state)
        state_fallback["model_route"] = None
        synthesis_fn(state_fallback)
        assert created_overrides[-1] == settings.openrouter_model

        # 2. When model_route has specific model_name, should use routed model
        state_routed = dict(base_state)
        state_routed["model_route"] = {"model_name": "custom/routed-model-v1"}
        synthesis_fn(state_routed)
        assert created_overrides[-1] == "custom/routed-model-v1"


def test_evidence_reference_source_type_normalization():
    """EvidenceReference normalizes aliases like 'database', 'sop', 'nga_database' to 'sql' or 'document'."""
    from nga.models.answer_schema import EvidenceReference, FinalAnswer

    # Direct model construction
    ref_db = EvidenceReference(source_type="database", citation="defects")
    assert ref_db.source_type == "sql"

    ref_sop = EvidenceReference(source_type="sop", citation="SOP-101")
    assert ref_sop.source_type == "document"

    ref_nga = EvidenceReference(source_type="query_nga_database", citation="nc_records")
    assert ref_nga.source_type == "sql"

    # In FinalAnswer
    fa = FinalAnswer(
        direct_answer="Found 2 issues",
        evidence=[
            {"source_type": "database", "citation": "defects"},
            {"source_type": "sop", "citation": "QCR-501"},
        ],
    )
    assert fa.evidence[0].source_type == "sql"
    assert fa.evidence[1].source_type == "document"


def test_is_negative_or_unanswered():
    """Test detection of negative or unanswered fallback answers."""
    from nga.graph.orchestrator import _is_negative_or_unanswered
    from nga.models.answer_schema import FinalAnswer

    # Negative direct answers
    fa1 = FinalAnswer(direct_answer="No critical issues found in that shift.")
    assert _is_negative_or_unanswered(fa1) is True

    fa2 = FinalAnswer(direct_answer="0 matching records returned from the database.")
    assert _is_negative_or_unanswered(fa2) is True

    fa3 = FinalAnswer(direct_answer="I could not gather supporting evidence from the NGA database.")
    assert _is_negative_or_unanswered(fa3) is True

    # Fully unanswered query
    fa4 = FinalAnswer(
        direct_answer="Unable to process.",
        answered_questions=[],
        unanswered_questions=["What is the status?"],
        findings=[],
    )
    assert _is_negative_or_unanswered(fa4) is True

    # Normal positive answer should NOT be marked negative
    fa5 = FinalAnswer(
        direct_answer="Station 168 has 3 lug nuts torqued to 96.8 Nm.",
        findings=["Defect class A detected"],
    )
    assert _is_negative_or_unanswered(fa5) is False


def test_summarize_tool_results_formats_sql():
    """_summarize_tool_results formats SQL output into human-readable [SQL QUERY RESULT]."""
    import json

    from langchain_core.messages import ToolMessage

    from nga.graph.orchestrator import _summarize_tool_results

    sql_payload = {
        "query": "SELECT * FROM defects WHERE defect_class = 'A'",
        "rows": [
            {"id": 1, "vin": "NGA-001", "defect_code": "TORQUE-LOW", "defect_class": "A"}
        ],
        "row_count": 1,
        "tables": ["defects"],
    }
    tool_msg = ToolMessage(
        name="query_nga_database",
        content=json.dumps(sql_payload),
        tool_call_id="tc_sql",
    )

    summary = _summarize_tool_results([tool_msg])
    assert "[SQL QUERY RESULT]" in summary
    assert "Query: SELECT * FROM defects" in summary
    assert "defect_class=A" in summary
    assert "tables: defects" in summary


def test_synthesis_bypasses_grounding_for_negative_answer(monkeypatch):
    """Negative/fallback answers escape hallucination quarantine in synthesis node."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-openrouter-key")
    from langchain_core.messages import HumanMessage, ToolMessage

    from nga.config import Settings
    from nga.graph.orchestrator import _make_synthesis_node
    from nga.graph.state import AgentState

    settings = Settings.from_env()
    synthesis_node = _make_synthesis_node(settings)

    human = HumanMessage(content="Any critical issues in Shift C?")
    tool_msg = ToolMessage(
        name="query_nga_database",
        content='{"query": "SELECT * FROM defects", "rows": [], "row_count": 0, "tables": ["defects"]}',
        tool_call_id="tc1",
    )
    # Mock LLM answering with a negative result
    ai_raw = AIMessage(
        content='{"direct_answer": "No critical issues occurred in that shift.", "findings": [], "evidence": []}'
    )

    state: AgentState = {
        "messages": [human, tool_msg, ai_raw],
        "question_parts": ["Any critical issues in Shift C?"],
        "answered_parts": [],
        "unanswered_parts": [],
        "sql_results": [],
        "retrieved_docs": [],
        "final_answer": None,
        "pending_recommendation": None,
        "user_role": "manager",
        "user_level": 4,
        "model_route": None,
        "evidence_sufficiency": None,
        "token_usage": None,
        "fact_groundedness": None,
        "fanout_plan": None,
        "contradiction_resolution": None,
    }

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = {
        "direct_answer": "No critical issues occurred in that shift.",
        "findings": [],
        "evidence": [],
    }
    mock_llm.with_structured_output.return_value = mock_structured

    # evaluate_fact_groundedness should NOT even be called for negative/fallback answers
    with patch("nga.graph.orchestrator.make_chat_model", return_value=mock_llm), \
         patch("nga.graph.orchestrator.evaluate_fact_groundedness") as mock_grounding:
        res = synthesis_node(state)
        mock_grounding.assert_not_called()

        fa = res.get("final_answer") or {}
        # Must NOT be replaced with quarantine notice
        assert "Grounding Verification Alert" not in fa.get("direct_answer", "")
        assert "No critical issues" in fa.get("direct_answer", "")
        # Grounding status is marked bypassed
        fg = res.get("fact_groundedness") or {}
        assert fg.get("source") == "negative_result_bypass"
        assert fg.get("is_grounded") is True


