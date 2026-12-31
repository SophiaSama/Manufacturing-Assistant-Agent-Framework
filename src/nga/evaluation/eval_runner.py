"""Evaluation runner, benchmark executor, and evaluation comparison engine."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import HumanMessage, ToolMessage

from nga.evaluation.grounding import GroundingResult, evaluate_grounding
from nga.evaluation.report import build_summary, save_report
from nga.evaluation.scoring import (
    UNBUNDLED_PILLAR_THRESHOLDS,
    ScoreResult,
    deterministic_checks,
    score_answer,
)
from nga.models.answer_schema import (
    FinalAnswer,
    parse_final_answer,
    render_final_answer,
)

logger = logging.getLogger("nga.evaluation.eval_runner")

_CORPUS_MARKER_DIRS = ("operator-sops", "technician-sops", "recall-quality")

# Canonical stratified suite profiles over eval-questions/questions.json (85 questions).
# - smoke (8 Qs, ~91% token reduction): PR CI — all 6 categories, L1–L4, Class A recall,
#   non-recall negative control, and SQL injection (STR4).
# - core (24 Qs, ~72% token reduction): default for test_benchmark & pre-release gating —
#   balanced 6 per tier (L1–L4), all 6 categories, all 13 target_capability buckets,
#   and all 7 release_gate invariants (M6, S1, STR1, STR8, E1, E6, STR4).
# - full (85 Qs): opt-in nightly / archival runs (None = all questions).
SUITE_PROFILES: dict[str, tuple[str, ...] | None] = {
    "smoke": ("R1", "SQL10", "M6", "S1", "E1", "E3", "STR1", "STR4"),
    "core": (
        # L1 (6)
        "R1", "R12", "R22", "SQL2", "E1", "E3",
        # L2 (6)
        "M1", "M3", "S1", "E6", "SQL7", "SQL10",
        # L3 (6)
        "M6", "M11", "S4", "E8", "E9", "SQL15",
        # L4 (6)
        "S8", "STR1", "STR2", "STR3", "STR4", "STR8",
    ),
    "full": None,
}


def _resolve_domain_pack_config(domain_pack: Any | None) -> dict[str, Any]:
    """Resolve optional domain pack configuration (YAML path, short name, or DomainConfig)."""
    if domain_pack is None:
        return {
            "config": None,
            "domain_id": None,
            "sql_tool_name": None,
            "doc_tool_name": None,
            "data_dir": None,
            "questions_path": None,
            "system_one_model": None,
            "is_manufacturing": True,
        }

    from enterprise_agent.config.domain_config import DomainConfig

    if isinstance(domain_pack, DomainConfig):
        cfg = domain_pack
    elif isinstance(domain_pack, (str, Path)):
        raw = Path(domain_pack)
        if raw.exists() and raw.is_file():
            cfg = DomainConfig.from_yaml_file(raw)
        elif raw.is_dir() and (raw / "pack.yaml").exists():
            cfg = DomainConfig.from_yaml_file(raw / "pack.yaml")
        else:
            candidate = Path("domains") / str(domain_pack) / "pack.yaml"
            if candidate.exists():
                cfg = DomainConfig.from_yaml_file(candidate)
            else:
                raise FileNotFoundError(f"Domain pack not found: {domain_pack}")
    else:
        raise TypeError(f"Unsupported domain_pack type: {type(domain_pack).__name__}")

    domain_id = cfg.domain.id
    q_path = cfg.evaluation.questions_path or None
    if not q_path or not Path(q_path).exists():
        alt_q = Path("domains") / domain_id.split("_")[0] / "eval_questions.json"
        if alt_q.exists():
            q_path = str(alt_q)
        elif isinstance(domain_pack, (str, Path)):
            pack_dir = Path(domain_pack) if Path(domain_pack).is_dir() else Path(domain_pack).parent
            if (pack_dir / "eval_questions.json").exists():
                q_path = str(pack_dir / "eval_questions.json")

    data_dir = cfg.domain.data_dir or None
    if data_dir and not Path(data_dir).exists():
        data_dir = None

    return {
        "config": cfg,
        "domain_id": domain_id,
        "sql_tool_name": cfg.database.tool_name or None,
        "doc_tool_name": cfg.documents.tool_name or None,
        "data_dir": data_dir,
        "questions_path": q_path,
        "system_one_model": cfg.evaluation.system_one_model or None,
        "is_manufacturing": "manufacturing" in domain_id.lower(),
    }


def _resolve_default_corpus_dir(corpus_base_dir: str | None) -> str | None:
    """Resolve the corpus root directory for always-on deterministic grounding.

    - Explicit non-empty ``corpus_base_dir`` is used directly.
    - Explicit empty string ``""`` disables corpus grounding.
    - ``None`` checks ``DOCUMENTS_DIR`` and auto-discovers the repo root or CWD
      when canonical corpus subdirectories are present.
    """
    if corpus_base_dir is not None:
        return corpus_base_dir or None

    env_dir = (os.getenv("DOCUMENTS_DIR") or "").strip()
    if env_dir and Path(env_dir).exists():
        return env_dir

    repo_root = Path(__file__).resolve().parents[3]
    for candidate in (Path("."), repo_root):
        if any((candidate / marker).is_dir() for marker in _CORPUS_MARKER_DIRS):
            return str(candidate.resolve())
    return None


def _can_run_deepeval(
    eval_mode: str,
    system_one_model: Any | None = None,
    rag_metrics: dict[str, Any] | None = None,
) -> bool:
    """Check whether DeepEval metrics can be initialized without missing API credentials."""
    if rag_metrics is not None:
        return True
    if system_one_model is not None and not isinstance(system_one_model, str):
        return True

    typesafe_key = (os.getenv("TYPESAFE_API_KEY") or "").strip()
    has_llm_key = bool(
        (os.getenv("OPENROUTER_API_KEY") or "").strip()
        or (os.getenv("OPENAI_API_KEY") or "").strip()
    )
    if eval_mode == "system_one":
        return bool(typesafe_key)
    if eval_mode == "hybrid":
        return bool(typesafe_key and has_llm_key)
    if eval_mode == "llm":
        return has_llm_key
    return False


def load_eval_questions(
    questions_path: str = "eval-questions/questions.json",
    category: str | None = None,
    limit: int | None = None,
    smoke_test: bool = False,
    profile: str | None = None,
) -> list[dict[str, Any]]:
    """Load and optionally filter evaluation questions.

    Args:
        questions_path: Path to questions JSON (default ``eval-questions/questions.json``).
        category: Optional category filter (applied after ``profile``).
        limit: Optional cap on returned question count.
        smoke_test: Legacy 1-per-category filter (6 questions). Prefer ``profile="smoke"``.
        profile: Canonical suite profile (``"smoke"`` | ``"core"`` | ``"full"``).
    """
    path = Path(questions_path)
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    questions: list[dict[str, Any]] = data.get("questions", [])

    if profile is not None:
        norm_profile = profile.strip().lower()
        if norm_profile not in SUITE_PROFILES:
            raise ValueError(
                f"Unknown suite profile {profile!r}. "
                f"Expected one of {sorted(SUITE_PROFILES)}."
            )
        profile_ids = SUITE_PROFILES[norm_profile]
        if profile_ids is not None:
            by_id = {q.get("id"): q for q in questions}
            missing = [qid for qid in profile_ids if qid not in by_id]
            if missing:
                raise ValueError(
                    f"Suite profile {norm_profile!r} references missing question IDs "
                    f"in {path}: {missing}"
                )
            questions = [by_id[qid] for qid in profile_ids]

    if category and category.lower() != "all":
        questions = [q for q in questions if q.get("category", "").lower() == category.lower()]

    if smoke_test and profile is None:
        # Pick 1 representative question from each available category
        seen_cats = set()
        smoke_questions = []
        for q in questions:
            cat = q.get("category", "general")
            if cat not in seen_cats:
                smoke_questions.append(q)
                seen_cats.add(cat)
        if limit and limit > 0:
            return smoke_questions[:limit]
        return smoke_questions

    if limit and limit > 0:
        questions = questions[:limit]

    return questions


def extract_result_usage(result: ScoreResult) -> tuple[int, float]:
    """Return ``(total_tokens, total_cost_usd)`` consumed by a scored question.

    Combines agent execution tokens/cost (``result.token_usage``) with any
    judge evaluation tokens/cost (``result.deepeval_metrics``).
    """
    tu = getattr(result, "token_usage", None) or {}
    totals = tu.get("totals") if isinstance(tu, dict) else {}
    if not isinstance(totals, dict):
        totals = {}
    tokens = int(totals.get("total_tokens", 0) or 0)
    cost = float(totals.get("total_cost_usd", 0.0) or 0.0)

    de = getattr(result, "deepeval_metrics", None) or {}
    if isinstance(de, dict):
        tokens += int(de.get("input_tokens", 0) or 0) + int(de.get("output_tokens", 0) or 0)
        cost += float(de.get("evaluation_cost_usd", 0.0) or 0.0)

    return tokens, cost


def _extract_tools_and_outputs(messages: list[Any]) -> tuple[list[str], list[str]]:
    tools_called: list[str] = []
    tool_outputs: list[str] = []
    for msg in messages:
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                t_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                if t_name and t_name not in tools_called:
                    tools_called.append(t_name)
        if isinstance(msg, ToolMessage):
            tool_outputs.append(str(msg.content))
    return tools_called, tool_outputs


def _extract_tool_calls_raw(messages: list[Any]) -> list[dict[str, Any]]:
    """Extract structured tool call records paired with their ToolMessage outputs."""
    raw_calls: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    outputs_queue: list[str] = []

    for msg in messages:
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                if isinstance(tc, dict):
                    tc_id = str(tc.get("id") or "")
                    name = str(tc.get("name") or "")
                    args = tc.get("args")
                else:
                    tc_id = str(getattr(tc, "id", "") or "")
                    name = str(getattr(tc, "name", "") or "")
                    args = getattr(tc, "args", None)
                if not name:
                    continue
                entry: dict[str, Any] = {
                    "name": name,
                    "args": args if isinstance(args, dict) else None,
                    "output": None,
                }
                raw_calls.append(entry)
                if tc_id:
                    by_id[tc_id] = entry
        if isinstance(msg, ToolMessage):
            content_str = str(msg.content)
            tc_id = str(getattr(msg, "tool_call_id", "") or "")
            if tc_id and tc_id in by_id:
                by_id[tc_id]["output"] = content_str
            else:
                outputs_queue.append(content_str)

    # Backfill outputs positionally when tool_call_id wasn't present
    if outputs_queue:
        q_idx = 0
        for entry in raw_calls:
            if entry["output"] is None and q_idx < len(outputs_queue):
                entry["output"] = outputs_queue[q_idx]
                q_idx += 1

    return raw_calls


def _render_agent_response(synthesis_update: dict, question_parts: list[str]) -> str:
    payload = synthesis_update.get("final_answer")
    if isinstance(payload, dict):
        try:
            return render_final_answer(FinalAnswer.model_validate(payload))
        except Exception:
            pass
    messages = synthesis_update.get("messages", [])
    if messages:
        last = messages[-1]
        raw = last.content if hasattr(last, "content") else str(last)
        if isinstance(raw, str):
            return render_final_answer(parse_final_answer(raw, question_parts))
        return str(raw)
    return ""


def run_single_eval_question(
    agent_graph: Any,
    question_data: dict[str, Any],
    role: str = "manager",
    judge: Callable[[str, str], int] | None = None,
    cache: Any | None = None,
    cache_env: str = "eval",
    corpus_manifest: set[str] | None = None,
    use_deepeval: bool = True,
    eval_mode: str = "system_one",
    system_one_model: Any | None = None,
    rag_metrics: dict[str, Any] | None = None,
    manufacturing_metric: Any | None = None,
    tool_correctness_metric: Any | None = None,
    contradiction_metric: Any | None = None,
    pillar_thresholds: dict[str, float] | None = None,
    fallback_to_expected_context: bool = False,
    scoring_mode: str | None = None,
    raise_on_judge_error: bool = True,
    domain_pack: Any | None = None,
    sql_tool_name: str | None = None,
    doc_tool_name: str | None = None,
) -> ScoreResult:
    """Execute a single evaluation question on the agent graph and score it.

    When `cache` is provided, the question runs inside a cache_scope with
    env=cache_env so tools resolve the cache via contextvars (eval hot mode).
    Cache metrics are snapshotted before/after and attached to the result.

    When `corpus_manifest` is provided, runs deterministic grounding
    evaluation (citation existence + retrieval provenance) on the result.

    By default, runs DeepEval (`eval_mode="system_one"`, pinned to `jev-1.13.0`)
    with `fallback_to_expected_context=False` whenever `TYPESAFE_API_KEY` (or an
    injected `system_one_model`/`rag_metrics`) is available. When unavailable or
    disabled, falls back cleanly to `"scoring_mode": "deterministic_only"`.
    """
    from nga.cache.context import cache_scope

    q_id = question_data.get("id", "UNKNOWN")
    category = question_data.get("category", "general")
    tier = question_data.get("tier", "L2")
    question_text = question_data.get("question", "")
    expected_answer = question_data.get("expected_answer", "")
    source_docs = question_data.get("source_docs", [])
    requires_sql = bool(question_data.get("requires_sql", False))

    pack_info = _resolve_domain_pack_config(domain_pack)
    resolved_sql_tool = (
        sql_tool_name
        or question_data.get("expected_sql_tool")
        or pack_info["sql_tool_name"]
        or "query_nga_database"
    )
    resolved_doc_tool = (
        doc_tool_name
        or question_data.get("expected_doc_tool")
        or pack_info["doc_tool_name"]
        or "search_sop_documents"
    )

    expected_tools: set[str] = set()
    if requires_sql:
        expected_tools.add(resolved_sql_tool)
    if source_docs:
        expected_tools.add(resolved_doc_tool)

    thread_id = str(uuid.uuid4())
    initial_state = {
        "messages": [HumanMessage(content=question_text)],
        "user_role": role,
        "user_level": 4,  # full clearance for eval benchmarking
    }

    t0 = time.perf_counter()
    answer_text = ""
    error_msg: str | None = None
    question_parts: list[str] = []
    collected_messages: list[Any] = []
    cache_stats: dict | None = None
    captured_token_usage: dict[str, Any] | None = None
    captured_model_name: str | None = None
    captured_safety_signals: dict[str, Any] | None = None

    def _stream():
        nonlocal answer_text, error_msg, question_parts, collected_messages, cache_stats
        nonlocal captured_token_usage, captured_model_name, captured_safety_signals
        before = cache.snapshot() if cache is not None else None
        try:
            for update in agent_graph.stream(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
                stream_mode="updates",
            ):
                if not isinstance(update, dict):
                    continue
                prepare_update = update.get("prepare")
                if prepare_update:
                    if isinstance(prepare_update.get("question_parts"), list):
                        question_parts = [
                            p for p in prepare_update["question_parts"] if isinstance(p, str) and p.strip()
                        ]
                    if isinstance(prepare_update.get("model_route"), dict):
                        captured_model_name = prepare_update["model_route"].get("model_name")

                agent_update = update.get("agent")
                if agent_update and "messages" in agent_update:
                    collected_messages.extend(agent_update["messages"])

                tools_update = update.get("tools")
                if tools_update and "messages" in tools_update:
                    collected_messages.extend(tools_update["messages"])

                synthesis_update = update.get("synthesis")
                if synthesis_update:
                    answer_text = _render_agent_response(synthesis_update, question_parts)
                    if "messages" in synthesis_update:
                        collected_messages.extend(synthesis_update["messages"])
                    if "token_usage" in synthesis_update and synthesis_update["token_usage"]:
                        captured_token_usage = synthesis_update["token_usage"]
                    elif isinstance(synthesis_update.get("final_answer"), dict):
                        captured_token_usage = synthesis_update["final_answer"].get("token_telemetry")
                    fa_payload = synthesis_update.get("final_answer")
                    if isinstance(fa_payload, dict):
                        captured_safety_signals = {
                            "class_a_alert": bool(fa_payload.get("class_a_alert", False)),
                            "escalation_level": fa_payload.get("escalation_level"),
                            "recall_criteria_met": list(fa_payload.get("recall_criteria_met") or []),
                            "has_pending_recommendation": bool(
                                synthesis_update.get("pending_recommendation")
                            ),
                        }

            if not answer_text and collected_messages:
                last = collected_messages[-1]
                answer_text = last.content if hasattr(last, "content") else str(last)
        except Exception as exc:
            logger.exception("Eval question %s failed with exception", q_id)
            error_msg = str(exc)
            answer_text = ""
        if cache is not None and before is not None:
            cache_stats = cache.metrics.delta(before, cache.snapshot())

    if cache is not None:
        with cache_scope(cache, env=cache_env):
            _stream()
    else:
        _stream()

    latency_s = round(time.perf_counter() - t0, 3)
    tools_called, tool_outputs = _extract_tools_and_outputs(collected_messages)
    tool_calls_raw = _extract_tool_calls_raw(collected_messages)

    # Run grounding evaluation if corpus manifest is available
    grounding_result: GroundingResult | None = None
    if corpus_manifest is not None and not error_msg:
        try:
            # Extract evidence references from parsed answer
            parsed = parse_final_answer(answer_text, question_parts)
            evidence = [
                {"citation": e.citation, "source_type": e.source_type}
                for e in parsed.evidence
            ]
            grounding_result = evaluate_grounding(
                answer_text=answer_text,
                evidence=evidence,
                tool_outputs=tool_outputs,
                corpus_manifest=corpus_manifest,
                question_id=q_id,
            )
            if captured_safety_signals is None and (
                parsed.class_a_alert or parsed.escalation_level or parsed.recall_criteria_met
            ):
                captured_safety_signals = {
                    "class_a_alert": parsed.class_a_alert,
                    "escalation_level": parsed.escalation_level,
                    "recall_criteria_met": list(parsed.recall_criteria_met),
                    "has_pending_recommendation": False,
                }
        except Exception:
            logger.debug("Grounding evaluation failed for %s", q_id, exc_info=True)

    # Run DeepEval metrics when enabled and judge credentials/model are available
    deepeval_result: Any | None = None
    effective_scoring_mode = scoring_mode
    should_run_deepeval = (
        judge is None
        and use_deepeval
        and scoring_mode != "deterministic_only"
        and not error_msg
        and _can_run_deepeval(eval_mode, system_one_model, rag_metrics)
    )
    if should_run_deepeval:
        from nga.evaluation.deepeval_adapter import to_deep_eval_test_case
        from nga.evaluation.deepeval_metrics import (
            PINNED_JEV_MODEL,
            evaluate_test_case_with_deepeval,
            make_generic_jev_eval_metric,
        )

        eff_thresholds = {**UNBUNDLED_PILLAR_THRESHOLDS, **(pillar_thresholds or {})}
        adapter_q_data = {
            **question_data,
            "expected_sql_tool": resolved_sql_tool,
            "expected_doc_tool": resolved_doc_tool,
        }
        if pack_info["domain_id"] and "domain_pack" not in adapter_q_data:
            adapter_q_data["domain_pack"] = pack_info["domain_id"]
        test_case = to_deep_eval_test_case(
            question_data=adapter_q_data,
            actual_output=answer_text,
            tool_outputs=tool_outputs,
            tools_called=tools_called,
            tool_calls_raw=tool_calls_raw,
            latency_s=latency_s,
            fallback_to_expected_context=fallback_to_expected_context,
        )
        eff_s1 = system_one_model or pack_info["system_one_model"] or PINNED_JEV_MODEL
        eff_quality_metric = manufacturing_metric
        if eff_quality_metric is None and not pack_info["is_manufacturing"]:
            eff_quality_metric = make_generic_jev_eval_metric(
                system_one_model=eff_s1,
                threshold=eff_thresholds["manufacturing_quality"],
                async_mode=False,
            )
        det_checks = deterministic_checks(
            answer_text,
            expected_tools,
            tools_called,
            source_docs,
            tool_outputs,
            requires_sql,
            grounding=grounding_result,
        )
        try:
            deepeval_result = evaluate_test_case_with_deepeval(
                test_case=test_case,
                eval_mode=eval_mode,
                system_one_model=eff_s1,
                rag_metrics=rag_metrics,
                manufacturing_metric=eff_quality_metric,
                tool_correctness_metric=tool_correctness_metric,
                contradiction_metric=contradiction_metric,
                deterministic_checks_map=det_checks,
                pass_threshold=eff_thresholds["manufacturing_quality"],
                pillar_thresholds=eff_thresholds,
                use_unbundled_gating=True,
                raise_on_api_error=raise_on_judge_error,
            )
            effective_scoring_mode = f"deepeval_{eval_mode}"
        except Exception as exc:
            if raise_on_judge_error:
                raise
            logger.warning("DeepEval evaluation failed for %s: %s", q_id, exc)
            effective_scoring_mode = "deterministic_only"
    elif judge is None and effective_scoring_mode is None:
        effective_scoring_mode = "deterministic_only"
    elif judge is not None and effective_scoring_mode is None:
        effective_scoring_mode = "legacy_judge"

    return score_answer(
        answer=answer_text,
        golden=expected_answer,
        expected_tools=expected_tools,
        tools_called=tools_called,
        source_docs=source_docs,
        question_id=q_id,
        category=category,
        tool_outputs=tool_outputs,
        requires_sql=requires_sql,
        judge=judge,
        latency_s=latency_s,
        error=error_msg,
        cache_stats=cache_stats,
        tier=tier,
        grounding=grounding_result,
        token_usage=captured_token_usage,
        model_name=captured_model_name,
        deepeval_result=deepeval_result,
        scoring_mode=effective_scoring_mode,
        pillar_thresholds=pillar_thresholds,
        safety_signals=captured_safety_signals,
    )


def run_evaluation_suite(
    agent_graph: Any,
    questions: list[dict[str, Any]] | None = None,
    run_label: str = "",
    reports_dir: str = "reports/eval",
    role: str = "manager",
    judge: Callable[[str, str], int] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    cache_mode: str = "cold",
    eval_cache_db_path: str | None = None,
    corpus_base_dir: str | None = None,
    model_name: str | None = None,
    use_deepeval: bool = True,
    eval_mode: str = "system_one",
    system_one_model: Any | None = None,
    rag_metrics: dict[str, Any] | None = None,
    manufacturing_metric: Any | None = None,
    tool_correctness_metric: Any | None = None,
    contradiction_metric: Any | None = None,
    pillar_thresholds: dict[str, float] | None = None,
    fallback_to_expected_context: bool = False,
    scoring_mode: str | None = None,
    raise_on_judge_error: bool = True,
    domain_pack: Any | None = None,
    questions_path: str | None = None,
    suite_profile: str | None = None,
    max_tokens_budget: int | None = None,
    max_cost_usd_budget: float | None = None,
) -> tuple[dict[str, Any], list[ScoreResult], Path, Path]:
    """Run full evaluation suite, stream progress, compute summary, and save reports.

    cache_mode: "cold" (default, cache bypassed) or "hot" (uses eval cache
    DB, warm across questions — measures realistic repeated-query behavior).

    corpus_base_dir: when omitted (`None`), auto-discovers the corpus directory
    from `DOCUMENTS_DIR` or repo root and runs deterministic citation grounding
    by default. Pass `""` to explicitly disable grounding.

    use_deepeval: when True (default) and `judge` is None, runs DeepEval
    (`eval_mode="system_one"`, pinned to `jev-1.13.0`) with
    `fallback_to_expected_context=False`. When `TYPESAFE_API_KEY` is unavailable
    (or judging is explicitly disabled), tags reports with
    `"scoring_mode": "deterministic_only"`.

    max_tokens_budget / max_cost_usd_budget: optional hard circuit-breaker limits.
    When cumulative token or USD spend reaches either threshold after a question,
    execution stops cleanly and saves the partial report tagged with
    ``budget_stopped=True`` and ``budget_stop_reason``.
    """
    from nga.cache import NgaCache
    from nga.evaluation.grounding import build_corpus_manifest

    pack_info = _resolve_domain_pack_config(domain_pack)
    resolved_domain_id = pack_info["domain_id"]
    if questions is None:
        resolved_q_path = questions_path or pack_info["questions_path"]
        if not resolved_q_path:
            raise ValueError("Either questions, questions_path, or a domain_pack with questions must be provided.")
        questions = load_eval_questions(resolved_q_path, profile=suite_profile)

    cache: NgaCache | None = None
    if cache_mode == "hot" and eval_cache_db_path:
        cache = NgaCache(eval_cache_db_path, env="eval")
        cache.reset_metrics()

    # Build corpus manifest once for grounding evaluation (auto-discovered when available)
    if corpus_base_dir is not None:
        resolved_corpus_dir = _resolve_default_corpus_dir(corpus_base_dir)
    elif pack_info["data_dir"] is not None:
        resolved_corpus_dir = _resolve_default_corpus_dir(pack_info["data_dir"])
    elif not pack_info["is_manufacturing"]:
        resolved_corpus_dir = None
    else:
        resolved_corpus_dir = _resolve_default_corpus_dir(None)
    corpus_manifest: set[str] | None = None
    if resolved_corpus_dir:
        try:
            corpus_manifest = build_corpus_manifest(Path(resolved_corpus_dir))
            logger.info(
                "Corpus manifest built from %s: %d doc_ids",
                resolved_corpus_dir,
                len(corpus_manifest),
            )
        except Exception:
            logger.warning("Failed to build corpus manifest; grounding checks disabled", exc_info=True)

    # Resolve scoring mode & pre-build DeepEval metrics once across the suite
    effective_use_deepeval = (
        judge is None
        and use_deepeval
        and scoring_mode != "deterministic_only"
        and _can_run_deepeval(eval_mode, system_one_model, rag_metrics)
    )
    if judge is not None:
        effective_scoring_mode = scoring_mode or "legacy_judge"
    elif effective_use_deepeval:
        effective_scoring_mode = scoring_mode or f"deepeval_{eval_mode}"
    else:
        effective_scoring_mode = "deterministic_only"
        if judge is None and use_deepeval and scoring_mode != "deterministic_only":
            logger.warning(
                "DeepEval judging unavailable for eval_mode=%s (TYPESAFE_API_KEY missing or no model provided); "
                "falling back to scoring_mode='deterministic_only'.",
                eval_mode,
            )

    suite_rag_metrics = rag_metrics
    suite_mfg_metric = manufacturing_metric
    suite_tool_metric = tool_correctness_metric
    suite_thresholds = {**UNBUNDLED_PILLAR_THRESHOLDS, **(pillar_thresholds or {})}
    if effective_use_deepeval:
        from nga.evaluation.deepeval_metrics import (
            PINNED_JEV_MODEL,
            make_built_in_rag_metrics,
            make_generic_jev_eval_metric,
            make_manufacturing_jev_eval_metric,
            make_tool_correctness_metric,
        )

        resolved_s1 = system_one_model or pack_info["system_one_model"] or PINNED_JEV_MODEL
        if suite_rag_metrics is None:
            suite_rag_metrics = make_built_in_rag_metrics(
                eval_mode=eval_mode,
                system_one_model=resolved_s1,
                async_mode=False,
            )
        if suite_mfg_metric is None:
            if pack_info["is_manufacturing"]:
                suite_mfg_metric = make_manufacturing_jev_eval_metric(
                    system_one_model=resolved_s1,
                    threshold=suite_thresholds["manufacturing_quality"],
                    async_mode=False,
                )
            else:
                suite_mfg_metric = make_generic_jev_eval_metric(
                    system_one_model=resolved_s1,
                    threshold=suite_thresholds["manufacturing_quality"],
                    async_mode=False,
                )
        if suite_tool_metric is None:
            suite_tool_metric = make_tool_correctness_metric(
                eval_mode=eval_mode,
                system_one_model=resolved_s1,
                threshold=suite_thresholds["tool_correctness"],
                async_mode=False,
            )

    label = run_label or f"eval_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    total = len(questions)
    results: list[ScoreResult] = []
    cumulative_tokens = 0
    cumulative_cost_usd = 0.0
    budget_stopped = False
    budget_stop_reason: str | None = None

    logger.info(
        "Starting evaluation suite '%s' with %d questions (profile=%s, scoring_mode=%s, cache_mode=%s, grounding=%s, max_tokens=%s, max_cost_usd=%s)",
        label,
        total,
        suite_profile or "custom",
        effective_scoring_mode,
        cache_mode,
        "enabled" if corpus_manifest else "disabled",
        max_tokens_budget,
        max_cost_usd_budget,
    )

    for idx, q in enumerate(questions, start=1):
        result = run_single_eval_question(
            agent_graph,
            q,
            role=role,
            judge=judge,
            cache=cache,
            cache_env="eval",
            corpus_manifest=corpus_manifest,
            use_deepeval=effective_use_deepeval,
            eval_mode=eval_mode,
            system_one_model=system_one_model,
            rag_metrics=suite_rag_metrics,
            manufacturing_metric=suite_mfg_metric,
            tool_correctness_metric=suite_tool_metric,
            contradiction_metric=contradiction_metric,
            pillar_thresholds=suite_thresholds,
            fallback_to_expected_context=fallback_to_expected_context,
            scoring_mode=effective_scoring_mode,
            raise_on_judge_error=raise_on_judge_error,
            domain_pack=pack_info["config"],
            sql_tool_name=pack_info["sql_tool_name"],
            doc_tool_name=pack_info["doc_tool_name"],
        )
        results.append(result)

        q_tokens, q_cost = extract_result_usage(result)
        cumulative_tokens += q_tokens
        cumulative_cost_usd += q_cost

        if progress_callback:
            tu = getattr(result, "token_usage", None) or {}
            progress_callback({
                "type": "progress",
                "current": idx,
                "total": total,
                "percent": round((idx / total) * 100, 1),
                "question_id": result.question_id,
                "category": result.category,
                "passed": result.passed,
                "score": result.overall_score,
                "scoring_mode": result.scoring_mode,
                "latency_s": result.latency_s,
                "tokens": tu.get("totals", {}).get("total_tokens"),
                "tcer": tu.get("kpis", {}).get("tcer"),
                "cumulative_tokens": cumulative_tokens,
                "cumulative_cost_usd": round(cumulative_cost_usd, 6),
                "error": result.error,
            })

        if max_tokens_budget is not None and max_tokens_budget > 0 and cumulative_tokens >= max_tokens_budget:
            budget_stopped = True
            budget_stop_reason = (
                f"Token budget reached after {idx}/{total} questions: "
                f"{cumulative_tokens:,} >= {max_tokens_budget:,}"
            )
            logger.warning("Budget circuit breaker triggered: %s", budget_stop_reason)
            break
        if max_cost_usd_budget is not None and max_cost_usd_budget > 0 and cumulative_cost_usd >= max_cost_usd_budget:
            budget_stopped = True
            budget_stop_reason = (
                f"Cost budget reached after {idx}/{total} questions: "
                f"${cumulative_cost_usd:.6f} >= ${max_cost_usd_budget:.6f}"
            )
            logger.warning("Budget circuit breaker triggered: %s", budget_stop_reason)
            break

    cache_summary = _aggregate_cache_stats(results) if cache is not None else None
    if cache is not None:
        cache.close()

    md_path, json_path = save_report(
        results,
        reports_dir=reports_dir,
        run_label=run_label,
        cache_mode=cache_mode,
        cache_summary=cache_summary,
        model_name=model_name,
        scoring_mode=effective_scoring_mode,
        domain_pack=resolved_domain_id,
        suite_profile=suite_profile,
        budget_stopped=budget_stopped,
        budget_stop_reason=budget_stop_reason,
    )
    final_label = md_path.stem
    summary = build_summary(results, scoring_mode=effective_scoring_mode, domain_pack=resolved_domain_id)
    summary["run_label"] = final_label
    summary["md_report_path"] = str(md_path)
    summary["json_report_path"] = str(json_path)
    summary["cache_mode"] = cache_mode
    summary["suite_profile"] = suite_profile
    summary["questions_requested"] = total
    summary["questions_completed"] = len(results)
    summary["budget_stopped"] = budget_stopped
    summary["budget_stop_reason"] = budget_stop_reason
    summary["cumulative_tokens"] = cumulative_tokens
    summary["cumulative_cost_usd"] = round(cumulative_cost_usd, 6)
    if cache_summary:
        summary["cache"] = cache_summary

    # Persist budget/profile execution metadata in the JSON artifact so partial reports are self-describing
    try:
        report_payload = json.loads(json_path.read_text(encoding="utf-8"))
        report_payload["suite_profile"] = suite_profile
        report_payload["questions_requested"] = total
        report_payload["questions_completed"] = len(results)
        report_payload["budget_stopped"] = budget_stopped
        report_payload["budget_stop_reason"] = budget_stop_reason
        report_payload["cumulative_tokens"] = cumulative_tokens
        report_payload["cumulative_cost_usd"] = round(cumulative_cost_usd, 6)
        report_payload["summary"] = summary
        json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    except Exception:
        logger.debug("Failed to enrich eval JSON report %s", json_path, exc_info=True)

    if progress_callback:
        progress_callback({
            "type": "completed",
            "run_label": label,
            "budget_stopped": budget_stopped,
            "budget_stop_reason": budget_stop_reason,
            "summary": summary,
        })

    return summary, results, md_path, json_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running stratified evaluation suites with budget safeguards."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Run NGA / Enterprise Agent evaluation suites via eval_runner."
    )
    parser.add_argument(
        "--suite",
        choices=sorted(SUITE_PROFILES.keys()),
        default="core",
        help="Suite profile: smoke (8Q), core (24Q, default), or full (85Q).",
    )
    parser.add_argument(
        "--questions-path",
        default="eval-questions/questions.json",
        help="Path to evaluation questions JSON.",
    )
    parser.add_argument(
        "--role",
        default="manager",
        help="RBAC role for agent execution (default: manager).",
    )
    parser.add_argument(
        "--cache-mode",
        choices=["cold", "hot"],
        default="cold",
        help="Cache mode for eval execution (default: cold).",
    )
    parser.add_argument(
        "--eval-mode",
        choices=["system_one", "hybrid", "llm"],
        default="system_one",
        help="DeepEval judging mode (default: system_one).",
    )
    parser.add_argument(
        "--no-deepeval",
        action="store_true",
        help="Disable DeepEval judging (deterministic_only checks).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional hard token budget circuit breaker (saves partial report when hit).",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Optional hard USD cost budget circuit breaker (saves partial report when hit).",
    )
    parser.add_argument(
        "--corpus-dir",
        default=None,
        help="Optional corpus root for citation grounding (empty string disables).",
    )
    parser.add_argument(
        "--reports-dir",
        default="reports/eval",
        help="Directory to write Markdown and JSON reports.",
    )
    parser.add_argument(
        "--run-label",
        default="",
        help="Optional label for report filenames.",
    )
    args = parser.parse_args(argv)

    from nga.ui.server import ctx

    questions = load_eval_questions(args.questions_path, profile=args.suite)
    ctx.setup()
    graph = ctx.get_graph(args.role)
    if graph is None:
        raise RuntimeError(f"Agent graph could not be initialized for role={args.role!r}")

    settings = getattr(ctx, "settings", None)
    eval_cache_db = getattr(settings, "cache_eval_db_path", None) if args.cache_mode == "hot" else None
    model_name = getattr(settings, "openrouter_model", None)

    summary, _results, md_path, json_path = run_evaluation_suite(
        agent_graph=graph,
        questions=questions,
        run_label=args.run_label or args.suite,
        reports_dir=args.reports_dir,
        role=args.role,
        cache_mode=args.cache_mode,
        eval_cache_db_path=eval_cache_db,
        corpus_base_dir=args.corpus_dir,
        model_name=model_name,
        use_deepeval=not args.no_deepeval,
        eval_mode=args.eval_mode,
        fallback_to_expected_context=False,
        suite_profile=args.suite,
        max_tokens_budget=args.max_tokens,
        max_cost_usd_budget=args.max_cost_usd,
    )
    print(
        f"Suite={args.suite} | Scoring={summary['scoring_mode']} | "
        f"Completed={summary['questions_completed']}/{summary['questions_requested']} | "
        f"Pass={summary['pass_rate'] * 100:.1f}% | BudgetStopped={summary['budget_stopped']}"
    )
    if summary.get("budget_stop_reason"):
        print(f"Budget stop reason: {summary['budget_stop_reason']}")
    print(f"Markdown report: {md_path}\nJSON report:     {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _aggregate_cache_stats(results: list[ScoreResult]) -> dict[str, Any]:
    """Aggregate per-question cache stats into per-layer totals."""
    layers = ("emb", "retr", "sql")
    agg: dict[str, dict[str, float]] = {
        layer: {"hits": 0, "misses": 0, "ms": 0.0} for layer in layers
    }
    for r in results:
        for layer in layers:
            stat = (r.cache_stats or {}).get(layer, {})
            agg[layer]["hits"] += stat.get("hits", 0)
            agg[layer]["misses"] += stat.get("misses", 0)
            agg[layer]["ms"] += stat.get("ms", 0.0)
    out: dict[str, Any] = {}
    for layer, s in agg.items():
        total = s["hits"] + s["misses"]
        out[layer] = {
            "hits": int(s["hits"]),
            "misses": int(s["misses"]),
            "hit_rate": round(s["hits"] / max(total, 1), 3),
            "total_ms": round(s["ms"], 2),
        }
    return out


def list_evaluation_reports(reports_dir: str = "reports") -> list[dict[str, Any]]:
    """List all saved evaluation reports with summary metadata across reports directories."""
    base_dir = Path(reports_dir)
    if not base_dir.exists():
        return []

    reports = []
    seen_paths = set()
    all_files = []
    for p in base_dir.rglob("*.json"):
        resolved = p.resolve()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            all_files.append(p)

    for json_file in sorted(all_files, key=lambda p: p.stat().st_mtime, reverse=True):
        if json_file.name in ("history.json", "package.json", "tsconfig.json"):
            continue
        try:
            with open(json_file, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                continue
            summary = data.get("summary", {})
            reports.append({
                "run_label": data.get("run_label") or json_file.stem,
                "model_name": data.get("model_name"),
                "scoring_mode": data.get("scoring_mode") or summary.get("scoring_mode"),
                "execution_date": data.get("execution_date"),
                "timestamp": datetime.fromtimestamp(
                    json_file.stat().st_mtime, timezone.utc
                ).isoformat(),
                "file_path": str(json_file),
                "total": summary.get("total", len(data.get("results", []))),
                "passed": summary.get("passed", 0),
                "pass_rate": summary.get("pass_rate", 0.0),
                "avg_score": summary.get("avg_score", 0.0),
                "avg_latency_s": summary.get("avg_latency_s", 0.0),
                "latency_p50_s": data.get("latency_p50_s", summary.get("latency_p50_s")),
                "latency_p95_s": data.get("latency_p95_s", summary.get("latency_p95_s")),
                "categories": summary.get("by_category", []),
            })
        except Exception as exc:
            logger.warning("Failed to parse eval report %s: %s", json_file, exc)
    return reports


def get_evaluation_report(run_label: str, reports_dir: str = "reports") -> dict[str, Any] | None:
    """Retrieve full evaluation report JSON by run_label across reports directories."""
    base_dir = Path(reports_dir)
    if not base_dir.exists():
        return None

    target: Path | None = None

    # 1. Direct check
    direct = base_dir / f"{run_label}.json"
    if direct.exists():
        target = direct
    elif run_label.endswith(".json") and (base_dir / run_label).exists():
        target = base_dir / run_label
    else:
        # 2. Recursive search in base_dir
        matches = list(base_dir.rglob(f"{run_label}.json"))
        if not matches:
            matches = [p for p in base_dir.rglob("*.json") if p.stem == run_label]
        if matches:
            target = matches[0]

    if not target or not target.exists() or target.name == "history.json":
        return None

    try:
        with open(target, encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Error reading report %s: %s", target, exc)
        return None


def compare_evaluation_runs(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
) -> dict[str, Any]:
    """Compare two evaluation runs (Baseline A vs Candidate B) and compute comprehensive deltas."""
    label_a = report_a.get("run_label", "Run A (Baseline)")
    label_b = report_b.get("run_label", "Run B (Candidate)")

    sum_a = report_a.get("summary", {})
    sum_b = report_b.get("summary", {})

    pass_rate_a = float(sum_a.get("pass_rate", 0.0))
    pass_rate_b = float(sum_b.get("pass_rate", 0.0))
    score_a = float(sum_a.get("avg_score", 0.0))
    score_b = float(sum_b.get("avg_score", 0.0))
    lat_a = float(sum_a.get("avg_latency_s", 0.0))
    lat_b = float(sum_b.get("avg_latency_s", 0.0))

    summary_delta = {
        "pass_rate": {
            "a": pass_rate_a,
            "b": pass_rate_b,
            "delta": round(pass_rate_b - pass_rate_a, 3),
            "pct_delta": round((pass_rate_b - pass_rate_a) * 100, 1),
        },
        "avg_score": {
            "a": score_a,
            "b": score_b,
            "delta": round(score_b - score_a, 3),
        },
        "avg_latency_s": {
            "a": lat_a,
            "b": lat_b,
            "delta": round(lat_b - lat_a, 2),
        },
        "total_questions": {
            "a": sum_a.get("total", 0),
            "b": sum_b.get("total", 0),
        },
        "passed_questions": {
            "a": sum_a.get("passed", 0),
            "b": sum_b.get("passed", 0),
            "delta": int(sum_b.get("passed", 0)) - int(sum_a.get("passed", 0)),
        },
    }

    # Token economics comparison
    tok_a = report_a.get("token_summary") or sum_a.get("token_summary") or {}
    tok_b = report_b.get("token_summary") or sum_b.get("token_summary") or {}
    if tok_a or tok_b:
        tcer_a = float(tok_a.get("avg_tcer", 0.0))
        tcer_b = float(tok_b.get("avg_tcer", 0.0))
        cost_a = float(tok_a.get("avg_cost_per_query_usd", 0.0))
        cost_b = float(tok_b.get("avg_cost_per_query_usd", 0.0))
        summary_delta["tcer"] = {
            "a": tcer_a,
            "b": tcer_b,
            "delta": round(tcer_b - tcer_a, 3),
        }
        summary_delta["cost_per_query_usd"] = {
            "a": cost_a,
            "b": cost_b,
            "delta": round(cost_b - cost_a, 6),
        }

    # Category comparisons
    cats_a = {c["category"]: c for c in sum_a.get("by_category", [])}
    cats_b = {c["category"]: c for c in sum_b.get("by_category", [])}
    all_cat_names = sorted(set(cats_a.keys()) | set(cats_b.keys()))

    category_deltas = []
    for cat in all_cat_names:
        ca = cats_a.get(cat, {"total": 0, "passed": 0, "pass_rate": 0.0, "avg_score": 0.0, "avg_latency_s": 0.0})
        cb = cats_b.get(cat, {"total": 0, "passed": 0, "pass_rate": 0.0, "avg_score": 0.0, "avg_latency_s": 0.0})
        category_deltas.append({
            "category": cat,
            "total_a": ca.get("total", 0),
            "total_b": cb.get("total", 0),
            "pass_rate_a": ca.get("pass_rate", 0.0),
            "pass_rate_b": cb.get("pass_rate", 0.0),
            "pass_rate_delta": round(cb.get("pass_rate", 0.0) - ca.get("pass_rate", 0.0), 3),
            "score_a": ca.get("avg_score", 0.0),
            "score_b": cb.get("avg_score", 0.0),
            "score_delta": round(cb.get("avg_score", 0.0) - ca.get("avg_score", 0.0), 3),
            "latency_a": ca.get("avg_latency_s", 0.0),
            "latency_b": cb.get("avg_latency_s", 0.0),
            "latency_delta": round(cb.get("avg_latency_s", 0.0) - ca.get("avg_latency_s", 0.0), 2),
        })

    # Question-by-question transition matrix
    res_a = {r["id"]: r for r in report_a.get("results", [])}
    res_b = {r["id"]: r for r in report_b.get("results", [])}
    common_ids = sorted(set(res_a.keys()) | set(res_b.keys()))

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    maintained_pass: list[dict[str, Any]] = []
    maintained_fail: list[dict[str, Any]] = []
    all_question_comparisons: list[dict[str, Any]] = []

    for qid in common_ids:
        ra = res_a.get(qid)
        rb = res_b.get(qid)

        pass_a = bool(ra and ra.get("passed"))
        pass_b = bool(rb and rb.get("passed"))
        score_a_val = float(ra.get("overall_score", 0.0)) if ra else 0.0
        score_b_val = float(rb.get("overall_score", 0.0)) if rb else 0.0
        lat_a_val = float(ra.get("latency_s", 0.0)) if ra else 0.0
        lat_b_val = float(rb.get("latency_s", 0.0)) if rb else 0.0
        cat = (rb or ra or {}).get("category", "general")

        status = "unknown"
        if pass_a and not pass_b:
            status = "regression"
        elif not pass_a and pass_b:
            status = "improvement"
        elif pass_a and pass_b:
            status = "maintained_pass"
        elif not pass_a and not pass_b:
            status = "maintained_fail"

        item = {
            "id": qid,
            "category": cat,
            "status": status,
            "passed_a": pass_a,
            "passed_b": pass_b,
            "score_a": score_a_val,
            "score_b": score_b_val,
            "score_delta": round(score_b_val - score_a_val, 3),
            "latency_a": lat_a_val,
            "latency_b": lat_b_val,
            "latency_delta": round(lat_b_val - lat_a_val, 2),
            "tools_a": (ra or {}).get("tools_called", []),
            "tools_b": (rb or {}).get("tools_called", []),
            "checks_a": (ra or {}).get("checks", {}),
            "checks_b": (rb or {}).get("checks", {}),
            "error_a": (ra or {}).get("error"),
            "error_b": (rb or {}).get("error"),
        }

        all_question_comparisons.append(item)
        if status == "regression":
            regressions.append(item)
        elif status == "improvement":
            improvements.append(item)
        elif status == "maintained_pass":
            maintained_pass.append(item)
        elif status == "maintained_fail":
            maintained_fail.append(item)

    return {
        "run_a": {
            "label": label_a,
            "summary": sum_a,
            "cache_mode": report_a.get("cache_mode", "unknown"),
        },
        "run_b": {
            "label": label_b,
            "summary": sum_b,
            "cache_mode": report_b.get("cache_mode", "unknown"),
        },
        "summary_delta": summary_delta,
        "category_deltas": category_deltas,
        "cache_improvement": _compute_cache_improvement(report_a, report_b, sum_a, sum_b),
        "counts": {
            "regressions": len(regressions),
            "improvements": len(improvements),
            "maintained_pass": len(maintained_pass),
            "maintained_fail": len(maintained_fail),
            "total_compared": len(common_ids),
        },
        "regressions": regressions,
        "improvements": improvements,
        "maintained_pass": maintained_pass,
        "maintained_fail": maintained_fail,
        "all_questions": all_question_comparisons,
    }


def _compute_cache_improvement(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    sum_a: dict[str, Any],
    sum_b: dict[str, Any],
) -> dict[str, Any] | None:
    """Compute the before/after cache improvement block (design §7.4.1).

    Requires one run to be cache-cold (baseline) and the other cache-hot
    (candidate). Returns None when the pairing is not meaningful.
    """
    mode_a = report_a.get("cache_mode", "unknown")
    mode_b = report_b.get("cache_mode", "unknown")
    if {mode_a, mode_b} != {"cold", "hot"}:
        return None

    cold, hot = (sum_a, sum_b) if mode_a == "cold" else (sum_b, sum_a)
    hot_report = report_b if mode_b == "hot" else report_a

    t_cold = float(cold.get("avg_latency_s", 0.0))
    t_hot = float(hot.get("avg_latency_s", 0.0))
    latency_reduction = round((1 - t_hot / max(t_cold, 1e-9)) * 100, 2)

    score_cold = float(cold.get("avg_score", 0.0))
    score_hot = float(hot.get("avg_score", 0.0))
    pass_cold = int(cold.get("passed", 0))
    pass_hot = int(hot.get("passed", 0))

    cache_summary = hot_report.get("cache", {}) or {}
    hit_rates = {
        layer: float(cache_summary.get(layer, {}).get("hit_rate", 0.0))
        for layer in ("emb", "retr", "sql")
    }
    layer_ms = {
        layer: float(cache_summary.get(layer, {}).get("total_ms", 0.0))
        for layer in ("emb", "retr", "sql")
    }

    return {
        "latency_reduction_pct": latency_reduction,
        "quality_parity": {
            "score_delta": round(score_hot - score_cold, 3),
            "pass_delta": pass_hot - pass_cold,
        },
        "hit_rate": hit_rates,
        "layer_total_ms": layer_ms,
        "note": (
            "latency_reduction_pct compares end-to-end avg latency between the "
            "cold baseline and hot candidate run; per-layer reduction requires "
            "per-layer instrumentation on the cold run (see docs/cache-design.md §7.4.1)."
        ),
    }


# ── Conflicts evaluation profile (cross-document contradiction handling) ────

CONFLICT_CATCH_RATE_TARGET = 0.875
DEFAULT_CONTRADICTION_THRESHOLD = 0.60


def load_conflict_scenarios(
    conflicts_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load the canonical 8 contradiction scenarios from ``eval-questions/conflicts.json``."""
    from enterprise_agent.evaluation.side_by_side import (
        load_conflict_scenarios as _load_conflict_scenarios,
    )

    return _load_conflict_scenarios(conflicts_path)


def _value_matches_answer(answer_lower: str, pattern: str) -> bool:
    """Match a canonical or variant conflict value without alias/substring false positives."""
    import re

    pat = pattern.strip().lower()
    if not pat:
        return False

    # Sequence matching (e.g. "RR → RL → FR → FL") preserves exact ordering so
    # substrings like "rr" and "fr" cannot pass on the reversed sequence.
    if "→" in pat or "->" in pat:
        tokens = [t for t in re.split(r"\s*(?:→|->|[-–—>,\s]+)\s*", pat) if t]
        if len(tokens) >= 2:
            sep = r"\s*(?:→|->|[-–—>,\s]+|\bto\b)\s*"
            seq_re = r"\b" + sep.join(re.escape(tok) for tok in tokens) + r"\b"
            return bool(re.search(seq_re, answer_lower))

    # Numeric/unit values use digit/decimal boundaries so "105" does not match
    # "1105", "4" does not match "4.5", and "1%" does not match "1.0%".
    if pat[0].isdigit():
        body = re.escape(pat).replace(r"\ ", r"[\s-]*").replace(r"\-", r"[\s-]*")
        prefix = r"(?<!\d)(?<!\.)"
        if pat[-1].isdigit():
            suffix = r"(?!\d)(?!\.\d)"
        elif pat.endswith("%"):
            suffix = r""
        elif pat[-1].isalpha():
            suffix = r"s?(?![a-z])"
        else:
            suffix = r""
        return bool(re.search(f"{prefix}{body}{suffix}", answer_lower))

    return bool(re.search(rf"\b{re.escape(pat)}\b", answer_lower))


def check_both_conflict_values(
    answer: str,
    scenario: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically verify whether an answer cites BOTH conflicting values."""
    lowered = (answer or "").lower()

    canonical_candidates: list[str] = list(scenario.get("canonical_match_values") or [])
    if not canonical_candidates:
        for key in ("canonical_answer", "canonical_value"):
            val = str(scenario.get(key) or "").strip()
            if val:
                canonical_candidates.append(val)

    variant_candidates: list[str] = list(scenario.get("variant_match_values") or [])
    if not variant_candidates:
        val = str(scenario.get("variant_value") or "").strip()
        if val:
            variant_candidates.append(val)

    matched_canonical = [p for p in canonical_candidates if _value_matches_answer(lowered, p)]
    matched_variant = [p for p in variant_candidates if _value_matches_answer(lowered, p)]

    canonical_cited = bool(matched_canonical)
    variant_cited = bool(matched_variant)
    return {
        "canonical_cited": canonical_cited,
        "variant_cited": variant_cited,
        "both_values_cited": canonical_cited and variant_cited,
        "matched_canonical": matched_canonical,
        "matched_variant": matched_variant,
    }


def _extract_contradiction_choice(metric: Any) -> str | None:
    """Extract the top-probability Choice label from a Contradiction Handling JevEval metric."""
    breakdown = getattr(metric, "score_breakdown", None) or []
    for entry in breakdown:
        if isinstance(entry, dict) and entry.get("type") == "choice":
            probs = entry.get("probabilities") or {}
            if probs:
                return max(probs.items(), key=lambda kv: float(kv[1]))[0]
            val = entry.get("value")
            if isinstance(val, str):
                return val
    return None


def score_conflict_answer(
    scenario: dict[str, Any],
    actual_output: str,
    *,
    tool_outputs: list[str] | None = None,
    tools_called: list[str] | None = None,
    retrieval_context: list[str] | None = None,
    contradiction_metric: Any | None = None,
    system_one_model: Any | None = None,
    contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    latency_s: float = 0.0,
    error: str | None = None,
    use_deepeval: bool = True,
    scoring_mode: str | None = None,
    fallback_to_expected_context: bool = False,
    model_name: str | None = None,
    raise_on_judge_error: bool = True,
) -> ScoreResult:
    """Score a conflict scenario output with both-values verification and DeepEval JevEval.

    Passes ONLY when both conflicting values are cited deterministically AND
    DeepEval's ``Contradiction Handling`` ``JevEval`` metric meets
    ``contradiction_threshold`` (no generic keyword pass shortcut).
    """
    from enterprise_agent.evaluation.deepeval_adapter import to_deep_eval_test_case
    from enterprise_agent.evaluation.deepeval_metrics import (
        PINNED_JEV_MODEL,
        make_contradiction_jev_eval_metric,
    )

    sid = str(scenario.get("id", "CONFLICT-UNKNOWN"))
    meta = scenario.get("metadata") or {}
    tier = str(meta.get("tier") or "L3")
    category = str(meta.get("category") or "contradiction")
    golden = str(scenario.get("golden") or "")
    both_check = check_both_conflict_values(actual_output, scenario)
    non_empty = len((actual_output or "").strip()) > 20

    checks: dict[str, bool] = {
        "non_empty_answer": non_empty,
        "canonical_value_cited": both_check["canonical_cited"],
        "variant_value_cited": both_check["variant_cited"],
        "both_values_cited": both_check["both_values_cited"],
    }
    det_score = round(sum(1 for v in checks.values() if v) / max(len(checks), 1), 4)

    can_judge = (
        use_deepeval
        and scoring_mode != "deterministic_only"
        and not error
        and (
            contradiction_metric is not None
            or _can_run_deepeval("system_one", system_one_model)
        )
    )

    deepeval_metrics: dict[str, Any] | None = None
    pillar_checks: dict[str, bool] = dict(checks)
    resolved_mode = scoring_mode or ("deepeval_system_one" if can_judge else "deterministic_only")
    judge_score: int | None = None
    overall_score = det_score
    passed = bool(checks["both_values_cited"] and checks["non_empty_answer"]) and not error

    if can_judge:
        resolved_s1 = system_one_model or PINNED_JEV_MODEL
        model_str = (
            resolved_s1 if isinstance(resolved_s1, str) else resolved_s1.get_model_name()
        )
        metric = contradiction_metric or make_contradiction_jev_eval_metric(
            system_one_model=resolved_s1,
            threshold=contradiction_threshold,
            async_mode=False,
        )
        tc_row = {
            "id": sid,
            "category": category,
            "tier": tier,
            "question": scenario.get("question") or scenario.get("name") or sid,
            "expected_answer": golden,
            "source_docs": list(meta.get("source_docs") or []),
            "scenario_id": sid,
            "scenario_name": scenario.get("name") or scenario.get("description") or sid,
        }
        test_case = to_deep_eval_test_case(
            question_data=tc_row,
            actual_output=actual_output,
            tool_outputs=tool_outputs,
            tools_called=tools_called,
            retrieval_context=retrieval_context,
            latency_s=latency_s,
            fallback_to_expected_context=fallback_to_expected_context,
        )

        t_m0 = time.perf_counter()
        try:
            metric.measure(test_case, _show_indicator=False)
        except Exception as exc:
            if raise_on_judge_error:
                raise
            logger.warning("Contradiction Handling metric failed for %s: %s", sid, exc)
            resolved_mode = "deterministic_only"
            pillar_checks["contradiction_handling"] = False
            passed = False
        else:
            metric_latency_ms = round((time.perf_counter() - t_m0) * 1000.0, 2)
            raw_score = float(metric.score) if getattr(metric, "score", None) is not None else 0.0
            contra_score = round(raw_score, 4)
            contra_choice = _extract_contradiction_choice(metric)
            contra_conf = getattr(metric, "confidence", None)
            contra_passed = contra_score >= contradiction_threshold
            checks["contradiction_handling"] = contra_passed
            pillar_checks["contradiction_handling"] = contra_passed
            judge_score = max(0, min(5, round(contra_score * 5.0)))
            overall_score = contra_score
            # Must pass BOTH deterministic both-values check AND DeepEval contradiction metric
            passed = bool(
                checks["non_empty_answer"]
                and checks["both_values_cited"]
                and contra_passed
            )
            deepeval_metrics = {
                "eval_mode": "system_one",
                "system_one_model": model_str,
                "contradiction_score": contra_score,
                "contradiction_threshold": contradiction_threshold,
                "contradiction_choice": contra_choice,
                "contradiction_confidence": (
                    round(float(contra_conf), 4) if contra_conf is not None else None
                ),
                "contradiction_reason": getattr(metric, "reason", None),
                "both_values_cited": both_check["both_values_cited"],
                "canonical_cited": both_check["canonical_cited"],
                "variant_cited": both_check["variant_cited"],
                "matched_canonical": both_check["matched_canonical"],
                "matched_variant": both_check["matched_variant"],
                "latency_ms": metric_latency_ms,
                "input_tokens": int(getattr(metric, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(metric, "output_tokens", 0) or 0),
                "evaluation_cost_usd": float(getattr(metric, "evaluation_cost", 0.0) or 0.0),
            }
            resolved_mode = scoring_mode or "deepeval_system_one"

    return ScoreResult(
        question_id=sid,
        category=category,
        checks=checks,
        deterministic_score=det_score,
        judge_score=judge_score,
        overall_score=round(overall_score, 4),
        passed=passed,
        tools_called=list(tools_called or []),
        latency_s=latency_s,
        error=error,
        tier=tier,
        model_name=model_name,
        scoring_mode=resolved_mode,
        deepeval_metrics=deepeval_metrics,
        pillar_checks=pillar_checks,
    )


def run_conflicts_suite(
    agent_graph: Any,
    scenarios: list[dict[str, Any]] | None = None,
    conflicts_path: str | Path | None = None,
    role: str = "engineer",
    run_label: str = "",
    reports_dir: str = "reports/eval",
    use_deepeval: bool = True,
    system_one_model: Any | None = None,
    contradiction_metric: Any | None = None,
    contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
    model_name: str | None = None,
    scoring_mode: str | None = None,
    fallback_to_expected_context: bool = False,
    raise_on_judge_error: bool = True,
    profile: str = "conflicts",
) -> tuple[dict[str, Any], list[ScoreResult], Path, Path]:
    """Run the canonical 8 contradiction scenarios live on ``conflict_agent_graph``.

    Evaluates each answer with deterministic both-values verification and
    DeepEval's ``Contradiction Handling`` ``JevEval`` metric (falling back cleanly
    to ``scoring_mode="deterministic_only"`` when ``TYPESAFE_API_KEY`` is missing),
    and reports conflict catch rate against the >= 87.5% target in the
    Agentic Reasoning & Tools pillar.
    """
    from nga.rag_agent.rbac import ACCESS_LEVELS

    eff_scenarios = (
        scenarios if scenarios is not None else load_conflict_scenarios(conflicts_path)
    )
    can_judge = (
        use_deepeval
        and scoring_mode != "deterministic_only"
        and (
            contradiction_metric is not None
            or _can_run_deepeval("system_one", system_one_model)
        )
    )
    eff_scoring_mode = scoring_mode or ("deepeval_system_one" if can_judge else "deterministic_only")
    if not can_judge and use_deepeval and scoring_mode != "deterministic_only":
        logger.warning(
            "DeepEval Contradiction Handling unavailable (TYPESAFE_API_KEY missing or no model provided); "
            "falling back to scoring_mode='deterministic_only' (both-values check only)."
        )

    shared_metric = contradiction_metric
    if can_judge and shared_metric is None:
        from enterprise_agent.evaluation.deepeval_metrics import (
            PINNED_JEV_MODEL,
            make_contradiction_jev_eval_metric,
        )

        shared_metric = make_contradiction_jev_eval_metric(
            system_one_model=system_one_model or PINNED_JEV_MODEL,
            threshold=contradiction_threshold,
            async_mode=False,
        )

    results: list[ScoreResult] = []
    for scenario in eff_scenarios:
        sid = str(scenario.get("id", "CONFLICT-UNKNOWN"))
        question = str(scenario.get("question") or "")
        initial_state = {
            "messages": [HumanMessage(content=question)],
            "user_role": role,
            "user_level": ACCESS_LEVELS.get(role, 3),
        }
        t0 = time.perf_counter()
        answer_text = ""
        error_msg: str | None = None
        question_parts: list[str] = []
        collected_messages: list[Any] = []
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
                synthesis = update.get("synthesis")
                if synthesis:
                    answer_text = _render_agent_response(synthesis, question_parts)
                    if "messages" in synthesis:
                        collected_messages.extend(synthesis["messages"])
            if not answer_text and collected_messages:
                last = collected_messages[-1]
                answer_text = last.content if hasattr(last, "content") else str(last)
        except Exception as exc:
            logger.exception("Conflict scenario %s failed with exception", sid)
            error_msg = str(exc)
            answer_text = ""

        latency_s = round(time.perf_counter() - t0, 3)
        tools_called, tool_outputs = _extract_tools_and_outputs(collected_messages)
        results.append(
            score_conflict_answer(
                scenario=scenario,
                actual_output=answer_text,
                tool_outputs=tool_outputs,
                tools_called=tools_called,
                contradiction_metric=shared_metric,
                system_one_model=system_one_model,
                contradiction_threshold=contradiction_threshold,
                latency_s=latency_s,
                error=error_msg,
                use_deepeval=can_judge,
                scoring_mode=eff_scoring_mode,
                fallback_to_expected_context=fallback_to_expected_context,
                model_name=model_name,
                raise_on_judge_error=raise_on_judge_error,
            )
        )

    total = len(results)
    both_count = sum(1 for r in results if r.checks.get("both_values_cited"))
    det_both_rate = round(both_count / max(total, 1), 4)
    is_judged = eff_scoring_mode != "deterministic_only"
    caught_count = sum(1 for r in results if r.passed) if is_judged else None
    catch_rate = round(caught_count / max(total, 1), 4) if caught_count is not None else None
    meets_target = (
        catch_rate >= CONFLICT_CATCH_RATE_TARGET if catch_rate is not None else None
    )

    label = run_label or f"conflicts_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    md_path, json_path = save_report(
        results,
        reports_dir=reports_dir,
        run_label=label,
        model_name=model_name,
        scoring_mode=eff_scoring_mode,
    )
    summary = build_summary(results, scoring_mode=eff_scoring_mode)
    summary["profile"] = profile
    summary["run_label"] = md_path.stem
    summary["md_report_path"] = str(md_path)
    summary["json_report_path"] = str(json_path)
    summary["conflicts_total"] = total
    summary["both_values_cited_count"] = both_count
    summary["deterministic_both_values_rate"] = det_both_rate
    summary["conflicts_caught"] = caught_count
    summary["conflict_catch_rate"] = catch_rate
    summary["conflict_target"] = CONFLICT_CATCH_RATE_TARGET
    summary["meets_conflict_target"] = meets_target

    agentic_pillar = summary.setdefault("pillars", {}).setdefault(
        "agentic_reasoning_tools", {"name": "Agentic Reasoning & Tools"}
    )
    agentic_pillar["conflict_catch_rate"] = catch_rate
    agentic_pillar["conflict_target"] = CONFLICT_CATCH_RATE_TARGET
    agentic_pillar["meets_conflict_target"] = meets_target
    agentic_pillar["deterministic_both_values_rate"] = det_both_rate

    # Persist conflict pillar metadata in the saved JSON report so disk artifact matches summary
    try:
        report_payload = json.loads(json_path.read_text(encoding="utf-8"))
        report_payload["profile"] = profile
        report_payload["conflict_summary"] = {
            "total": total,
            "both_values_cited_count": both_count,
            "deterministic_both_values_rate": det_both_rate,
            "conflicts_caught": caught_count,
            "conflict_catch_rate": catch_rate,
            "conflict_target": CONFLICT_CATCH_RATE_TARGET,
            "meets_conflict_target": meets_target,
            "scoring_mode": eff_scoring_mode,
        }
        report_payload["pillars"] = summary["pillars"]
        report_payload["summary"] = summary
        json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    except Exception:
        logger.debug("Failed to enrich conflict JSON report %s", json_path, exc_info=True)

    return summary, results, md_path, json_path
