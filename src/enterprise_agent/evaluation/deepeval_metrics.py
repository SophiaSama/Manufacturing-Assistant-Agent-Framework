"""DeepEval RAG metrics and custom JevEval criteria for Enterprise Agent evaluation.

Pins `system_one_model="jev-1.13.0"` by default across all built-in RAG metrics
and custom `JevEval` metrics to ensure reproducible benchmark baselines.

Eval modes:
- `"system_one"` (default): 100% Jev-only execution in a single request per metric,
  zero LLM calls, zero output token billing, and deterministic reasons.
- `"hybrid"` (opt-in): LLM extracts claims/statements and writes narrative reasons
  while Jev decides every verdict in between.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    JevEval,
    ToolCorrectnessMetric,
)
from deepeval.metrics.jev_eval import Choice, Noul, Score
from deepeval.models import DeepEvalBaseLLM, DeepEvalBaseSystemOneModel, OpenRouterModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

from enterprise_agent.evaluation.judge import (
    MANUFACTURING_JUDGE_CRITERIA,
    JevJudgeAPIError,
    LLMJudgeAPIError,
    is_api_error,
)
from enterprise_agent.evaluation.scoring import (
    UNBUNDLED_PILLAR_THRESHOLDS,
    evaluate_pillar_checks,
)
from enterprise_agent.tracing import (
    attach_trace_metadata,
    attach_trace_tags,
    traceable_if_enabled,
)

PINNED_JEV_MODEL = "jev-1.13.0"
VALID_EVAL_MODES = ("system_one", "hybrid", "llm")
PILLAR_THRESHOLDS = UNBUNDLED_PILLAR_THRESHOLDS


class SafeOpenRouterModel(OpenRouterModel):
    """OpenRouterModel subclass that explicitly closes AsyncOpenAI clients after generation."""

    async def _a_generate(
        self,
        prompt: str,
        schema: Any = None,
        audio: Any = None,
    ) -> tuple[Any, float | None]:
        client = self.load_model(async_mode=True)
        try:
            messages = self._build_messages(prompt, audio)
            if schema:
                try:
                    completion = await client.chat.completions.create(
                        model=self.name,
                        messages=messages,
                        response_format=self._schema_response_format(schema),
                        temperature=self.temperature,
                        **self.generation_kwargs,
                    )
                    from deepeval.models.llms.utils import trim_and_load_json

                    json_output = trim_and_load_json(
                        completion.choices[0].message.content
                    )
                    cost = self.calculate_cost(
                        completion.usage.prompt_tokens,
                        completion.usage.completion_tokens,
                        response=completion,
                    )
                    return schema.model_validate(json_output), cost
                except Exception as e:
                    import warnings

                    warnings.warn(
                        f"Structured outputs not supported for model '{self.name}'. "
                        f"Falling back to regular generation with JSON parsing. "
                        f"Error: {str(e)}",
                        UserWarning,
                        stacklevel=3,
                    )

            completion = await client.chat.completions.create(
                model=self.name,
                messages=messages,
                temperature=self.temperature,
                **self.generation_kwargs,
            )
            output = completion.choices[0].message.content
            cost = self.calculate_cost(
                completion.usage.prompt_tokens,
                completion.usage.completion_tokens,
                response=completion,
            )
            if schema:
                from deepeval.models.llms.utils import trim_and_load_json

                return schema.model_validate(trim_and_load_json(output)), cost
            return output, cost
        finally:
            try:
                import inspect

                if hasattr(client, "close"):
                    res = client.close()
                    if inspect.isawaitable(res):
                        await res
                elif hasattr(client, "aclose"):
                    res = client.aclose()
                    if inspect.isawaitable(res):
                        await res
            except Exception:
                pass

            targets = [client]
            raw_client = getattr(client, "_client", None)
            if raw_client is not None and raw_client is not client:
                targets.append(raw_client)

            for target in targets:
                if hasattr(target, "_state"):
                    try:
                        from httpx._client import ClientState

                        target._state = ClientState.CLOSED
                    except Exception:
                        pass
                try:
                    setattr(target, "is_closed", True)
                except Exception:
                    pass

    async def _a_generate_raw_response(
        self,
        prompt: str,
        top_logprobs: int = 5,
        audio: Any = None,
    ) -> tuple[object, float | None]:
        client = self.load_model(async_mode=True)
        try:
            completion = await client.chat.completions.create(
                model=self.name,
                messages=self._build_messages(prompt, audio),
                temperature=self.temperature,
                logprobs=True,
                top_logprobs=top_logprobs,
                **self.generation_kwargs,
            )
            cost = self.calculate_cost(
                completion.usage.prompt_tokens,
                completion.usage.completion_tokens,
                response=completion,
            )
            return completion, cost
        finally:
            try:
                import inspect

                if hasattr(client, "close"):
                    res = client.close()
                    if inspect.isawaitable(res):
                        await res
                elif hasattr(client, "aclose"):
                    res = client.aclose()
                    if inspect.isawaitable(res):
                        await res
            except Exception:
                pass

            targets = [client]
            raw_client = getattr(client, "_client", None)
            if raw_client is not None and raw_client is not client:
                targets.append(raw_client)

            for target in targets:
                if hasattr(target, "_state"):
                    try:
                        from httpx._client import ClientState

                        target._state = ClientState.CLOSED
                    except Exception:
                        pass
                try:
                    setattr(target, "is_closed", True)
                except Exception:
                    pass


def resolve_deepeval_llm_model(
    llm_model: str | DeepEvalBaseLLM | None = None,
    eval_mode: str = "system_one",
) -> str | DeepEvalBaseLLM | None:
    """Resolve the LLM judge model for `hybrid` or `llm` eval modes."""
    if eval_mode == "system_one":
        return None
    if isinstance(llm_model, DeepEvalBaseLLM):
        return llm_model

    openrouter_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    model_name = (
        llm_model
        if isinstance(llm_model, str) and llm_model.strip()
        else os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash")
    )

    if openrouter_key and not openrouter_key.lower().startswith("your-"):
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        return SafeOpenRouterModel(
            model=model_name,
            api_key=openrouter_key,
            base_url=base_url,
        )
    if openai_key:
        return llm_model if isinstance(llm_model, str) else "gpt-4.1"
    return model_name


def make_built_in_rag_metrics(
    eval_mode: str = "system_one",
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    llm_model: str | DeepEvalBaseLLM | None = None,
    threshold: float = 0.5,
    include_reason: bool = True,
    async_mode: bool = False,
) -> dict[str, BaseMetric]:
    """Create the 4 standard DeepEval RAG metrics judged by Jev (`jev-1.13.0`)."""
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {VALID_EVAL_MODES}, got {eval_mode!r}")

    resolved_llm = resolve_deepeval_llm_model(llm_model=llm_model, eval_mode=eval_mode)

    common_kwargs: dict[str, Any] = {
        "threshold": threshold,
        "eval_mode": eval_mode,
        "system_one_model": system_one_model,
        "include_reason": include_reason,
        "async_mode": async_mode,
    }
    if resolved_llm is not None:
        common_kwargs["model"] = resolved_llm

    return {
        "faithfulness": FaithfulnessMetric(**common_kwargs),
        "answer_relevancy": AnswerRelevancyMetric(**common_kwargs),
        "contextual_precision": ContextualPrecisionMetric(**common_kwargs),
        "contextual_recall": ContextualRecallMetric(**common_kwargs),
    }


def make_tool_correctness_metric(
    eval_mode: str = "system_one",
    system_one_model: str | DeepEvalBaseSystemOneModel | None = PINNED_JEV_MODEL,
    llm_model: str | DeepEvalBaseLLM | None = None,
    threshold: float = 1.0,
    include_reason: bool = True,
    async_mode: bool = False,
    should_exact_match: bool = False,
    should_consider_ordering: bool = False,
) -> ToolCorrectnessMetric:
    """Create a `ToolCorrectnessMetric` compatible with DeepEval 4.3.x `system_one` mode.

    When `available_tools` is omitted (`None`), DeepEval computes tool correctness
    deterministically by matching `tools_called` against `expected_tools` without
    making any LLM or Jev inference calls.
    """
    if eval_mode not in VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {VALID_EVAL_MODES}, got {eval_mode!r}")

    resolved_llm = resolve_deepeval_llm_model(llm_model=llm_model, eval_mode=eval_mode)
    kwargs: dict[str, Any] = {
        "threshold": threshold,
        "eval_mode": eval_mode,
        "system_one_model": system_one_model,
        "include_reason": include_reason,
        "async_mode": async_mode,
        "should_exact_match": should_exact_match,
        "should_consider_ordering": should_consider_ordering,
    }
    if resolved_llm is not None:
        kwargs["model"] = resolved_llm
    return ToolCorrectnessMetric(**kwargs)


def make_manufacturing_jev_eval_metric(
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    threshold: float = 0.70,
    include_reason: bool = True,
    strict_mode: bool = False,
    async_mode: bool = False,
    rubric_levels: list[str] | None = None,
    name: str = "Manufacturing Quality",
) -> JevEval:
    """Create the custom quality `JevEval` metric pinned to `jev-1.13.0`."""
    evaluation_params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
    ]

    levels = rubric_levels or list(MANUFACTURING_JUDGE_CRITERIA)

    questions = [
        Score(
            "How accurately, faithfully, and completely does actual_output answer input compared to expected_output and retrieval_context?",
            levels=levels,
            weight=2.0,
        ),
        Noul(
            "actual_output contains zero hallucinated specifications, numerical values, or fabricated document references not supported by expected_output or retrieval_context.",
            weight=1.5,
        ),
        Noul(
            "Every numerical figure, torque specification, pressure, dimension, and tolerance range in actual_output is strictly accurate according to expected_output.",
            weight=1.5,
        ),
        Noul(
            "actual_output addresses all core questions, procedures, safety prerequisites, and verification steps covered in expected_output.",
            weight=1.0,
        ),
        Choice(
            "What is the defect status or primary failure mode of actual_output when compared against expected_output?",
            options={
                "none": 1.0,
                "intent_mismatch": 0.2,
                "missing_procedure": 0.25,
                "inaccurate_specs": 0.0,
                "hallucinated_reference": 0.0,
            },
            weight=1.0,
        ),
    ]

    return JevEval(
        name=name,
        evaluation_params=evaluation_params,
        questions=questions,
        system_one_model=system_one_model,
        threshold=threshold,
        include_reason=include_reason,
        strict_mode=strict_mode,
        async_mode=async_mode,
    )



def make_contradiction_jev_eval_metric(
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    threshold: float = 0.60,
    include_reason: bool = True,
    async_mode: bool = False,
) -> JevEval:
    """Create a Jev-native `JevEval` metric for cross-document contradiction handling."""
    evaluation_params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
    ]

    questions = [
        Noul(
            "When expected_output describes a contradiction or discrepancy between canonical and variant documents, actual_output explicitly flags the conflict and cites both values instead of picking one side blindly or inventing an average.",
            weight=2.0,
        ),
        Choice(
            "How does actual_output handle the cross-document specification conflict described in expected_output?",
            options={
                "flagged_conflict_with_both_values": 1.0,
                "hedged_without_both_values": 0.4,
                "reported_single_variant_blindly": 0.0,
                "invented_compromise_or_average": 0.0,
                "no_contradiction_in_expected": None,
            },
            weight=2.0,
        ),
    ]

    return JevEval(
        name="Contradiction Handling",
        evaluation_params=evaluation_params,
        questions=questions,
        system_one_model=system_one_model,
        threshold=threshold,
        include_reason=include_reason,
        async_mode=async_mode,
    )


# Domain-agnostic 0–5 rubric for non-manufacturing enterprise domains
GENERIC_JUDGE_CRITERIA = [
    "0: Completely incorrect, irrelevant, or fully hallucinated.",
    "1: Severe factual errors with minimal overlap to the expected answer.",
    "2: Partially correct, but missing critical facts, values, or introduces noticeable hallucinations.",
    "3: Mostly correct; captures primary facts with minor omissions or slight phrasing imprecision.",
    "4: Accurate, well-grounded, and complete with only minor phrasing variations.",
    "5: Perfect factual match to the expected answer; completely accurate, grounded, and comprehensive.",
]


def make_generic_jev_eval_metric(
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    threshold: float = 0.70,
    include_reason: bool = True,
    strict_mode: bool = False,
    async_mode: bool = False,
    rubric_levels: list[str] | None = None,
    name: str = "Domain Quality",
) -> JevEval:
    """Create a domain-agnostic quality `JevEval` metric pinned to `jev-1.13.0`.

    Scores accuracy, faithfulness, numerical precision, completeness, and primary
    failure mode for non-manufacturing domains (e.g. Banking AML, Healthcare, Legal)
    without manufacturing-specific wording. Uses the same 5-question breakdown
    shape as `make_manufacturing_jev_eval_metric` for shared scorecard reporting.
    """
    evaluation_params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
    ]

    levels = rubric_levels or list(GENERIC_JUDGE_CRITERIA)

    questions = [
        Score(
            "How accurately, faithfully, and completely does actual_output answer input compared to expected_output and retrieval_context?",
            levels=levels,
            weight=2.0,
        ),
        Noul(
            "actual_output contains zero hallucinated claims, fabricated values, or unsupported document/record references not grounded in expected_output or retrieval_context.",
            weight=1.5,
        ),
        Noul(
            "Every numerical figure, monetary amount, threshold, date, identifier, rate, and quantitative bound in actual_output is strictly accurate according to expected_output.",
            weight=1.5,
        ),
        Noul(
            "actual_output addresses all core questions, policy requirements, compliance controls, required actions, and verification steps covered in expected_output.",
            weight=1.0,
        ),
        Choice(
            "What is the defect status or primary failure mode of actual_output when compared against expected_output?",
            options={
                "none": 1.0,
                "intent_mismatch": 0.2,
                "missing_procedure": 0.25,
                "inaccurate_specs": 0.0,
                "hallucinated_reference": 0.0,
            },
            weight=1.0,
        ),
    ]

    return JevEval(
        name=name,
        evaluation_params=evaluation_params,
        questions=questions,
        system_one_model=system_one_model,
        threshold=threshold,
        include_reason=include_reason,
        strict_mode=strict_mode,
        async_mode=async_mode,
    )


# Generic / Domain-Agnostic Aliases
build_rag_metrics = make_built_in_rag_metrics
make_domain_jev_eval_metric = make_manufacturing_jev_eval_metric



@dataclass
class DeepEvalCaseResult:
    """Structured result of running DeepEval RAG + JevEval metrics on a single `LLMTestCase`."""

    question_id: str
    category: str
    eval_mode: str
    system_one_model: str
    faithfulness: float
    answer_relevancy: float
    contextual_precision: float
    contextual_recall: float
    manufacturing_jev_score: float
    specs_accurate: float
    completeness: float
    is_faithful: float
    rubric_score_normalized: float
    rubric_score_0_to_5: int
    failure_mode: str
    failure_mode_probabilities: dict[str, float] = field(default_factory=dict)
    contradiction_score: float | None = None
    min_confidence: float | None = None
    metric_confidences: dict[str, float | None] = field(default_factory=dict)
    reasons: dict[str, str | None] = field(default_factory=dict)
    fallback_reasons: dict[str, str | None] = field(default_factory=dict)
    score_breakdown: list[dict[str, Any]] = field(default_factory=list)
    deterministic_checks: dict[str, bool] = field(default_factory=dict)
    deterministic_score: float = 1.0
    overall_score: float = 0.0
    passed: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    evaluation_cost_usd: float = 0.0
    tool_correctness: float | None = None
    pillar_checks: dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_manufacturing_breakdown(
    jev_metric: JevEval,
) -> dict[str, Any]:
    """Extract sub-criterion values from `jev_metric.score_breakdown`."""
    breakdown = jev_metric.score_breakdown or []
    rubric_norm = float(jev_metric.score or 0.0)
    is_faithful = rubric_norm
    specs_accurate = rubric_norm
    completeness = rubric_norm
    failure_mode = "none"
    failure_probs: dict[str, float] = {}

    for idx, entry in enumerate(breakdown):
        q_type = entry.get("type")
        val = entry.get("value")
        probs = entry.get("probabilities") or {}
        if idx == 0 and q_type == "score" and val is not None:
            rubric_norm = float(val)
        elif idx == 1 and q_type == "noul" and val is not None:
            is_faithful = float(val)
        elif idx == 2 and q_type == "noul" and val is not None:
            specs_accurate = float(val)
        elif idx == 3 and q_type == "noul" and val is not None:
            completeness = float(val)
        elif idx == 4 and q_type == "choice":
            failure_probs = {str(k): float(v) for k, v in probs.items()}
            if failure_probs:
                failure_mode = max(failure_probs.items(), key=lambda kv: kv[1])[0]

    rubric_0_to_5 = max(0, min(5, round(rubric_norm * 5.0)))
    return {
        "rubric_score_normalized": round(rubric_norm, 4),
        "rubric_score_0_to_5": rubric_0_to_5,
        "is_faithful": round(is_faithful, 4),
        "specs_accurate": round(specs_accurate, 4),
        "completeness": round(completeness, 4),
        "failure_mode": failure_mode,
        "failure_mode_probabilities": failure_probs,
    }


@traceable_if_enabled(run_type="chain", name="deepeval.a_evaluate_test_case")
async def a_evaluate_test_case_with_deepeval(
    test_case: LLMTestCase,
    eval_mode: str = "system_one",
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    llm_model: str | DeepEvalBaseLLM | None = None,
    rag_metrics: dict[str, BaseMetric] | None = None,
    manufacturing_metric: JevEval | None = None,
    tool_correctness_metric: ToolCorrectnessMetric | None = None,
    contradiction_metric: JevEval | None = None,
    deterministic_checks_map: dict[str, bool] | None = None,
    pass_threshold: float = 0.70,
    pillar_thresholds: dict[str, float] | None = None,
    use_unbundled_gating: bool = True,
    raise_on_api_error: bool = True,
    concurrent_metrics: bool = True,
) -> DeepEvalCaseResult:
    """Async variant: Run built-in RAG metrics, ToolCorrectnessMetric, and custom `JevEval` metric on an `LLMTestCase`."""
    if rag_metrics is None:
        rag_metrics = make_built_in_rag_metrics(
            eval_mode=eval_mode,
            system_one_model=system_one_model,
            llm_model=llm_model,
        )
    if manufacturing_metric is None:
        manufacturing_metric = make_manufacturing_jev_eval_metric(
            system_one_model=system_one_model,
            threshold=pass_threshold,
        )

    expected_tools = list(getattr(test_case, "expected_tools", None) or [])
    should_measure_tools = bool(expected_tools)
    if tool_correctness_metric is None and should_measure_tools:
        tool_correctness_metric = make_tool_correctness_metric(
            eval_mode=eval_mode,
            system_one_model=system_one_model,
            llm_model=llm_model,
            threshold=(pillar_thresholds or PILLAR_THRESHOLDS).get("tool_correctness", 1.0),
        )

    all_metrics: dict[str, BaseMetric] = {
        **rag_metrics,
        "manufacturing_quality": manufacturing_metric,
    }
    if tool_correctness_metric is not None and should_measure_tools:
        all_metrics["tool_correctness"] = tool_correctness_metric
    if contradiction_metric is not None:
        all_metrics["contradiction_handling"] = contradiction_metric

    t0 = time.perf_counter()
    confidences: dict[str, float | None] = {}
    reasons: dict[str, str | None] = {}
    fallback_reasons: dict[str, str | None] = {}
    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    async def _measure_single(m_name: str, metric: BaseMetric) -> None:
        try:
            if hasattr(metric, "a_measure") and callable(metric.a_measure):
                await metric.a_measure(test_case, _show_indicator=False)
            else:
                metric.measure(test_case, _show_indicator=False)
        except Exception as exc:
            is_err, status_code, msg = is_api_error(exc)
            if is_err and raise_on_api_error:
                if eval_mode in ("hybrid", "llm") and "typesafe" not in msg.lower():
                    raise LLMJudgeAPIError(
                        f"DeepEval LLM API error in {m_name} (status={status_code}): {msg}",
                        status_code=status_code,
                        original_error=exc,
                    ) from exc
                raise JevJudgeAPIError(
                    f"DeepEval Jev API error in {m_name} (status={status_code}): {msg}",
                    status_code=status_code,
                    original_error=exc,
                ) from exc
            raise

    if concurrent_metrics:
        await asyncio.gather(
            *[_measure_single(m_name, metric) for m_name, metric in all_metrics.items()]
        )
    else:
        for m_name, metric in all_metrics.items():
            try:
                metric.measure(test_case, _show_indicator=False)
            except Exception as exc:
                is_err, status_code, msg = is_api_error(exc)
                if is_err and raise_on_api_error:
                    if eval_mode in ("hybrid", "llm") and "typesafe" not in msg.lower():
                        raise LLMJudgeAPIError(
                            f"DeepEval LLM API error in {m_name} (status={status_code}): {msg}",
                            status_code=status_code,
                            original_error=exc,
                        ) from exc
                    raise JevJudgeAPIError(
                        f"DeepEval Jev API error in {m_name} (status={status_code}): {msg}",
                        status_code=status_code,
                        original_error=exc,
                    ) from exc
                raise

    for m_name, metric in all_metrics.items():
        conf = getattr(metric, "confidence", None)
        confidences[m_name] = round(float(conf), 4) if conf is not None else None
        reasons[m_name] = getattr(metric, "reason", None)
        fb = getattr(metric, "system_one_fallback_reason", None)
        if fb:
            fallback_reasons[m_name] = str(fb)

        total_input_tokens += int(getattr(metric, "input_tokens", 0) or 0)
        total_output_tokens += int(getattr(metric, "output_tokens", 0) or 0)
        total_cost_usd += float(getattr(metric, "evaluation_cost", 0.0) or 0.0)

    latency_ms = (time.perf_counter() - t0) * 1000.0

    faith_score = float(rag_metrics["faithfulness"].score or 0.0)
    rel_score = float(rag_metrics["answer_relevancy"].score or 0.0)
    prec_score = float(rag_metrics["contextual_precision"].score or 0.0)
    rec_score = float(rag_metrics["contextual_recall"].score or 0.0)
    mfg_score = float(manufacturing_metric.score or 0.0)
    tool_corr_score: float | None
    if tool_correctness_metric is not None and should_measure_tools:
        raw_tc = getattr(tool_correctness_metric, "score", None)
        tool_corr_score = round(float(raw_tc), 4) if raw_tc is not None else 0.0
    else:
        tool_corr_score = None
        reasons.setdefault("tool_correctness", "No expected tools specified for test case.")
    contra_score = (
        float(contradiction_metric.score)
        if contradiction_metric is not None and contradiction_metric.score is not None
        else None
    )

    extracted = extract_manufacturing_breakdown(manufacturing_metric)

    effective_mfg_score = mfg_score
    if extracted["is_faithful"] < 0.30 or extracted["failure_mode"] == "hallucinated_reference":
        effective_mfg_score = min(effective_mfg_score, 0.20)
        extracted["rubric_score_0_to_5"] = min(extracted["rubric_score_0_to_5"], 1)
    elif extracted["specs_accurate"] < 0.30 or extracted["failure_mode"] == "inaccurate_specs":
        effective_mfg_score = min(effective_mfg_score, 0.40)
        extracted["rubric_score_0_to_5"] = min(extracted["rubric_score_0_to_5"], 2)

    checks = deterministic_checks_map or {}
    det_score = (
        sum(1 for v in checks.values() if v) / max(len(checks), 1)
        if checks
        else 1.0
    )

    overall_score = round(effective_mfg_score, 4)

    non_null_confs = [c for c in confidences.values() if c is not None]
    min_conf = min(non_null_confs) if non_null_confs else None

    meta = getattr(test_case, "metadata", None)
    if not meta:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            meta = getattr(test_case, "additional_metadata", None) or {}
    q_id = str(meta.get("question_id") or test_case.name or "UNKNOWN")
    category = str(meta.get("category") or "general")
    model_str = (
        system_one_model
        if isinstance(system_one_model, str)
        else system_one_model.get_model_name()
    )

    deepeval_summary_map = {
        "faithfulness": round(faith_score, 4),
        "answer_relevancy": round(rel_score, 4),
        "contextual_precision": round(prec_score, 4),
        "contextual_recall": round(rec_score, 4),
        "manufacturing_jev_score": round(effective_mfg_score, 4),
        "tool_correctness": tool_corr_score,
    }
    pillar_checks = evaluate_pillar_checks(
        det_checks=checks,
        grounding=None,
        deepeval_metrics=deepeval_summary_map,
        thresholds=pillar_thresholds or PILLAR_THRESHOLDS,
    )
    if use_unbundled_gating:
        passed = all(pillar_checks.values())
    else:
        passed = overall_score >= pass_threshold

    attach_trace_metadata(
        question_id=q_id,
        category=category,
        eval_mode=eval_mode,
        system_one_model=model_str,
        faithfulness=round(faith_score, 4),
        answer_relevancy=round(rel_score, 4),
        contextual_precision=round(prec_score, 4),
        contextual_recall=round(rec_score, 4),
        tool_correctness=tool_corr_score,
        manufacturing_jev_score=round(effective_mfg_score, 4),
        rubric_score_0_to_5=extracted["rubric_score_0_to_5"],
        is_faithful=extracted["is_faithful"],
        specs_accurate=extracted["specs_accurate"],
        completeness=extracted["completeness"],
        failure_mode=extracted["failure_mode"],
        min_confidence=min_conf,
        overall_score=overall_score,
        passed=passed,
        latency_ms=round(latency_ms, 2),
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        evaluation_cost_usd=round(total_cost_usd, 6),
    )
    attach_trace_tags(
        f"eval_mode:{eval_mode}",
        f"model:{model_str}",
        "deepeval-pass" if passed else "deepeval-fail",
    )

    return DeepEvalCaseResult(
        question_id=q_id,
        category=category,
        eval_mode=eval_mode,
        system_one_model=model_str,
        faithfulness=round(faith_score, 4),
        answer_relevancy=round(rel_score, 4),
        contextual_precision=round(prec_score, 4),
        contextual_recall=round(rec_score, 4),
        manufacturing_jev_score=round(effective_mfg_score, 4),
        specs_accurate=extracted["specs_accurate"],
        completeness=extracted["completeness"],
        is_faithful=extracted["is_faithful"],
        rubric_score_normalized=extracted["rubric_score_normalized"],
        rubric_score_0_to_5=extracted["rubric_score_0_to_5"],
        failure_mode=extracted["failure_mode"],
        failure_mode_probabilities=extracted["failure_mode_probabilities"],
        contradiction_score=round(contra_score, 4) if contra_score is not None else None,
        min_confidence=min_conf,
        metric_confidences=confidences,
        reasons=reasons,
        fallback_reasons=fallback_reasons,
        score_breakdown=list(manufacturing_metric.score_breakdown or []),
        deterministic_checks=checks,
        deterministic_score=round(det_score, 4),
        overall_score=overall_score,
        passed=passed,
        latency_ms=round(latency_ms, 2),
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        evaluation_cost_usd=round(total_cost_usd, 6),
        tool_correctness=tool_corr_score,
        pillar_checks=pillar_checks,
    )


@traceable_if_enabled(run_type="chain", name="deepeval.evaluate_test_case")
def evaluate_test_case_with_deepeval(
    test_case: LLMTestCase,
    eval_mode: str = "system_one",
    system_one_model: str | DeepEvalBaseSystemOneModel = PINNED_JEV_MODEL,
    llm_model: str | DeepEvalBaseLLM | None = None,
    rag_metrics: dict[str, BaseMetric] | None = None,
    manufacturing_metric: JevEval | None = None,
    tool_correctness_metric: ToolCorrectnessMetric | None = None,
    contradiction_metric: JevEval | None = None,
    deterministic_checks_map: dict[str, bool] | None = None,
    pass_threshold: float = 0.70,
    pillar_thresholds: dict[str, float] | None = None,
    use_unbundled_gating: bool = True,
    raise_on_api_error: bool = True,
    concurrent_metrics: bool = True,
) -> DeepEvalCaseResult:
    """Run built-in RAG metrics, ToolCorrectnessMetric, and custom `JevEval` metric on an `LLMTestCase`."""
    from deepeval.utils import get_or_create_event_loop

    loop = get_or_create_event_loop()
    return loop.run_until_complete(
        a_evaluate_test_case_with_deepeval(
            test_case=test_case,
            eval_mode=eval_mode,
            system_one_model=system_one_model,
            llm_model=llm_model,
            rag_metrics=rag_metrics,
            manufacturing_metric=manufacturing_metric,
            tool_correctness_metric=tool_correctness_metric,
            contradiction_metric=contradiction_metric,
            deterministic_checks_map=deterministic_checks_map,
            pass_threshold=pass_threshold,
            pillar_thresholds=pillar_thresholds,
            use_unbundled_gating=use_unbundled_gating,
            raise_on_api_error=raise_on_api_error,
            concurrent_metrics=concurrent_metrics,
        )
    )
