"""FastAPI backend server for the NGA Manufacturing Assistant Web Interface."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from enterprise_agent.cache import CachedEmbeddings, make_cache_from_settings
from enterprise_agent.evaluation.ci_tracker import (
    generate_svg_trend_chart,
    get_trend_series,
    load_history,
    record_eval_run,
)
from enterprise_agent.evaluation.multi_model_eval import (
    DEFAULT_ARENA_MODELS,
    MODEL_REGISTRY,
    generate_multi_model_analysis,
)
from enterprise_agent.evaluation.release_gate import evaluate_release_gate
from enterprise_agent.evaluation.stepped_suite import compute_stepped_summary
from enterprise_agent.memory.checkpointer import build_checkpointer
from enterprise_agent.memory.decision_log import (
    get_decision_by_id,
    get_decisions,
    init_decision_log,
    update_decision,
)
from enterprise_agent.models.answer_schema import (
    FinalAnswer,
    parse_final_answer,
    render_final_answer,
)
from enterprise_agent.providers.factory import make_embeddings
from enterprise_agent.tracing import configure_tracing

logger = logging.getLogger("enterprise_agent.ui.server")

ACCESS_LEVELS: dict[str, int] = {
    "operator": 1,
    "technician": 2,
    "engineer": 3,
    "manager": 4,
}


def resolve_domain_pack_path(domain_pack: str | None = None) -> Path:
    """Resolve active domain pack path from argument, DOMAIN_PACK env, or default."""
    pack_val = domain_pack or os.environ.get("DOMAIN_PACK") or "domains/manufacturing/pack.yaml"
    p = Path(pack_val)
    if p.is_file():
        return p
    if (Path("domains") / pack_val / "pack.yaml").is_file():
        return Path("domains") / pack_val / "pack.yaml"
    if pack_val in ("banking", "banking_aml"):
        return Path("domains/banking/pack.yaml")
    return Path("domains/manufacturing/pack.yaml")


def _get_eval_runner() -> Any:
    try:
        from nga.evaluation import eval_runner
        return eval_runner
    except ImportError:
        return None


def list_evaluation_reports(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    runner = _get_eval_runner()
    return runner.list_evaluation_reports(*args, **kwargs) if runner else []


def get_evaluation_report(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
    runner = _get_eval_runner()
    return runner.get_evaluation_report(*args, **kwargs) if runner else None


def compare_evaluation_runs(*args: Any, **kwargs: Any) -> dict[str, Any]:
    runner = _get_eval_runner()
    return runner.compare_evaluation_runs(*args, **kwargs) if runner else {}


def load_eval_questions(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    runner = _get_eval_runner()
    return runner.load_eval_questions(*args, **kwargs) if runner else []


def run_evaluation_suite(*args: Any, **kwargs: Any) -> dict[str, Any]:
    runner = _get_eval_runner()
    return runner.run_evaluation_suite(*args, **kwargs) if runner else {}


def run_baseline_ab_analysis(*args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        from nga.evaluation.baseline_eval import run_baseline_ab_analysis as fn
        return fn(*args, **kwargs)
    except ImportError:
        return {}


def evaluate_graph_quality(*args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        from nga.evaluation.graph_eval import evaluate_graph_quality as fn
        return fn(*args, **kwargs)
    except ImportError:
        return {}




# In-memory circular buffer for UI log streaming
MAX_LOG_RECORDS = 500
_LOG_BUFFER: deque[dict[str, Any]] = deque(maxlen=MAX_LOG_RECORDS)


class UILogHandler(logging.Handler):
    """Logging handler that retains recent formatted logs in memory."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            _LOG_BUFFER.append({
                "id": str(uuid.uuid4()),
                "timestamp": datetime.fromtimestamp(record.created, timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                "level": record.levelname,
                "logger": record.name,
                "message": msg,
            })
        except Exception:
            self.handleError(record)


# Attach UI log handler & shared file handler
LOG_FILE_PATH = Path("data/system.log")
LOG_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
_file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))

_ui_handler = UILogHandler()
_ui_handler.setFormatter(logging.Formatter("%(message)s"))

logging.getLogger("nga").addHandler(_ui_handler)
logging.getLogger("nga").addHandler(_file_handler)
logging.getLogger("nga").setLevel(logging.INFO)



# ── Request / Response Models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., description="User question or statement")
    role: str = Field("operator", description="Active user role (operator, technician, engineer, manager)")
    thread_id: str | None = Field(None, description="Conversation thread ID")


class HILActionRequest(BaseModel):
    action: str = Field(..., description="Action: 'approved' or 'rejected'")
    approver: str | None = Field(None, description="Approver Name/ID (Mandatory for Class A or rejections)")
    reason: str | None = Field(None, description="Justification note or rejection reason")


class EvalRunRequest(BaseModel):
    category: str = Field("all", description="Category or 'all'")
    limit: int | None = Field(None, description="Limit question count")
    smoke_test: bool = Field(False, description="Run quick 6-question smoke test across categories")
    run_label: str | None = Field(None, description="Custom run label")
    role: str = Field("manager", description="Role for evaluation execution")
    cache_mode: str = Field("cold", description="'cold' (default) or 'hot' (eval cache enabled)")
    use_deepeval: bool = Field(True, description="Enable DeepEval judging (defaults to True)")
    eval_mode: Literal["system_one", "hybrid", "llm"] = Field(
        "system_one",
        description="DeepEval scoring mode ('system_one', 'hybrid', or 'llm')",
    )
    enable_grounding: bool = Field(
        True,
        description="Enable deterministic corpus citation grounding checks",
    )
    corpus_base_dir: str | None = Field(
        None,
        description="Optional explicit corpus root directory (auto-discovered when omitted)",
    )
    fallback_to_expected_context: bool = Field(
        False,
        description="Allow fallback to expected_context when retrieval context is empty",
    )


class EvalCompareRequest(BaseModel):
    run_a: str = Field(..., description="Baseline run label")
    run_b: str = Field(..., description="Candidate run label")


class BaselineCompareRequest(BaseModel):
    baseline_run: str = Field(..., description="Baseline run label (e.g. pure vector)")
    candidate_run: str = Field(..., description="Candidate run label (e.g. hybrid GraphRAG)")


class MultiModelEvalRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: list(DEFAULT_ARENA_MODELS))
    questions_limit: int = Field(10, description="Max questions to evaluate")


# ── Backend State & Graph Manager ─────────────────────────────────────────────

class AppContext:
    """Manages loaded embeddings, vector store, graph data, and agent orchestrators per role."""

    def __init__(self) -> None:
        self.settings: Any | None = None
        self.embeddings: Any = None
        self.vector_store: Any | None = None
        self.graph_data: Any = None
        self.checkpointer: Any = None
        self.sql_tool: Any = None
        self.agent_graphs: dict[str, Any] = {}
        self.initialized: bool = False
        self.active_domain_pack: str | None = None
        self.domain_config: Any | None = None

    def setup(self) -> None:
        if self.initialized:
            return

        pack_path = resolve_domain_pack_path()
        self.active_domain_pack = str(pack_path)

        try:
            from nga.config import Settings
            self.settings = Settings.from_env()
        except ImportError:
            self.settings = None

        try:
            from enterprise_agent.config.domain_config import DomainConfig
            if pack_path.exists():
                self.domain_config = DomainConfig.from_yaml_file(pack_path)
        except Exception as exc:
            logger.warning("DomainConfig init warning: %s", exc)

        if self.settings:
            configure_tracing(self.settings)
            init_decision_log(self.settings.app_state_db_path)

            self.cache = make_cache_from_settings(self.settings, env="prod")
            if self.cache is not None:
                logger.info("cache enabled env=prod db=%s", self.settings.cache_db_path)

            try:
                self.embeddings = make_embeddings(self.settings)
                if self.cache is not None:
                    self.embeddings = CachedEmbeddings(
                        self.embeddings, cache=self.cache,
                        model_id=self.settings.embedding_model,
                    )
            except Exception as exc:
                logger.warning("Embeddings init warning: %s", exc)

            self.checkpointer = build_checkpointer(self.settings.app_state_db_path)

        # Non-manufacturing domain graph setup
        if self.domain_config and "manufacturing" not in self.domain_config.domain.id:
            try:
                from enterprise_agent.database.engine import SqliteAdapter
                from enterprise_agent.graph.orchestrator import (
                    build_enterprise_agent_graph,
                )
                from enterprise_agent.providers.factory import make_chat_model
                from enterprise_agent.rag.retrieval import (
                    build_or_open_vector_store,
                    make_generic_retrieval_tool,
                )
                from enterprise_agent.tools.tool_factory import make_generic_sql_tool

                adapter = None
                sql_tool = None
                schema_desc = ""
                if self.domain_config.database and self.domain_config.database.connection_uri:
                    db_path = Path(self.domain_config.database.connection_uri).resolve()
                    adapter = SqliteAdapter(db_path, allowed_tables=self.domain_config.database.allowed_tables)
                    sql_tool = make_generic_sql_tool(
                        adapter,
                        tool_name=self.domain_config.database.tool_name,
                        tool_description=self.domain_config.database.tool_description,
                        cache=getattr(self, "cache", None),
                    )
                    schema_desc = adapter.describe_schema()
                self.sql_tool = sql_tool

                v_store = build_or_open_vector_store(
                    domain_config=self.domain_config,
                    documents_dir=self.domain_config.domain.data_dir,
                    embeddings=self.embeddings,
                )
                self.vector_store = v_store

                chat_model = make_chat_model(self.settings) if self.settings else None

                for role_name in self.domain_config.rbac.roles:
                    access_lvl = self.domain_config.rbac.get_rank(role_name)
                    retrieval_tool = make_generic_retrieval_tool(
                        v_store,
                        user_level=access_lvl,
                        doc_config=self.domain_config.documents,
                        cache=getattr(self, "cache", None),
                    )
                    tools = [t for t in [sql_tool, retrieval_tool] if t is not None]
                    if chat_model is not None:
                        self.agent_graphs[role_name] = build_enterprise_agent_graph(
                            domain_config=self.domain_config,
                            chat_model=chat_model,
                            tools=tools,
                            schema_summary=schema_desc,
                            checkpointer=self.checkpointer,
                            approver=_server_approver,
                            app_state_db_path=self.settings.app_state_db_path if self.settings else None,
                        )
            except Exception as exc:
                logger.warning("Generic domain graph setup warning: %s", exc)
        elif self.settings:
            # Manufacturing domain graph setup (NGA backward compatibility)
            try:
                from nga.ingestion.build_vector_store import open_vector_store
                self.vector_store = open_vector_store(
                    self.settings, embeddings=self.embeddings,
                )
            except Exception as exc:
                logger.warning("Vector store init warning: %s", exc)

            try:
                from nga.ingestion.build_graph import load_graph
                self.graph_data = load_graph(self.settings.graph_store_dir)
            except Exception as exc:
                logger.warning("Graph data init warning: %s", exc)

            try:
                from nga.tools.tool_factory import make_sql_tool
                self.sql_tool = make_sql_tool(self.settings.nga_db_path, cache=getattr(self, "cache", None))
            except Exception as exc:
                logger.warning("SQL tool init warning: %s", exc)

            # Build orchestrator graph for each role
            try:
                from nga.graph.orchestrator import build_orchestrator
                from nga.tools.tool_factory import make_retrieval_tool
                for role_name, access_lvl in ACCESS_LEVELS.items():
                    if self.vector_store is not None and self.embeddings is not None:
                        retrieval_tool = make_retrieval_tool(
                            self.vector_store,
                            graph=self.graph_data,
                            embeddings=self.embeddings,
                            user_level=access_lvl,
                            cache=getattr(self, "cache", None),
                        )
                    else:
                        retrieval_tool = None

                    if retrieval_tool is not None:
                        self.agent_graphs[role_name] = build_orchestrator(
                            self.settings, self.checkpointer, self.sql_tool, retrieval_tool,
                            approver=_server_approver,
                        )
            except Exception as exc:
                logger.warning("Orchestrator graph init warning: %s", exc)

        self.initialized = True
        logger.info("UI backend setup complete. Available roles: %s", list(self.agent_graphs.keys()))

    def get_graph(self, role: str) -> Any:
        pack_path = resolve_domain_pack_path()
        if getattr(self, "active_domain_pack", None) != str(pack_path):
            self.initialized = False
            self.agent_graphs.clear()
        self.setup()
        role_norm = role.lower().strip()
        if role_norm in self.agent_graphs:
            return self.agent_graphs[role_norm]
        default_role = "operator"
        if getattr(self, "domain_config", None):
            default_role = self.domain_config.rbac.default_role
        return self.agent_graphs.get(role_norm, self.agent_graphs.get(default_role))


def _server_approver(recommendation_summary: str, **kwargs) -> tuple[str, str | None]:
    """Non-interactive approver for the UI server.

    A server has no TTY; the interactive input() approver would raise
    EOFError and crash the request. Recommendations are logged to the
    decision log and marked 'pending' for manual review instead of being
    auto-approved (safety-conservative).
    """
    logger.info(
        "HITL recommendation recorded for manual review "
        "(class_a_alert=%s): %s",
        kwargs.get("class_a_alert", False),
        str(recommendation_summary)[:300],
    )
    return "pending", "awaiting manual review (server)"


ctx = AppContext()


# ── FastAPI App Creation ──────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="NGA Manufacturing Assistant Web Interface",
        description="Decision-support interface for Northgate Assembly Plant with RBAC, HIL, Logging, and Evaluations.",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request as StarletteRequest

    class NoCacheStaticMiddleware(BaseHTTPMiddleware):
        """Disable caching for JS/CSS static assets so the browser always fetches the latest version."""

        async def dispatch(self, request: StarletteRequest, call_next):
            response = await call_next(request)
            path = request.url.path
            if path.startswith("/static/") and (path.endswith(".js") or path.endswith(".css")):
                response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
                response.headers["Pragma"] = "no-cache"
            return response

    app.add_middleware(NoCacheStaticMiddleware)

    # ── Domain Bootstrap Endpoint ─────────────────────────────────────────────

    @app.get("/api/domain/bootstrap")
    def get_domain_bootstrap() -> dict[str, Any]:
        """Bootstrap endpoint supplying domain branding, active domain, roles, and DeepEval configuration."""
        pack_path = resolve_domain_pack_path()
        pack_data: dict[str, Any] = {}
        if pack_path.exists():
            try:
                import yaml
                with open(pack_path, encoding="utf-8") as f:
                    pack_data = yaml.safe_load(f) or {}
            except Exception as e:
                logger.warning("Failed to load domain pack %s: %s", pack_path, e)

        domain_meta = pack_data.get("domain", {})
        rbac_data = pack_data.get("rbac", {})
        eval_data = pack_data.get("evaluation", {})
        domain_id = domain_meta.get("id", "manufacturing")

        return {
            "id": domain_id,
            "name": domain_id,
            "display_name": domain_meta.get("name", "Northgate Assembly Plant"),
            "description": domain_meta.get("description", "Automotive manufacturing operations & quality assurance"),
            "version": domain_meta.get("version", "1.0.0"),
            "icon": domain_meta.get("icon", "🏭"),
            "active_framework": "enterprise_agent",
            "eval_engine": "deepeval",
            "system_one_model": "jev-1.13.0",
            "metrics": [
                {"id": "faithfulness", "name": "Faithfulness (RAG)", "target": 0.90},
                {"id": "answer_relevancy", "name": "Answer Relevancy", "target": 0.85},
                {"id": "contextual_recall", "name": "Contextual Recall", "target": 0.80},
                {"id": "domain_quality", "name": "Domain Quality (JevEval)", "target": 0.85},
                {"id": "contradiction_handling", "name": "Contradiction Resolution", "target": 0.80},
            ],
            "roles": rbac_data.get("roles", {}),
            "default_role": rbac_data.get("default_role", "operator"),
            "evaluation": eval_data,
        }


    # ── Role Endpoints ────────────────────────────────────────────────────────


    @app.get("/api/roles")
    def get_roles() -> dict[str, Any]:
        pack_path = resolve_domain_pack_path()
        domain_id = ""
        pack_data: dict[str, Any] = {}
        if pack_path.exists():
            try:
                import yaml
                with open(pack_path, encoding="utf-8") as f:
                    pack_data = yaml.safe_load(f) or {}
                domain_id = pack_data.get("domain", {}).get("id", "")
            except Exception:
                pass

        if not domain_id or "manufacturing" in domain_id:
            role_descriptions = {
                "operator": {
                    "title": "Assembly Line Operator",
                    "level": 1,
                    "description": "Standard Operating Procedures (SOP-OPR-*), assembly steps, and torque specifications.",
                    "allowed_domains": ["operator-sops/"],
                    "can_evaluate_recalls": False,
                    "can_perform_rca": False,
                },
                "technician": {
                    "title": "Maintenance Technician",
                    "level": 2,
                    "description": "Troubleshooting procedures (SOP-TEC-*), machine specifications, calibrations, and work orders.",
                    "allowed_domains": ["operator-sops/", "technician-sops/", "machine-details/", "additional-docs/maintenance-work-orders/"],
                    "can_evaluate_recalls": False,
                    "can_perform_rca": False,
                },
                "engineer": {
                    "title": "Process / Quality Engineer",
                    "level": 3,
                    "description": "Root-cause analysis (8D / FAP-401), non-conformance records, supplier quality, and training records.",
                    "allowed_domains": ["operator-sops/", "technician-sops/", "machine-details/", "failure-analysis/", "additional-docs/supplier-quality/", "additional-docs/training/"],
                    "can_evaluate_recalls": False,
                    "can_perform_rca": True,
                },
                "manager": {
                    "title": "Plant Manager / Quality Director",
                    "level": 4,
                    "description": "Full access: Recall criteria (QCR-501 C1–C5), Stop-Ship authorization, NRSA regulatory compliance, and field actions.",
                    "allowed_domains": ["* (All Documents & Records)"],
                    "can_evaluate_recalls": True,
                    "can_perform_rca": True,
                },
            }
            return {
                "roles": [
                    {
                        "id": k,
                        "name": k.capitalize(),
                        "title": v["title"],
                        "level": v["level"],
                        "description": v["description"],
                        "allowed_domains": v["allowed_domains"],
                        "can_evaluate_recalls": v["can_evaluate_recalls"],
                        "can_perform_rca": v["can_perform_rca"],
                    }
                    for k, v in role_descriptions.items()
                ]
            }

        rbac_data = pack_data.get("rbac", {})
        roles_dict = rbac_data.get("roles", {})
        role_prompts = rbac_data.get("role_prompts", {})

        dynamic_roles = []
        for role_id, rank in roles_dict.items():
            level = int(rank) if isinstance(rank, (int, str)) and str(rank).isdigit() else 1
            prompt_desc = role_prompts.get(role_id, "").strip()
            title = " ".join(word.capitalize() for word in role_id.split("_"))
            dynamic_roles.append({
                "id": role_id,
                "name": title,
                "title": title,
                "level": level,
                "description": prompt_desc or f"Access clearance level {level} for {role_id}.",
                "allowed_domains": [f"level-{level}-records/"],
                "can_evaluate_recalls": level >= 4,
                "can_perform_rca": level >= 3,
            })
        return {"roles": dynamic_roles}

    # ── Status & Health ───────────────────────────────────────────────────────

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        ctx.setup()
        settings = ctx.settings

        # Check DB connection
        db_ok = False
        db_rows_count = 0
        if settings and Path(settings.nga_db_path).exists():
            try:
                con = sqlite3.connect(settings.nga_db_path)
                cur = con.execute("SELECT count(*) FROM sqlite_master WHERE type='table'")
                db_rows_count = cur.fetchone()[0]
                con.close()
                db_ok = True
            except Exception:
                db_ok = False

        # Check vector store
        vector_count = 0
        if ctx.vector_store is not None:
            try:
                col = ctx.vector_store._collection
                vector_count = col.count() if col else 0
            except Exception:
                vector_count = 0

        # Check decisions log
        pending_decisions = 0
        total_decisions = 0
        if settings and Path(settings.app_state_db_path).exists():
            try:
                con = sqlite3.connect(settings.app_state_db_path)
                cur = con.execute("SELECT count(*) FROM decisions_log")
                total_decisions = cur.fetchone()[0]
                cur = con.execute("SELECT count(*) FROM decisions_log WHERE status='pending'")
                pending_decisions = cur.fetchone()[0]
                con.close()
            except Exception:
                pass

        pack_path = resolve_domain_pack_path()
        domain_cfg = None
        if pack_path.exists():
            try:
                from enterprise_agent.config.domain_config import DomainConfig
                domain_cfg = DomainConfig.from_yaml_file(pack_path)
            except Exception:
                domain_cfg = None
        roles_avail = list(domain_cfg.rbac.roles.keys()) if domain_cfg else list(ACCESS_LEVELS.keys())

        return {
            "status": "online",
            "environment": settings.execution_environment if settings else "Unknown",
            "provider": settings.provider if settings else "Unknown",
            "model": settings.openrouter_model if settings and settings.execution_environment == "Cloud" else (settings.ollama_chat_model if settings else ""),
            "database": {
                "path": settings.nga_db_path if settings else "",
                "ok": db_ok,
                "tables_count": db_rows_count,
            },
            "vector_store": {
                "path": settings.vector_store_dir if settings else "",
                "doc_chunks": vector_count,
            },
            "decisions": {
                "total": total_decisions,
                "pending": pending_decisions,
            },
            "roles_available": roles_avail,
        }

    # ── Chat Execution Endpoint ───────────────────────────────────────────────

    @app.post("/api/chat")
    def run_chat(request: ChatRequest) -> dict[str, Any]:
        pack_path = resolve_domain_pack_path()
        domain_cfg = None
        if pack_path.exists():
            try:
                from enterprise_agent.config.domain_config import DomainConfig
                domain_cfg = DomainConfig.from_yaml_file(pack_path)
            except Exception:
                domain_cfg = None

        role = request.role.lower().strip()
        if domain_cfg is not None:
            if role not in domain_cfg.rbac.roles:
                role = domain_cfg.rbac.default_role
            user_level = domain_cfg.rbac.get_rank(role)
        else:
            if role not in ACCESS_LEVELS:
                role = "operator"
            user_level = ACCESS_LEVELS.get(role, 1)

        graph = ctx.get_graph(role)
        if graph is None:
            raise HTTPException(status_code=500, detail="Agent graph could not be initialized")

        thread_id = request.thread_id or str(uuid.uuid4())
        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "user_role": role,
            "user_level": user_level,
            "thread_id": thread_id,
        }

        trace_steps: list[dict[str, Any]] = []
        tool_calls_log: list[dict[str, Any]] = []
        question_parts: list[str] = []
        final_answer_obj: FinalAnswer | None = None
        rendered_answer: str = ""
        pending_rec: str | None = None
        decision_record: dict[str, Any] | None = None
        captured_token_usage: dict[str, Any] | None = None

        logger.info("Chat turn started | Role=%s | Thread=%s | Question: %s", role.upper(), thread_id[:8], request.message[:80])

        try:
            for update in graph.stream(
                initial_state,
                config={"configurable": {"thread_id": thread_id}},
                stream_mode="updates",
            ):
                if not isinstance(update, dict):
                    continue

                for node_name, node_data in update.items():
                    ts = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]

                    if node_name == "prepare":
                        qp = node_data.get("question_parts", [])
                        question_parts = [p for p in qp if isinstance(p, str) and p.strip()]
                        trace_steps.append({
                            "node": "prepare",
                            "timestamp": ts,
                            "summary": f"Identified {len(question_parts)} sub-question part(s)",
                            "details": {"question_parts": question_parts},
                        })

                    elif node_name == "agent":
                        msgs = node_data.get("messages", [])
                        t_calls = []
                        content = ""
                        for m in msgs:
                            if hasattr(m, "tool_calls") and m.tool_calls:
                                for tc in m.tool_calls:
                                    t_name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", "")
                                    t_args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", {})
                                    t_calls.append({"name": t_name, "args": t_args})
                            if hasattr(m, "content") and m.content:
                                content = str(m.content)

                        trace_steps.append({
                            "node": "agent",
                            "timestamp": ts,
                            "summary": f"Agent reasoning: {len(t_calls)} tool call(s) generated" if t_calls else "Agent response synthesized",
                            "details": {"tool_calls": t_calls, "content_snippet": content[:200] if content else ""},
                        })

                    elif node_name == "tools":
                        msgs = node_data.get("messages", [])
                        for m in msgs:
                            t_name = getattr(m, "name", "tool")
                            t_content = m.content if hasattr(m, "content") else str(m)
                            tool_calls_log.append({
                                "tool": t_name,
                                "timestamp": ts,
                                "output": str(t_content),
                            })
                        trace_steps.append({
                            "node": "tools",
                            "timestamp": ts,
                            "summary": f"Executed {len(msgs)} tool action(s)",
                            "details": {"tools_executed": [getattr(m, "name", "tool") for m in msgs]},
                        })

                    elif node_name in ("synthesis", "guard_rejection"):
                        fa_payload = node_data.get("final_answer")
                        if isinstance(fa_payload, dict):
                            try:
                                final_answer_obj = FinalAnswer.model_validate(fa_payload)
                            except Exception:
                                pass

                        if final_answer_obj is None:
                            msgs = node_data.get("messages", [])
                            if msgs:
                                last = msgs[-1]
                                raw = last.content if hasattr(last, "content") else str(last)
                                final_answer_obj = parse_final_answer(str(raw), question_parts)

                        if final_answer_obj:
                            rendered_answer = render_final_answer(final_answer_obj)
                            pending_rec = final_answer_obj.recommendation

                        captured_token_usage = node_data.get("token_usage") or (
                            fa_payload.get("token_telemetry") if isinstance(fa_payload, dict) else None
                        )

                        step_summary = (
                            "Input safety filter blocked query"
                            if node_name == "guard_rejection"
                            else "Synthesized structured final answer with safety checks"
                        )
                        trace_steps.append({
                            "node": node_name,
                            "timestamp": ts,
                            "summary": step_summary,
                            "details": {
                                "class_a_alert": final_answer_obj.class_a_alert if final_answer_obj else False,
                                "escalation_level": final_answer_obj.escalation_level if final_answer_obj else None,
                                "recall_criteria": final_answer_obj.recall_criteria_met if final_answer_obj else [],
                                "token_usage": captured_token_usage,
                                "input_guard": fa_payload.get("input_guard") if isinstance(fa_payload, dict) else None,
                            },
                        })

                    elif node_name == "hitl":
                        rec = node_data.get("pending_recommendation")
                        trace_steps.append({
                            "node": "hitl",
                            "timestamp": ts,
                            "summary": "Human-In-The-Loop safety gate processed",
                            "details": {"recommendation": rec},
                        })

        except Exception as exc:
            logger.exception("Chat processing error: %s", exc)
            raise HTTPException(status_code=500, detail=f"Graph execution failed: {exc}")

        # Fallback if synthesis was not captured
        if final_answer_obj is None:
            final_answer_obj = FinalAnswer(
                direct_answer=rendered_answer or "No response generated by agent.",
                unanswered_questions=question_parts,
            )
            rendered_answer = render_final_answer(final_answer_obj)

        # Check if a new decision was logged for this session
        if pending_rec and ctx.settings:
            recent_decisions = get_decisions(ctx.settings.app_state_db_path, thread_id=thread_id, limit=1)
            if not recent_decisions:
                recent_decisions = get_decisions(ctx.settings.app_state_db_path, limit=1)
            if recent_decisions:
                decision_record = recent_decisions[0]

        logger.info("Chat turn completed | Role=%s | ClassA=%s | Escalation=%s", role.upper(), final_answer_obj.class_a_alert, final_answer_obj.escalation_level)

        return {
            "thread_id": thread_id,
            "role": role,
            "user_level": user_level,
            "rendered_answer": rendered_answer,
            "final_answer": final_answer_obj.model_dump(),
            "trace_steps": trace_steps,
            "tool_calls": tool_calls_log,
            "pending_decision": decision_record,
            "token_usage": captured_token_usage,
        }

    # ── Session & Conversation Thread Endpoints ───────────────────────────────

    @app.post("/api/sessions/new")
    def create_session() -> dict[str, Any]:
        """Create a new independent session thread."""
        new_thread_id = str(uuid.uuid4())
        logger.info("New independent session created: %s", new_thread_id[:8])
        return {
            "thread_id": new_thread_id,
            "short_id": new_thread_id[:8],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/sessions")
    def list_sessions(
        limit: int = Query(30, description="Max session threads to return"),
    ) -> dict[str, Any]:
        """List distinct conversation sessions from checkpoints."""
        ctx.setup()
        if not ctx.settings:
            return {"sessions": [], "count": 0}
        db_path = ctx.settings.app_state_db_path
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        try:
            tbl_check = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'")
            if not tbl_check.fetchone():
                return {"sessions": [], "count": 0}

            cursor = con.execute(
                """
                SELECT thread_id, COUNT(*) AS checkpoint_count, MAX(checkpoint_id) AS latest_checkpoint
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY latest_checkpoint DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()
            sessions = []
            for r in rows:
                tid = r["thread_id"]
                sessions.append({
                    "thread_id": tid,
                    "short_id": tid[:8],
                    "checkpoint_count": r["checkpoint_count"],
                })
            return {"sessions": sessions, "count": len(sessions)}
        finally:
            con.close()

    @app.get("/api/sessions/{thread_id}/history")
    def get_session_history(thread_id: str) -> dict[str, Any]:
        """Retrieve stored message history for a specific session thread."""
        ctx.setup()
        if not ctx.settings or not ctx.checkpointer:
            raise HTTPException(status_code=500, detail="Server not configured")
        try:
            config = {"configurable": {"thread_id": thread_id}}
            cp_tuple = ctx.checkpointer.get_tuple(config)
            if not cp_tuple or not cp_tuple.checkpoint:
                return {"thread_id": thread_id, "messages": [], "count": 0}
            channel_values = cp_tuple.checkpoint.get("channel_values", {})
            raw_msgs = channel_values.get("messages", [])
            serialized = []
            for m in raw_msgs:
                m_type = getattr(m, "type", "unknown")
                content = getattr(m, "content", "")
                if isinstance(content, list):
                    content_text = " ".join(
                        item.get("text", "") if isinstance(item, dict) else str(item)
                        for item in content
                    )
                else:
                    content_text = str(content)
                serialized.append({
                    "type": m_type,
                    "content": content_text,
                })
            return {
                "thread_id": thread_id,
                "short_id": thread_id[:8],
                "messages": serialized,
                "count": len(serialized),
            }
        except Exception as exc:
            logger.warning("Error reading session history for %s: %s", thread_id[:8], exc)
            return {"thread_id": thread_id, "messages": [], "count": 0, "error": str(exc)}

    @app.delete("/api/sessions/{thread_id}")
    def delete_session(thread_id: str) -> dict[str, Any]:
        """Delete checkpoints, writes, and decision records for a session thread."""
        ctx.setup()
        if not ctx.settings:
            raise HTTPException(status_code=500, detail="Server not configured")
        con = sqlite3.connect(ctx.settings.app_state_db_path)
        try:
            # Check table existence before deleting
            tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "checkpoints" in tables:
                con.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            if "writes" in tables:
                con.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
            if "decisions_log" in tables:
                con.execute("DELETE FROM decisions_log WHERE thread_id = ?", (thread_id,))
            con.commit()
            logger.info("Purged session thread data for: %s", thread_id[:8])
            return {"success": True, "thread_id": thread_id}
        finally:
            con.close()

    # ── HIL Decision Endpoints ────────────────────────────────────────────────

    @app.get("/api/decisions")
    def list_decisions(
        status: str | None = Query(None, description="Filter by status: pending, approved, rejected"),
        limit: int = Query(50, description="Max decisions to return"),
    ) -> dict[str, Any]:
        ctx.setup()
        if not ctx.settings:
            return {"decisions": []}
        records = get_decisions(ctx.settings.app_state_db_path, status=status, limit=limit)
        return {"decisions": records, "count": len(records)}

    @app.get("/api/decisions/{decision_id}")
    def get_decision(decision_id: int) -> dict[str, Any]:
        ctx.setup()
        if not ctx.settings:
            raise HTTPException(status_code=500, detail="Server not configured")
        record = get_decision_by_id(ctx.settings.app_state_db_path, decision_id)
        if not record:
            raise HTTPException(status_code=404, detail="Decision record not found")
        return record

    @app.post("/api/decisions/{decision_id}/action")
    def take_decision_action(decision_id: int, request: HILActionRequest) -> dict[str, Any]:
        ctx.setup()
        if not ctx.settings:
            raise HTTPException(status_code=500, detail="Server not configured")

        record = get_decision_by_id(ctx.settings.app_state_db_path, decision_id)
        if not record:
            raise HTTPException(status_code=404, detail="Decision record not found")

        action = request.action.lower().strip()
        if action not in {"approved", "rejected"}:
            raise HTTPException(status_code=400, detail="Action must be 'approved' or 'rejected'")

        is_class_a = bool(record.get("class_a_alert"))
        approver = (request.approver or "").strip()
        reason = (request.reason or "").strip()

        # Enforce justification rules
        if is_class_a and not approver:
            raise HTTPException(
                status_code=400,
                detail="Approver ID/Name is mandatory for Class A Safety-Critical actions.",
            )

        if action == "rejected" and is_class_a and not reason:
            raise HTTPException(
                status_code=400,
                detail="Mandatory justification note is required when rejecting Class A recommendations.",
            )

        approver_note = f"{approver}: {reason}".strip(": ") if approver or reason else None
        update_decision(ctx.settings.app_state_db_path, decision_id, status=action, approver=approver_note)

        logger.info("HIL Decision #%d updated -> %s by %s", decision_id, action.upper(), approver_note or "N/A")
        updated = get_decision_by_id(ctx.settings.app_state_db_path, decision_id)
        return {"success": True, "decision": updated}

    # ── Logs Endpoint ─────────────────────────────────────────────────────────

    @app.get("/api/logs")
    def get_logs(
        limit: int = Query(100, description="Max log lines to return"),
        level: str | None = Query(None, description="Filter log level (INFO, WARNING, ERROR)"),
    ) -> dict[str, Any]:
        records: list[dict[str, Any]] = []

        # 1. Read from shared log file if it exists (includes CLI & script runs)
        if LOG_FILE_PATH.exists():
            try:
                with open(LOG_FILE_PATH, encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                for line in lines[-limit * 2:]:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    parts = [p.strip() for p in line_str.split("|", 3)]
                    if len(parts) == 4:
                        ts, lvl, lgr, msg = parts
                        records.append({
                            "id": str(uuid.uuid4()),
                            "timestamp": ts,
                            "level": lvl.upper(),
                            "logger": lgr,
                            "message": msg,
                        })
                    else:
                        records.append({
                            "id": str(uuid.uuid4()),
                            "timestamp": "",
                            "level": "INFO",
                            "logger": "system",
                            "message": line_str,
                        })
            except Exception as exc:
                logger.warning("Failed to read system.log: %s", exc)

        # 2. If log file had no records, fall back to in-memory _LOG_BUFFER
        if not records:
            records = list(_LOG_BUFFER)

        if level:
            level_upper = level.upper()
            records = [r for r in records if r["level"] == level_upper]

        return {
            "logs": records[-limit:],
            "total_captured": len(records),
        }


    # ── Evaluation Endpoints ──────────────────────────────────────────────────

    @app.get("/api/eval/questions")
    def get_questions(
        category: str | None = Query(None, description="Category filter"),
        limit: int | None = Query(None, description="Limit count"),
    ) -> dict[str, Any]:
        questions = load_eval_questions(category=category, limit=limit)
        all_q = load_eval_questions()
        cats: dict[str, int] = {}
        for q in all_q:
            c = q.get("category", "general")
            cats[c] = cats.get(c, 0) + 1

        return {
            "total_available": len(all_q),
            "categories": [{"category": k, "count": v} for k, v in cats.items()],
            "questions": questions,
        }

    @app.post("/api/eval/run")
    def run_eval(request: EvalRunRequest) -> dict[str, Any]:
        ctx.setup()
        graph = ctx.get_graph(request.role)
        if graph is None:
            raise HTTPException(status_code=500, detail="Agent graph could not be initialized")

        questions = load_eval_questions(
            category=request.category,
            limit=request.limit,
            smoke_test=request.smoke_test,
        )

        if not questions:
            raise HTTPException(status_code=400, detail="No evaluation questions match criteria")

        effective_corpus_dir = (
            "" if not request.enable_grounding else request.corpus_base_dir
        )
        logger.info(
            "Executing eval run: category=%s, count=%d, smoke_test=%s, cache_mode=%s, use_deepeval=%s, eval_mode=%s, grounding=%s",
            request.category,
            len(questions),
            request.smoke_test,
            request.cache_mode,
            request.use_deepeval,
            request.eval_mode,
            request.enable_grounding,
        )
        summary, results, md_path, json_path = run_evaluation_suite(
            agent_graph=graph,
            questions=questions,
            run_label=request.run_label or "",
            role=request.role,
            cache_mode=request.cache_mode,
            eval_cache_db_path=ctx.settings.cache_eval_db_path if request.cache_mode == "hot" else None,
            corpus_base_dir=effective_corpus_dir,
            use_deepeval=request.use_deepeval,
            eval_mode=request.eval_mode,
            fallback_to_expected_context=request.fallback_to_expected_context,
        )

        scoring_mode = summary.get("scoring_mode") or "deterministic_only"
        pillars = summary.get("pillars") or {}
        deepeval_summary = summary.get("deepeval_summary")
        grounding_summary = summary.get("grounding")
        latency_p50_s = summary.get("latency_p50_s")
        latency_p95_s = summary.get("latency_p95_s")

        # Automatically record to history ledger for trend tracking
        try:
            report_data = {
                "run_label": summary.get("run_label"),
                "scoring_mode": scoring_mode,
                "latency_p50_s": latency_p50_s,
                "latency_p95_s": latency_p95_s,
                "deepeval_summary": deepeval_summary,
                "grounding_summary": grounding_summary,
                "pillars": pillars,
                "summary": summary,
                "results": [r.__dict__ if hasattr(r, "__dict__") else r for r in results],
            }
            record_eval_run(report_data)
        except Exception as exc:
            logger.warning("Auto-recording eval run failed: %s", exc)

        return {
            "run_label": summary.get("run_label"),
            "scoring_mode": scoring_mode,
            "deterministic_only_warning": scoring_mode == "deterministic_only",
            "pillars": pillars,
            "deepeval_summary": deepeval_summary,
            "grounding_summary": grounding_summary,
            "latency_p50_s": latency_p50_s,
            "latency_p95_s": latency_p95_s,
            "summary": summary,
            "results_count": len(results),
            "md_report_path": str(md_path),
            "json_report_path": str(json_path),
        }

    @app.get("/api/eval/reports")
    def get_eval_reports() -> dict[str, Any]:
        reports = list_evaluation_reports()
        return {"reports": reports, "count": len(reports)}

    @app.get("/api/eval/reports/{run_label}")
    def get_single_eval_report(run_label: str) -> dict[str, Any]:
        report = get_evaluation_report(run_label)
        if not report:
            raise HTTPException(status_code=404, detail=f"Report '{run_label}' not found")
        return report

    @app.post("/api/eval/compare")
    def compare_evals(request: EvalCompareRequest) -> dict[str, Any]:
        report_a = get_evaluation_report(request.run_a)
        if not report_a:
            raise HTTPException(status_code=404, detail=f"Baseline report '{request.run_a}' not found")

        report_b = get_evaluation_report(request.run_b)
        if not report_b:
            raise HTTPException(status_code=404, detail=f"Candidate report '{request.run_b}' not found")

        comparison = compare_evaluation_runs(report_a, report_b)
        return comparison

    # ── Evaluation History & Trend Visualizations Endpoints ───────────────────

    @app.get("/api/eval/history")
    def get_history(limit: int = Query(50, description="Max runs to return")) -> dict[str, Any]:
        history = load_history()
        return {
            "history": history[-limit:],
            "total_recorded": len(history),
        }

    @app.get("/api/eval/trends")
    def get_trends() -> dict[str, Any]:
        trends = get_trend_series()
        return trends

    @app.get("/api/eval/trends.svg")
    def get_trends_svg() -> Any:
        from fastapi.responses import Response
        svg_content = generate_svg_trend_chart()
        return Response(content=svg_content, media_type="image/svg+xml")

    @app.post("/api/eval/record")
    def record_run(report: dict[str, Any]) -> dict[str, Any]:
        entry = record_eval_run(report)
        return {"success": True, "entry": entry}

    # ── 4 Dashboards REST API Endpoints ────────────────────────────────────────

    @app.get("/api/eval/graph-quality")
    def get_graph_quality(refresh: bool = False) -> dict[str, Any]:
        """Dashboard 1: Four Quantitative Graph Quality Metrics."""
        metrics_file = Path("reports/eval/graph_quality_metrics.json")
        if not metrics_file.exists():
            metrics_file = Path("reports/graph/graph_quality_metrics.json")
        if metrics_file.exists() and not refresh:
            try:
                with open(metrics_file, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass

        graph = ctx.graph_data
        if graph is None and ctx.settings:
            try:
                from nga.ingestion.build_graph import load_graph
                graph = load_graph(ctx.settings.graph_store_dir)
            except Exception:
                graph = None
            ctx.graph_data = graph

        return evaluate_graph_quality(graph)

    @app.get("/api/graph/topology")
    def get_graph_topology(
        user_level: int = Query(4, ge=1, le=4, description="RBAC access level (1-4)"),
        entity_type: str | None = Query(None, description="Optional entity type filter"),
        query: str | None = Query(None, description="Optional search query for ego-network filtering"),
        max_hops: int = Query(2, ge=1, le=4, description="BFS hop radius when query is provided"),
        max_nodes: int = Query(150, ge=10, le=500, description="Max nodes to return"),
    ) -> dict[str, Any]:
        """Interactive Knowledge Graph Topology endpoint for node-link visualization."""
        from nga.ingestion.build_graph import load_graph
        from nga.ingestion.normalize import canonical_id, check_relation

        graph = ctx.graph_data
        if graph is None:
            store_dir = ctx.settings.graph_store_dir if ctx.settings else "data/graph_store"
            graph = load_graph(store_dir)
            ctx.graph_data = graph

        if graph is None or graph.number_of_nodes() == 0:
            return {
                "nodes": [],
                "edges": [],
                "entity_types": [],
                "relation_types": [],
                "total_nodes": 0,
                "total_edges": 0,
            }

        degrees = dict(graph.degree())
        all_types: Counter[str] = Counter()
        for _nid, ndata in graph.nodes(data=True):
            if int(ndata.get("level_rank", 1)) <= user_level:
                all_types[str(ndata.get("type") or "Unknown")] += 1

        # Optional search / ego-network expansion
        candidate_nodes: set[str] = {
            str(nid)
            for nid, ndata in graph.nodes(data=True)
            if int(ndata.get("level_rank", 1)) <= user_level
        }

        if query and query.strip():
            q_lower = query.strip().lower()
            q_slug = canonical_id(q_lower)
            seeds: set[str] = set()
            for nid in candidate_nodes:
                ndata = graph.nodes[nid]
                aliases = [str(a).lower() for a in (ndata.get("aliases") or []) if a]
                haystack = " ".join([nid.lower(), str(ndata.get("name", "")).lower(), *aliases])
                if q_lower in haystack or (q_slug and q_slug in canonical_id(haystack)):
                    seeds.add(nid)
            if seeds:
                visited = set(seeds)
                frontier = list(seeds)
                for _ in range(max_hops):
                    next_f: list[str] = []
                    for cur in frontier:
                        neighbors = (
                            (set(graph.successors(cur)) | set(graph.predecessors(cur)))
                            if graph.is_directed()
                            else set(graph.neighbors(cur))
                        )
                        for nb in neighbors:
                            nb_str = str(nb)
                            if nb_str in candidate_nodes and nb_str not in visited:
                                visited.add(nb_str)
                                next_f.append(nb_str)
                    frontier = next_f
                candidate_nodes = visited
            else:
                candidate_nodes = set()

        if entity_type and entity_type.strip() and entity_type.lower() != "all":
            want_type = entity_type.strip().lower()
            type_matches = {
                nid
                for nid in candidate_nodes
                if str(graph.nodes[nid].get("type", "")).lower() == want_type
            }
            # Include direct 1-hop neighbors so context edges remain visible
            expanded = set(type_matches)
            for nid in type_matches:
                neighbors = (
                    (set(graph.successors(nid)) | set(graph.predecessors(nid)))
                    if graph.is_directed()
                    else set(graph.neighbors(nid))
                )
                for nb in neighbors:
                    if str(nb) in candidate_nodes:
                        expanded.add(str(nb))
            candidate_nodes = expanded

        # Sort by degree descending and cap at max_nodes
        sorted_nodes = sorted(
            candidate_nodes,
            key=lambda n: (degrees.get(n, 0), str(n)),
            reverse=True,
        )[:max_nodes]
        selected_set = set(sorted_nodes)

        nodes_out: list[dict[str, Any]] = []
        for nid in sorted_nodes:
            ndata = graph.nodes[nid]
            nodes_out.append({
                "id": str(nid),
                "name": ndata.get("name") or str(nid),
                "type": ndata.get("type") or "Unknown",
                "description": ndata.get("description") or "",
                "aliases": ndata.get("aliases") or [],
                "level_rank": int(ndata.get("level_rank", 1)),
                "confidence": float(ndata.get("confidence", 1.0)),
                "community": int(ndata.get("community", 0)),
                "degree": int(degrees.get(nid, 0)),
                "sources": (ndata.get("sources") or [])[:5],
            })

        edges_out: list[dict[str, Any]] = []
        rel_counts: Counter[str] = Counter()
        for u, v, edata in graph.edges(data=True):
            u_str, v_str = str(u), str(v)
            if u_str not in selected_set or v_str not in selected_set:
                continue
            if int(edata.get("level_rank", 1)) > user_level:
                continue
            rel = str(edata.get("relation") or "related")
            rel_counts[rel] += 1
            u_type = str(graph.nodes[u].get("type", "")).lower()
            v_type = str(graph.nodes[v].get("type", "")).lower()
            violation = check_relation(rel, u_type, v_type)
            edges_out.append({
                "source": u_str,
                "target": v_str,
                "relation": rel,
                "description": edata.get("description") or "",
                "level_rank": int(edata.get("level_rank", 1)),
                "confidence": float(edata.get("confidence", 1.0)),
                "valid": violation is None,
                "violation": violation,
                "sources": (edata.get("sources") or [])[:3],
            })

        return {
            "nodes": nodes_out,
            "edges": edges_out,
            "entity_types": [{"type": k, "count": v} for k, v in sorted(all_types.items())],
            "relation_types": [{"relation": k, "count": v} for k, v in sorted(rel_counts.items())],
            "total_nodes": graph.number_of_nodes(),
            "total_edges": graph.number_of_edges(),
        }


    @app.get("/api/eval/stepped-suite")
    def get_stepped_suite(run_label: str | None = None) -> dict[str, Any]:
        """Dashboard 2: 4-Tier Stepped Evaluation Suite Breakdown."""
        report = None
        if run_label:
            report = get_evaluation_report(run_label)
        else:
            reports = list_evaluation_reports()
            if reports:
                report = get_evaluation_report(reports[0]["run_label"])

        if report:
            if "stepped_summary" in report and report["stepped_summary"]:
                return report["stepped_summary"]
            return compute_stepped_summary(report.get("results", []))

        # Default fallback: compute stepped suite targets from benchmark questions
        questions = load_eval_questions(limit=10**6)
        return compute_stepped_summary(questions)

    @app.post("/api/eval/compare-baselines")
    def compare_baselines_endpoint(request: BaselineCompareRequest) -> dict[str, Any]:
        """Dashboard 3: Pure Vector vs Hybrid GraphRAG A/B Comparison."""
        report_a = get_evaluation_report(request.baseline_run)
        if not report_a:
            raise HTTPException(status_code=404, detail=f"Baseline report '{request.baseline_run}' not found")

        report_b = get_evaluation_report(request.candidate_run)
        if not report_b:
            raise HTTPException(status_code=404, detail=f"Candidate report '{request.candidate_run}' not found")

        return run_baseline_ab_analysis(
            baseline_report=report_a,
            candidate_report=report_b,
            label=f"ab_{request.baseline_run}_vs_{request.candidate_run}",
        )

    @app.get("/api/eval/release-gate")
    def get_release_gate_status(
        candidate_label: str | None = None,
        baseline_label: str | None = None,
        allow_deterministic_only: bool = False,
    ) -> dict[str, Any]:
        """Dashboard 3: Automated Hard Release Criteria Gate."""
        reports = list_evaluation_reports()
        if not reports:
            return {"status": "NO_RUNS", "message": "No evaluation runs recorded yet."}

        cand_label = candidate_label or reports[0]["run_label"]
        base_label = baseline_label or (reports[1]["run_label"] if len(reports) > 1 else reports[0]["run_label"])

        cand = get_evaluation_report(cand_label)
        base = get_evaluation_report(base_label)
        if not cand or not base:
            raise HTTPException(status_code=404, detail="Requested evaluation reports not found")

        gate_result = evaluate_release_gate(
            base,
            cand,
            allow_deterministic_only=allow_deterministic_only,
        )
        return {
            "status": gate_result.status,
            "passed_checks": gate_result.passed_checks,
            "total_checks": gate_result.total_checks,
            "criteria_results": gate_result.criteria_results,
            "reasons": gate_result.reasons,
            "regressions": gate_result.regressions,
            "rollback_recommended": gate_result.rollback_recommended,
            "allow_deterministic_only": allow_deterministic_only,
            "scoring_mode": cand.get("scoring_mode") or (cand.get("summary") or {}).get("scoring_mode"),
            "candidate": cand_label,
            "baseline": base_label,
        }

    @app.get("/api/eval/models")
    def get_eval_models() -> dict[str, Any]:
        """Dashboard 4: Available evaluation models and pricing metadata."""
        return {"models": MODEL_REGISTRY}

    @app.post("/api/eval/multi-model")
    def get_multi_model_analysis(request: MultiModelEvalRequest) -> dict[str, Any]:
        """Dashboard 4: Multi-Model Evaluation Arena matched strictly by recorded model_name."""
        reports = list_evaluation_reports()
        latest_by_model: dict[str, dict[str, Any]] = {}
        for rep_meta in reports:
            rec_model = rep_meta.get("model_name")
            if not isinstance(rec_model, str) or not rec_model or rec_model in latest_by_model:
                continue
            full_report = get_evaluation_report(rep_meta["run_label"])
            if isinstance(full_report, dict) and full_report.get("model_name") == rec_model:
                latest_by_model[rec_model] = full_report

        runs_by_model: dict[str, dict[str, Any] | None] = {
            mslug: latest_by_model.get(mslug)
            for mslug in request.models
        }
        return generate_multi_model_analysis(runs_by_model, save=False)

    # ── Jev Judge Benchmark & Markdown Reports Endpoints ─────────────────────

    @app.get("/api/eval/judge-benchmark")
    def get_judge_benchmark() -> dict[str, Any]:
        """Return TypeSafe Jev Judge vs Classical LLM benchmark comparison data."""
        json_path = Path("reports/eval/full_suite_judge_comparison.json")
        if not json_path.exists():
            candidates = list(Path("reports/judge").rglob("*full_suite_judge_comparison.json"))
            if candidates:
                json_path = candidates[0]

        md_path = Path("reports/eval/full_suite_judge_comparison.md")
        if not md_path.exists():
            candidates = list(Path("reports/judge").rglob("*full_suite_judge_comparison.md"))
            if candidates:
                md_path = candidates[0]

        data: dict[str, Any] = {}
        if json_path.exists():
            try:
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as exc:
                logger.warning("Failed to load judge benchmark json: %s", exc)

        md_content = ""
        if md_path.exists():
            try:
                with open(md_path, encoding="utf-8") as f:
                    md_content = f.read()
            except Exception as exc:
                logger.warning("Failed to read judge benchmark markdown: %s", exc)

        return {
            "available": bool(data or md_content),
            "summary": data.get("summary", {}),
            "judge_comparison": data.get("judge_comparison", {}),
            "results": data.get("results", []),
            "markdown_content": md_content,
        }

    @app.get("/api/eval/markdown-reports")
    def list_markdown_reports() -> dict[str, Any]:
        """List all available markdown evaluation reports across reports subdirectories."""
        search_dirs = [Path("reports"), Path("reports/eval")]
        seen_paths = set()
        all_md = []
        for sdir in search_dirs:
            if sdir.exists():
                for p in sdir.rglob("*.md"):
                    resolved = p.resolve()
                    if resolved not in seen_paths and "node_modules" not in p.parts:
                        seen_paths.add(resolved)
                        all_md.append(p)

        md_files = []
        for p in sorted(all_md, key=lambda x: x.stat().st_mtime, reverse=True):
            md_files.append({
                "filename": p.name,
                "title": p.stem.replace("_", " ").title(),
                "modified": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
                "size_bytes": p.stat().st_size,
            })
        return {"reports": md_files}

    @app.get("/api/eval/markdown-reports/{filename}")
    def get_markdown_report(filename: str) -> dict[str, Any]:
        """Retrieve content of a specific markdown evaluation report."""
        clean_name = Path(filename).name
        target = Path("reports/eval") / clean_name
        if not target.exists():
            candidates = list(Path("reports").rglob(clean_name))
            if candidates:
                target = candidates[0]

        if not target.exists() or not clean_name.endswith(".md"):
            raise HTTPException(status_code=404, detail="Markdown report not found")

        with open(target, encoding="utf-8") as f:
            content = f.read()
        return {
            "filename": clean_name,
            "content": content,
        }

    # ── Static Frontend Files ─────────────────────────────────────────────────

    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    def serve_root():
        index_file = static_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse({"message": "NGA Manufacturing Assistant API running. Frontend static assets loading."})

    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    return app


app = create_app()
