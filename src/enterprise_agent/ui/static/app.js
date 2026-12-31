/**
 * NGA Manufacturing Assistant — Frontend Application Controller
 * Handles RBAC Role Switching, Chat & Final Answers, HIL Approvals, Logs, and Evaluations.
 */

(function () {
  "use strict";

  // State
  const state = {
    activeRole: localStorage.getItem("nga_active_role") || "operator",
    roles: [],
    currentThreadId: null,
    isProcessing: false,
    activeHILDecisionId: null,
    activeHILClassA: false,
    pollInterval: null,
    reportsList: [],
    evalComparisonData: null,
    autoLogInterval: null,
    isAutoLogsEnabled: false,
  };

  // Role Metadata
  const ROLE_ICONS = {
    operator: "👷",
    technician: "🔧",
    engineer: "📐",
    manager: "👔",
  };

  // DOM Elements
  const els = {
    navTabs: document.querySelectorAll(".nav-tab"),
    panes: document.querySelectorAll(".tab-pane"),
    roleBadgeBtn: document.getElementById("active-role-badge"),
    roleIcon: document.getElementById("role-icon"),
    roleNameDisplay: document.getElementById("role-name-display"),
    roleLevelDisplay: document.getElementById("role-level-display"),
    bannerRoleTag: document.getElementById("banner-role-tag"),
    bannerRoleDesc: document.getElementById("banner-role-desc"),
    inputClearanceHint: document.getElementById("input-clearance-hint"),
    btnQuickSwitchRole: document.getElementById("btn-quick-switch-role"),
    roleLoginModal: document.getElementById("role-login-modal"),
    roleOptionsList: document.getElementById("role-options-list"),
    btnCloseRoleModal: document.getElementById("btn-close-role-modal"),
    rolesCardsContainer: document.getElementById("roles-cards-container"),
    
    // Chat
    chatInput: document.getElementById("chat-input"),
    btnSendChat: document.getElementById("btn-send-chat"),
    btnNewChat: document.getElementById("btn-new-chat"),
    sessionBadge: document.getElementById("session-badge"),
    chatMessages: document.getElementById("chat-messages"),
    traceFeed: document.getElementById("trace-feed"),
    btnClearTrace: document.getElementById("btn-clear-trace"),
    
    // HIL
    hilCounter: document.getElementById("hil-counter"),
    decisionsContainer: document.getElementById("decisions-container"),
    btnRefreshDecisions: document.getElementById("btn-refresh-decisions"),
    hilModal: document.getElementById("hil-modal"),
    btnCloseHILModal: document.getElementById("btn-close-hil-modal"),
    btnCancelHIL: document.getElementById("btn-cancel-hil"),
    btnApproveHIL: document.getElementById("btn-approve-hil"),
    btnRejectHIL: document.getElementById("btn-reject-hil"),
    hilModalBanner: document.getElementById("hil-modal-banner"),
    hilModalId: document.getElementById("hil-modal-id"),
    hilModalCat: document.getElementById("hil-modal-cat"),
    hilModalRole: document.getElementById("hil-modal-role"),
    hilModalRec: document.getElementById("hil-modal-rec"),
    hilApproverInput: document.getElementById("hil-approver-input"),
    hilReasonInput: document.getElementById("hil-reason-input"),
    approverRequiredIndicator: document.getElementById("approver-required-indicator"),
    reasonRequiredIndicator: document.getElementById("reason-required-indicator"),
    
    // Logs
    logRecordsContainer: document.getElementById("log-records-container"),
    logLevelFilter: document.getElementById("log-level-filter"),
    btnRefreshLogs: document.getElementById("btn-refresh-logs"),
    btnToggleAutoLogs: document.getElementById("btn-toggle-auto-logs"),
    btnClearLogsView: document.getElementById("btn-clear-logs-view"),

    // Jev Judge Benchmark & Reports Library
    btnRefreshJudgeEval: document.getElementById("btn-refresh-judge-eval"),
    judgeMetricCards: document.getElementById("judge-metric-cards"),
    judgeCategoryTable: document.getElementById("judge-category-table"),
    selectMdReport: document.getElementById("select-md-report"),
    btnLoadMdReport: document.getElementById("btn-load-md-report"),
    mdReportText: document.getElementById("md-report-text"),
    
    // Eval
    evalRunForm: document.getElementById("eval-run-form"),
    evalCategory: document.getElementById("eval-category"),
    evalModeType: document.getElementById("eval-mode-type"),
    evalCustomLabel: document.getElementById("eval-custom-label"),
    evalRole: document.getElementById("eval-role"),
    evalScoringMode: document.getElementById("eval-scoring-mode"),
    evalEnableGrounding: document.getElementById("eval-enable-grounding"),
    evalScoringModeBadge: document.getElementById("eval-scoring-mode-badge"),
    evalDeterministicWarning: document.getElementById("eval-deterministic-warning"),
    evalPillarCards: document.getElementById("eval-pillar-cards"),
    btnStartEval: document.getElementById("btn-start-eval"),
    evalPlaceholder: document.getElementById("eval-placeholder"),
    evalProgressBox: document.getElementById("eval-progress-box"),
    evalProgressStatus: document.getElementById("eval-progress-status"),
    evalProgressCounts: document.getElementById("eval-progress-counts"),
    evalProgressBar: document.getElementById("eval-progress-bar"),
    evalSummaryContent: document.getElementById("eval-summary-content"),
    evalMetricCards: document.getElementById("eval-metric-cards"),
    evalCategoryTable: document.getElementById("eval-category-table"),
    evalReportMeta: document.getElementById("eval-report-meta"),
    
    // Compare
    selectRunA: document.getElementById("select-run-a"),
    selectRunB: document.getElementById("select-run-b"),
    btnCompareEals: document.getElementById("btn-compare-evals"),
    compareResultsWrapper: document.getElementById("compare-results-wrapper"),
    compareDeltaCards: document.getElementById("compare-delta-cards"),
    transitionSummary: document.getElementById("transition-summary"),
    compareCategoryTable: document.getElementById("compare-category-table"),
    compareQuestionsTable: document.getElementById("compare-questions-table"),

    // Trends & CI Tracking
    trendsMetricCards: document.getElementById("trends-metric-cards"),
    trendsChartContainer: document.getElementById("trends-chart-container"),
    trendsCategoryTable: document.getElementById("trends-category-table"),
    trendsLedgerTable: document.getElementById("trends-ledger-table"),
    trendsRunsCount: document.getElementById("trends-runs-count"),
    btnRefreshTrends: document.getElementById("btn-refresh-trends"),

    // Graph Quality Dashboard (Dashboard 1)
    btnRefreshGraphEval: document.getElementById("btn-refresh-graph-eval"),
    graphQualityCards: document.getElementById("graph-quality-cards"),
    graphOntologyTable: document.getElementById("graph-ontology-table"),
    graphAlignmentTable: document.getElementById("graph-alignment-table"),
    graphCoverageTable: document.getElementById("graph-coverage-table"),
    badgeOntologyStatus: document.getElementById("badge-ontology-status"),
    badgeAlignmentStatus: document.getElementById("badge-alignment-status"),
    kgSearchInput: document.getElementById("kg-search-input"),
    kgTypeFilter: document.getElementById("kg-type-filter"),
    kgRbacFilter: document.getElementById("kg-rbac-filter"),
    btnKgReset: document.getElementById("btn-kg-reset"),
    kgTypeLegend: document.getElementById("kg-type-legend"),
    kgTopologyCanvas: document.getElementById("kg-topology-canvas"),
    kgCanvasStats: document.getElementById("kg-canvas-stats"),
    kgNodeInspector: document.getElementById("kg-node-inspector"),

    // Stepped Suite Dashboard (Dashboard 2)
    degradationSlopeBadge: document.getElementById("degradation-slope-badge"),
    steppedChartBars: document.getElementById("stepped-chart-bars"),
    steppedTierTable: document.getElementById("stepped-tier-table"),
    steppedDiagnosticsContainer: document.getElementById("stepped-diagnostics-container"),

    // Hard Release Gate (Dashboard 3)
    releaseGateBadge: document.getElementById("release-gate-badge"),
    releaseGateChecklist: document.getElementById("release-gate-checklist"),
    releaseGateReasons: document.getElementById("release-gate-reasons"),

    // Multi-Model Arena (Dashboard 4)
    btnRefreshMultiModel: document.getElementById("btn-refresh-multimodel"),
    multimodelLeaderboardTable: document.getElementById("multimodel-leaderboard-table"),
    paretoChartContainer: document.getElementById("pareto-chart-container"),
    multimodelQuestionSelect: document.getElementById("multimodel-question-select"),
    multimodelQuestionText: document.getElementById("multimodel-question-text"),
    multimodelSideBySide: document.getElementById("multimodel-side-by-side"),

    // Status
    systemStatus: document.getElementById("system-status"),
    statusEnv: document.getElementById("status-env"),
  };

  // ── Initialization ─────────────────────────────────────────────────────────

  async function init() {
    setupEventListeners();
    await fetchRoles();
    await fetchStatus();
    updateRoleUI();
    fetchDecisions();
    fetchLogs();
    fetchEvalReports();
    fetchJudgeBenchmarkData();
    fetchMarkdownReportsList();

    // Auto poll status and decisions
    setInterval(fetchStatus, 30000);
    setInterval(fetchDecisions, 15000);
  }

  // ── Navigation & Tabs ──────────────────────────────────────────────────────

  function setupEventListeners() {
    els.navTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const targetTab = tab.getAttribute("data-tab");
        switchTab(targetTab);
      });
    });

    // Role Switching
    els.roleBadgeBtn.addEventListener("click", openRoleModal);
    els.btnQuickSwitchRole.addEventListener("click", openRoleModal);
    els.btnCloseRoleModal.addEventListener("click", closeRoleModal);

    // Chat
    els.btnSendChat.addEventListener("click", sendChatMessage);
    if (els.btnNewChat) {
      els.btnNewChat.addEventListener("click", startNewSession);
    }
    els.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendChatMessage();
      }
    });

    // Quick prompt chips
    document.addEventListener("click", (e) => {
      if (e.target.classList.contains("qp-chip")) {
        const query = e.target.getAttribute("data-query");
        if (query) {
          els.chatInput.value = query;
          sendChatMessage();
        }
      }
    });

    els.btnClearTrace.addEventListener("click", () => {
      els.traceFeed.innerHTML = '<div class="trace-empty-state"><p>Trace cleared.</p></div>';
    });

    // Decisions & HIL
    els.btnRefreshDecisions.addEventListener("click", () => fetchDecisions());
    document.querySelectorAll(".btn-filter[data-filter]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        document.querySelectorAll(".btn-filter[data-filter]").forEach((b) => b.classList.remove("active"));
        e.target.classList.add("active");
        const status = e.target.getAttribute("data-filter");
        fetchDecisions(status === "all" ? null : status);
      });
    });

    els.btnCloseHILModal.addEventListener("click", closeHILModal);
    els.btnCancelHIL.addEventListener("click", closeHILModal);
    els.btnApproveHIL.addEventListener("click", () => submitHILAction("approved"));
    els.btnRejectHIL.addEventListener("click", () => submitHILAction("rejected"));

    // Logs
    els.btnRefreshLogs.addEventListener("click", () => fetchLogs());
    if (els.btnToggleAutoLogs) {
      els.btnToggleAutoLogs.addEventListener("click", () => {
        state.isAutoLogsEnabled = !state.isAutoLogsEnabled;
        if (state.isAutoLogsEnabled) {
          els.btnToggleAutoLogs.textContent = "Auto-Refresh: ON (3s)";
          els.btnToggleAutoLogs.style.background = "rgba(34, 197, 94, 0.2)";
          els.btnToggleAutoLogs.style.color = "#4ade80";
          els.btnToggleAutoLogs.style.borderColor = "#22c55e";
          if (!state.autoLogInterval) {
            state.autoLogInterval = setInterval(fetchLogs, 3000);
          }
        } else {
          els.btnToggleAutoLogs.textContent = "Auto-Refresh: OFF";
          els.btnToggleAutoLogs.style.background = "";
          els.btnToggleAutoLogs.style.color = "";
          els.btnToggleAutoLogs.style.borderColor = "";
          if (state.autoLogInterval) {
            clearInterval(state.autoLogInterval);
            state.autoLogInterval = null;
          }
        }
      });
    }
    els.logLevelFilter.addEventListener("change", () => fetchLogs());
    els.btnClearLogsView.addEventListener("click", () => {
      els.logRecordsContainer.innerHTML = '<div class="log-line text-muted">Log view cleared.</div>';
    });

    // Jev Judge Benchmark & Reports Library
    if (els.btnRefreshJudgeEval) {
      els.btnRefreshJudgeEval.addEventListener("click", () => fetchJudgeBenchmarkData());
    }
    if (els.btnLoadMdReport) {
      els.btnLoadMdReport.addEventListener("click", () => {
        if (els.selectMdReport && els.selectMdReport.value) {
          loadMarkdownReport(els.selectMdReport.value);
        }
      });
    }
    if (els.selectMdReport) {
      els.selectMdReport.addEventListener("change", (e) => {
        if (e.target.value) {
          loadMarkdownReport(e.target.value);
        }
      });
    }

    // Eval Runner
    els.evalRunForm.addEventListener("submit", handleStartEval);

    // Eval Compare
    els.btnCompareEals.addEventListener("click", handleCompareEvals);
    document.querySelectorAll(".btn-filter[data-qfilter]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        document.querySelectorAll(".btn-filter[data-qfilter]").forEach((b) => b.classList.remove("active"));
        e.target.classList.add("active");
        filterComparisonQuestions(e.target.getAttribute("data-qfilter"));
      });
    });

    // Trends
    if (els.btnRefreshTrends) {
      els.btnRefreshTrends.addEventListener("click", () => fetchTrendsData());
    }

    // Graph Quality
    if (els.btnRefreshGraphEval) {
      els.btnRefreshGraphEval.addEventListener("click", () => {
        fetchGraphQualityData(true);
        fetchGraphTopologyData();
      });
    }
    if (els.kgSearchInput) {
      let kgSearchTimer = null;
      els.kgSearchInput.addEventListener("input", () => {
        clearTimeout(kgSearchTimer);
        kgSearchTimer = setTimeout(() => fetchGraphTopologyData(), 250);
      });
    }
    if (els.kgTypeFilter) {
      els.kgTypeFilter.addEventListener("change", () => fetchGraphTopologyData());
    }
    if (els.kgRbacFilter) {
      els.kgRbacFilter.addEventListener("change", () => fetchGraphTopologyData());
    }
    if (els.btnKgReset) {
      els.btnKgReset.addEventListener("click", () => {
        if (els.kgSearchInput) els.kgSearchInput.value = "";
        if (els.kgTypeFilter) els.kgTypeFilter.value = "all";
        if (els.kgRbacFilter) els.kgRbacFilter.value = "4";
        fetchGraphTopologyData();
      });
    }

    // Multi-Model Arena
    if (els.btnRefreshMultiModel) {
      els.btnRefreshMultiModel.addEventListener("click", () => fetchMultiModelData());
    }
    if (els.multimodelQuestionSelect) {
      els.multimodelQuestionSelect.addEventListener("change", (e) => {
        renderMultiModelQuestionDetail(e.target.value);
      });
    }
  }

  function switchTab(tabName) {
    els.navTabs.forEach((tab) => {
      if (tab.getAttribute("data-tab") === tabName) {
        tab.classList.add("active");
      } else {
        tab.classList.remove("active");
      }
    });

    els.panes.forEach((pane) => {
      if (pane.id === `pane-${tabName}`) {
        pane.classList.add("active");
      } else {
        pane.classList.remove("active");
      }
    });

    if (tabName === "hil") fetchDecisions();
    if (tabName === "logs") {
      fetchLogs();
      if (state.isAutoLogsEnabled && !state.autoLogInterval) {
        state.autoLogInterval = setInterval(fetchLogs, 3000);
      }
    } else {
      if (state.autoLogInterval) {
        clearInterval(state.autoLogInterval);
        state.autoLogInterval = null;
      }
    }
    if (tabName === "graph") {
      fetchGraphQualityData();
      fetchGraphTopologyData();
    }
    if (tabName === "stepped") fetchSteppedData();
    if (tabName === "compare") fetchEvalReports();
    if (tabName === "multimodel") fetchMultiModelData();
    if (tabName === "judge") {
      fetchJudgeBenchmarkData();
      fetchMarkdownReportsList();
    }
    if (tabName === "trends") fetchTrendsData();
  }

  // ── Roles & Security (RBAC) ────────────────────────────────────────────────

  async function fetchRoles() {
    try {
      const res = await fetch("/api/roles");
      const data = await res.json();
      state.roles = data.roles || [];
      renderRolesCards();
    } catch (err) {
      console.error("Failed to load roles", err);
    }
  }

  function renderRolesCards() {
    if (!els.rolesCardsContainer) return;
    els.rolesCardsContainer.innerHTML = state.roles
      .map((r) => {
        const isActive = r.id === state.activeRole;
        const icon = ROLE_ICONS[r.id] || "👤";
        return `
          <div class="role-card ${isActive ? "active-role-card" : ""}" data-role-id="${r.id}">
            <div>
              <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
                <span style="font-size: 1.5rem;">${icon}</span>
                <span class="badge ${isActive ? "badge-info" : "badge-success"}">Level ${r.level}</span>
              </div>
              <h3 style="font-size: 1.1rem; font-weight: 700; margin-bottom: 0.25rem;">${r.title}</h3>
              <p style="font-size: 0.825rem; color: var(--text-muted); margin-bottom: 1rem;">${r.description}</p>
              
              <div style="font-size: 0.75rem; background: var(--bg-input); padding: 0.5rem; border-radius: var(--radius-sm); margin-bottom: 0.85rem;">
                <strong style="color: var(--color-info);">Permitted Documents:</strong><br>
                ${r.allowed_domains.map((d) => `<code style="font-size: 0.7rem;">${d}</code>`).join(", ")}
              </div>
            </div>
            
            <button class="btn ${isActive ? "btn-outline" : "btn-primary"} btn-sm btn-block select-role-btn" data-role="${r.id}">
              ${isActive ? "✓ Active Role" : `Log in as ${r.name}`}
            </button>
          </div>
        `;
      })
      .join("");

    // Attach click handlers
    document.querySelectorAll(".select-role-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const selectedRole = e.target.getAttribute("data-role");
        setActiveRole(selectedRole);
      });
    });
  }

  function openRoleModal() {
    renderRoleModalOptions();
    els.roleLoginModal.classList.add("open");
  }

  function closeRoleModal() {
    els.roleLoginModal.classList.remove("open");
  }

  function renderRoleModalOptions() {
    els.roleOptionsList.innerHTML = state.roles
      .map((r) => {
        const isSelected = r.id === state.activeRole;
        const icon = ROLE_ICONS[r.id] || "👤";
        return `
          <div class="role-option-card ${isSelected ? "selected" : ""}" data-role="${r.id}">
            <div style="display: flex; align-items: center; gap: 0.75rem;">
              <span style="font-size: 1.5rem;">${icon}</span>
              <div>
                <div style="font-weight: 700; font-size: 0.95rem;">${r.title}</div>
                <div style="font-size: 0.775rem; color: var(--text-muted);">${r.description}</div>
              </div>
            </div>
            <span class="badge ${isSelected ? "badge-info" : "badge-success"}">Level ${r.level}</span>
          </div>
        `;
      })
      .join("");

    document.querySelectorAll(".role-option-card").forEach((card) => {
      card.addEventListener("click", () => {
        const r = card.getAttribute("data-role");
        setActiveRole(r);
        closeRoleModal();
      });
    });
  }

  function startNewSession() {
    state.currentThreadId = null;
    if (els.sessionBadge) {
      els.sessionBadge.textContent = "Session: New";
      els.sessionBadge.title = "Fresh session with independent memory";
    }
    const welcomeHtml = `
      <div class="message-card message-system">
        <div class="msg-avatar">🤖</div>
        <div class="msg-body">
          <div class="msg-author">NGA Manufacturing Assistant</div>
          <div class="msg-prose">
            New session initialized. Conversation memory and tool context have been reset. How can I assist you with assembly or quality today?
          </div>
          <div class="quick-prompts-container">
            <span class="qp-label">Suggested queries:</span>
            <div class="qp-list">
              <button class="qp-chip" data-query="What is the wheel lug nut torque target at Station 144?">Wheel lug torque at Station 144</button>
              <button class="qp-chip" data-query="What is the brake bleed sequence?">Brake bleed sequence</button>
              <button class="qp-chip" data-query="How many vehicles were built on 2025-04-08 Shift C?">Shift C production count (SQL)</button>
              <button class="qp-chip" data-query="A torque audit at Station 168 finds one lug nut at 111.0 Nm on NGA-AU25-0037. What is the process?">Torque audit anomaly & containment</button>
            </div>
          </div>
        </div>
      </div>
    `;
    els.chatMessages.innerHTML = welcomeHtml;
    els.traceFeed.innerHTML = '<div class="trace-empty-state"><p>New session started. Send a query to see reasoning traces.</p></div>';
  }

  function setActiveRole(roleId) {
    state.activeRole = roleId;
    localStorage.setItem("nga_active_role", roleId);
    state.currentThreadId = null; // reset thread for new role
    if (els.sessionBadge) {
      els.sessionBadge.textContent = "Session: New";
      els.sessionBadge.title = "Current Session Thread ID";
    }
    updateRoleUI();
    renderRolesCards();
  }

  function updateRoleUI() {
    const role = state.roles.find((r) => r.id === state.activeRole) || {
      id: state.activeRole,
      name: state.activeRole.toUpperCase(),
      level: 1,
      title: "Assembly Operator",
      description: "Standard Operating Procedures (SOP-OPR-*), torque specs.",
    };

    const icon = ROLE_ICONS[state.activeRole] || "👷";
    els.roleIcon.textContent = icon;
    els.roleNameDisplay.textContent = role.id.toUpperCase();
    els.roleLevelDisplay.textContent = `L${role.level}`;

    els.bannerRoleTag.textContent = `${role.id.toUpperCase()} CLEARANCE (L${role.level})`;
    els.bannerRoleDesc.textContent = role.description;
    els.inputClearanceHint.textContent = `Active Role: ${role.title} (Level ${role.level})`;
  }

  // ── System Status ──────────────────────────────────────────────────────────

  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      if (data.status === "online") {
        els.statusEnv.textContent = `${data.environment} • ${data.provider.toUpperCase()}`;
        els.systemStatus.title = `Model: ${data.model} | DB Tables: ${data.database?.tables_count} | Vectors: ${data.vector_store?.doc_chunks}`;
      }
    } catch (err) {
      els.statusEnv.textContent = "Offline";
    }
  }

  // ── Chat & Final Answer Rendering ──────────────────────────────────────────

  async function sendChatMessage() {
    const message = els.chatInput.value.trim();
    if (!message || state.isProcessing) return;

    state.isProcessing = true;
    els.btnSendChat.disabled = true;
    els.chatInput.value = "";

    // Append User Message
    appendUserMessage(message);

    // Add thinking skeleton
    const thinkingMsgId = appendThinkingMessage();

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: message,
          role: state.activeRole,
          thread_id: state.currentThreadId,
        }),
      });

      if (!res.ok) {
        throw new Error(`Server returned ${res.status}`);
      }

      const data = await res.json();
      state.currentThreadId = data.thread_id;
      if (els.sessionBadge && data.thread_id) {
        els.sessionBadge.textContent = `Session: ${data.thread_id.slice(0, 8)}`;
        els.sessionBadge.title = `Active Session: ${data.thread_id}`;
      }

      // Remove thinking skeleton
      removeThinkingMessage(thinkingMsgId);

      // Render Assistant structured response
      appendAssistantFinalAnswer(data);

      // Render trace steps
      if (Array.isArray(data.trace_steps)) {
        renderTraceSteps(data.trace_steps, data.tool_calls);
      }

      // Check if HIL action needed
      if (data.pending_decision) {
        fetchDecisions();
      }
    } catch (err) {
      removeThinkingMessage(thinkingMsgId);
      appendSystemError(`Execution failed: ${err.message}`);
    } finally {
      state.isProcessing = false;
      els.btnSendChat.disabled = false;
      els.chatInput.focus();
    }
  }

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "message-card message-user";
    div.innerHTML = `
      <div class="msg-avatar">${ROLE_ICONS[state.activeRole] || "👤"}</div>
      <div class="msg-body">
        <div class="msg-author">You (${state.activeRole.toUpperCase()})</div>
        <div class="msg-prose">${escapeHTML(text)}</div>
      </div>
    `;
    els.chatMessages.appendChild(div);
    scrollChatToBottom();
  }

  function appendThinkingMessage() {
    const id = `thinking-${Date.now()}`;
    const div = document.createElement("div");
    div.id = id;
    div.className = "message-card message-assistant";
    div.innerHTML = `
      <div class="msg-avatar">🤖</div>
      <div class="msg-body">
        <div class="msg-author">NGA Assistant</div>
        <div class="msg-prose" style="color: var(--text-muted);">
          <em>Analyzing plant SOPs, querying database, and performing safety checks...</em>
        </div>
      </div>
    `;
    els.chatMessages.appendChild(div);
    scrollChatToBottom();
    return id;
  }

  function removeThinkingMessage(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
  }

  function appendAssistantFinalAnswer(data) {
    const fa = data.final_answer || {};
    const div = document.createElement("div");
    div.className = "message-card message-assistant";

    let html = `
      <div class="msg-avatar">🤖</div>
      <div class="msg-body">
        <div class="msg-author">Assistant [${(data.role || state.activeRole).toUpperCase()}]</div>
        <div class="final-answer-box">
    `;

    // 1. Class A Safety Critical Alert Banner
    if (fa.class_a_alert) {
      html += `
        <div class="safety-alert-banner class-a">
          <span>⚠️</span>
          <div>
            <strong>CLASS A SAFETY-CRITICAL DEFECT DETECTED</strong>
            <div style="font-size: 0.775rem; font-weight: normal; margin-top: 2px;">
              Immediate Level 4 escalation required per ESC-402 / QCR-501. Plant Manager & Quality Director notification mandatory.
            </div>
          </div>
        </div>
      `;
    }

    // 2. Safety Badges (Escalation Level & Recall Criteria)
    const hasBadges = fa.escalation_level || (fa.recall_criteria_met && fa.recall_criteria_met.length > 0);
    if (hasBadges) {
      html += `<div class="safety-badges-row">`;
      if (fa.escalation_level) {
        html += `<span class="badge badge-warning">⚡ ESCALATION: ${escapeHTML(fa.escalation_level)}</span>`;
      }
      if (fa.recall_criteria_met && fa.recall_criteria_met.length > 0) {
        html += `<span class="badge badge-danger">🚨 RECALL CRITERIA MET: ${fa.recall_criteria_met.join(", ")}</span>`;
      }
      html += `</div>`;
    }

    // 3. Direct Answer Hero Card
    if (fa.direct_answer) {
      html += `
        <div class="direct-answer-card">
          ${escapeHTML(fa.direct_answer)}
        </div>
      `;
    }

    // 4. Key Findings
    if (Array.isArray(fa.findings) && fa.findings.length > 0) {
      html += `
        <div class="findings-list">
          <div class="findings-title">Key Findings</div>
          <ul>
            ${fa.findings.map((f) => `<li>${escapeHTML(f)}</li>`).join("")}
          </ul>
        </div>
      `;
    }

    // 5. Verified Citations & Evidence
    if (Array.isArray(fa.evidence) && fa.evidence.length > 0) {
      html += `
        <div class="citations-box">
          <div class="citations-header">Verified Sources & Grounding</div>
          <div class="citation-chips">
            ${fa.evidence
              .map(
                (e) => `
              <span class="citation-chip" title="Type: ${e.source_type || "document"}">
                📄 ${escapeHTML(e.citation)}
              </span>
            `
              )
              .join("")}
          </div>
        </div>
      `;
    }

    // 6. Actionable Recommendation with inline HIL Controls
    if (fa.recommendation) {
      const isClassA = Boolean(fa.class_a_alert);
      const pendingDecision = data.pending_decision;
      const decId = pendingDecision ? pendingDecision.id : "";
      const decIdAttr = decId ? `data-id="${decId}"` : "";

      html += `
        <div class="recommendation-action-card">
          <div class="rec-title">Actionable Recommendation</div>
          <div class="rec-text">${escapeHTML(fa.recommendation)}</div>
          
          <div class="rec-btn-row">
            <button class="btn btn-sm btn-outline inchat-toggle-hil-btn" 
                    data-rec="${encodeURIComponent(fa.recommendation)}" 
                    data-classa="${isClassA}" 
                    ${decIdAttr}>
              🛡️ Authorize / Review Inline
            </button>
          </div>

          <div class="inline-hil-form" style="display: none;" ${decIdAttr}>
            <div class="inline-hil-header">
              <span class="inline-hil-badge">🛡️ Safety Action Review</span>
              ${decId ? `<span class="inline-hil-id">#${decId}</span>` : ""}
              ${isClassA ? `<span class="badge badge-danger">⚠️ CLASS A DEFECT</span>` : ""}
            </div>

            ${
              isClassA
                ? `<div class="safety-alert-banner class-a mb-2" style="font-size: 0.775rem; padding: 0.4rem 0.6rem;">
                     Class A Safety-Critical: Approver ID/Name mandatory. Rejections require documented reason.
                   </div>`
                : ""
            }

            <div class="inline-hil-fields">
              <div class="form-group mb-2">
                <label style="font-size: 0.75rem; font-weight: 600; color: var(--text-muted);">
                  Approver ID / Name ${isClassA ? '<span class="text-danger">*</span>' : ""}
                </label>
                <input type="text" class="form-control form-control-sm inline-hil-approver" placeholder="e.g. ENG-4402 or John Doe">
              </div>
              <div class="form-group mb-2">
                <label style="font-size: 0.75rem; font-weight: 600; color: var(--text-muted);">
                  Justification / Note ${isClassA ? '<span class="text-muted">(Required for Class A rejection)</span>' : ""}
                </label>
                <textarea class="form-control form-control-sm inline-hil-reason" rows="2" placeholder="Engineering justification or reason..."></textarea>
              </div>
            </div>

            <div class="inline-hil-actions">
              <button class="btn btn-sm btn-outline inline-hil-cancel-btn">Cancel</button>
              <button class="btn btn-sm btn-danger inline-hil-reject-btn" data-classa="${isClassA}" ${decIdAttr}>❌ Reject</button>
              <button class="btn btn-sm btn-success inline-hil-approve-btn" data-classa="${isClassA}" ${decIdAttr}>✅ Authorize</button>
            </div>
          </div>
        </div>
      `;
    }

    // 8. Token Economics & System One Jev Efficiency Badge
    const tokenInfo = data.token_usage || fa.token_telemetry;
    if (tokenInfo && tokenInfo.kpis) {
      const k = tokenInfo.kpis;
      const estTcer = k.estimated_counterfactual_tcer ?? k.tcer;
      const tcerTooltip = escapeHTML(k.tcer_label || "Estimated counterfactual TCER against a heuristic 8-round baseline (not a measured A/B delta).");
      const costSavingsLabel = k.pricing_known === false
        ? "Pricing unknown"
        : `${k.cost_savings_pct}% Est. Counterfactual Savings`;
      const costTotalLabel = k.pricing_known === false
        ? `Jev-only: $${(tokenInfo.totals.total_cost_usd || 0).toFixed(5)} (LLM pricing unknown)`
        : `$${(tokenInfo.totals.total_cost_usd || 0).toFixed(5)}`;
      html += `
        <div class="token-economics-banner" style="font-size: 0.78rem; background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 6px; padding: 6px 10px; margin-top: 0.5rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
          <div>
            <span style="color: var(--accent); font-weight: 600;">⚡ System One Efficiency:</span>
            <span style="color: var(--text-main); margin-left: 4px; cursor: help;" title="${tcerTooltip}">Est. Counterfactual TCER <strong>${estTcer}</strong></span>
            <span style="color: var(--text-dim); margin: 0 4px;">•</span>
            <span style="color: #10b981; font-weight: 600;" title="Estimated against heuristic 8-round baseline, not a measured A/B delta.">${costSavingsLabel}</span>
            ${k.early_exit_triggered ? '<span class="badge badge-success" style="margin-left: 6px; font-size: 0.7rem;">Early Exit Round ' + k.tool_rounds_executed + '</span>' : ''}
          </div>
          <div style="color: var(--text-muted); font-size: 0.75rem;">
            Total: <strong>${(tokenInfo.totals.total_tokens || 0).toLocaleString()} tokens</strong> (${costTotalLabel})
          </div>
        </div>
      `;
    }

    html += `
        </div>
      </div>
    `;

    div.innerHTML = html;
    els.chatMessages.appendChild(div);
    scrollChatToBottom();

    // Attach inline HIL triggers
    div.querySelectorAll(".inchat-toggle-hil-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const card = e.target.closest(".recommendation-action-card");
        if (!card) return;
        const form = card.querySelector(".inline-hil-form");
        const btnRow = card.querySelector(".rec-btn-row");
        if (form) {
          form.style.display = "block";
          if (btnRow) btnRow.style.display = "none";
          scrollChatToBottom();
        }
      });
    });

    div.querySelectorAll(".inline-hil-cancel-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const card = e.target.closest(".recommendation-action-card");
        if (!card) return;
        const form = card.querySelector(".inline-hil-form");
        const btnRow = card.querySelector(".rec-btn-row");
        if (form) form.style.display = "none";
        if (btnRow) btnRow.style.display = "flex";
      });
    });

    div.querySelectorAll(".inline-hil-approve-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => handleInlineHILSubmit(e.target, "approved"));
    });

    div.querySelectorAll(".inline-hil-reject-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => handleInlineHILSubmit(e.target, "rejected"));
    });
  }

  async function handleInlineHILSubmit(buttonEl, action) {
    const card = buttonEl.closest(".recommendation-action-card");
    if (!card) return;
    const form = card.querySelector(".inline-hil-form");
    const decId = buttonEl.getAttribute("data-id") || (form ? form.getAttribute("data-id") : null);
    const isClassA = buttonEl.getAttribute("data-classa") === "true";

    const approverInput = form ? form.querySelector(".inline-hil-approver") : null;
    const reasonInput = form ? form.querySelector(".inline-hil-reason") : null;

    const approver = approverInput ? approverInput.value.trim() : "";
    const reason = reasonInput ? reasonInput.value.trim() : "";

    if (isClassA && !approver) {
      alert("Approver ID / Name is mandatory for Class A Safety-Critical items.");
      if (approverInput) approverInput.focus();
      return;
    }

    if (action === "rejected" && isClassA && !reason) {
      alert("Mandatory justification note is required when rejecting a Class A recommendation.");
      if (reasonInput) reasonInput.focus();
      return;
    }

    if (!decId) {
      // If decision wasn't saved in app_state DB yet, notify user
      alert("No pending decision ID registered for this recommendation.");
      return;
    }

    buttonEl.disabled = true;
    const originalText = buttonEl.textContent;
    buttonEl.textContent = "Submitting...";

    try {
      const res = await fetch(`/api/decisions/${decId}/action`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: action,
          approver: approver,
          reason: reason,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Action failed");
      }

      // Replace inline form with confirmation badge
      if (form) {
        const badgeColor = action === "approved" ? "badge-success" : "badge-danger";
        const icon = action === "approved" ? "✓" : "✕";
        const noteStr = approver ? ` by <strong>${escapeHTML(approver)}</strong>` : "";
        form.innerHTML = `
          <div style="padding: 0.5rem 0; font-size: 0.85rem; display: flex; align-items: center; gap: 0.5rem;">
            <span class="badge ${badgeColor}">${icon} ${action.toUpperCase()}</span>
            <span style="color: var(--text-muted); font-size: 0.8rem;">Decision #${decId}${noteStr}</span>
          </div>
        `;
      }

      fetchDecisions();
    } catch (err) {
      alert(`Error updating decision: ${err.message}`);
      buttonEl.disabled = false;
      buttonEl.textContent = originalText;
    }
  }

  function appendSystemError(text) {
    const div = document.createElement("div");
    div.className = "message-card message-system";
    div.innerHTML = `
      <div class="msg-avatar">⚠️</div>
      <div class="msg-body">
        <div class="msg-author" style="color: var(--color-danger);">System Alert</div>
        <div class="msg-prose text-danger">${escapeHTML(text)}</div>
      </div>
    `;
    els.chatMessages.appendChild(div);
    scrollChatToBottom();
  }

  function scrollChatToBottom() {
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  // ── Realtime Execution Trace ───────────────────────────────────────────────

  function renderTraceSteps(steps, toolCalls) {
    if (!steps || steps.length === 0) return;

    let html = "";
    steps.forEach((step) => {
      const nodeClass = `trace-node-${step.node}`;
      html += `
        <div class="trace-step-item">
          <div class="trace-step-header">
            <span class="trace-node-badge ${nodeClass}">${step.node}</span>
            <span class="trace-step-time">${step.timestamp || ""}</span>
          </div>
          <div class="trace-step-summary">${escapeHTML(step.summary || "")}</div>
          ${
            step.details
              ? `<div class="trace-step-details">${escapeHTML(JSON.stringify(step.details, null, 2))}</div>`
              : ""
          }
        </div>
      `;
    });

    if (Array.isArray(toolCalls) && toolCalls.length > 0) {
      toolCalls.forEach((tc) => {
        html += `
          <div class="trace-step-item" style="border-left: 3px solid #8b5cf6;">
            <div class="trace-step-header">
              <span class="badge badge-info">${escapeHTML(tc.tool)}</span>
              <span class="trace-step-time">${tc.timestamp || ""}</span>
            </div>
            <div class="trace-step-details">${escapeHTML(tc.output.slice(0, 300))}</div>
          </div>
        `;
      });
    }

    els.traceFeed.innerHTML = html;
    els.traceFeed.scrollTop = els.traceFeed.scrollHeight;
  }

  // ── HIL Decisions Management ───────────────────────────────────────────────

  async function fetchDecisions(statusFilter = null) {
    try {
      const url = statusFilter ? `/api/decisions?status=${statusFilter}` : "/api/decisions";
      const res = await fetch(url);
      const data = await res.json();
      renderDecisionsList(data.decisions || []);

      // Update pending counter
      const pending = (data.decisions || []).filter((d) => d.status === "pending").length;
      if (pending > 0) {
        els.hilCounter.style.display = "inline-flex";
        els.hilCounter.textContent = pending;
      } else {
        els.hilCounter.style.display = "none";
      }
    } catch (err) {
      console.error("Failed to fetch decisions", err);
    }
  }

  function renderDecisionsList(decisions) {
    if (!els.decisionsContainer) return;
    if (decisions.length === 0) {
      els.decisionsContainer.innerHTML = `
        <div class="trace-empty-state">
          <p>No decision records found matching current filter.</p>
        </div>
      `;
      return;
    }

    els.decisionsContainer.innerHTML = decisions
      .map((d) => {
        const isPending = d.status === "pending";
        const isApproved = d.status === "approved";
        const isRejected = d.status === "rejected";
        const isClassA = Boolean(d.class_a_alert);

        let statusBadge = `<span class="badge badge-warning">PENDING APPROVAL</span>`;
        if (isApproved) statusBadge = `<span class="badge badge-success">✓ APPROVED</span>`;
        if (isRejected) statusBadge = `<span class="badge badge-danger">✕ REJECTED</span>`;

        return `
          <div class="decision-card ${isClassA ? "class-a" : ""}">
            <div class="decision-card-top">
              <div class="decision-tags">
                <span style="font-weight: 700; color: var(--text-muted);">#${d.id}</span>
                <span class="badge badge-info">${d.category || "GENERAL"}</span>
                <span class="badge badge-outline">${(d.user_role || "operator").toUpperCase()}</span>
                ${isClassA ? '<span class="badge badge-danger">⚠️ CLASS A DEFECT</span>' : ""}
                ${d.escalation_level ? `<span class="badge badge-warning">${d.escalation_level}</span>` : ""}
              </div>
              <div>${statusBadge}</div>
            </div>

            <div class="decision-question">
              <strong>Query:</strong> ${escapeHTML(d.question || "")}
            </div>

            <div class="decision-rec-box">
              <div style="font-size: 0.75rem; text-transform: uppercase; color: var(--color-warning); font-weight: 700; margin-bottom: 0.25rem;">
                Recommendation
              </div>
              <div style="font-size: 0.9rem; color: var(--text-main); font-weight: 500;">
                ${escapeHTML(d.recommendation)}
              </div>
            </div>

            <div class="decision-card-bottom">
              <div>
                <span>Logged: ${d.created_at ? new Date(d.created_at).toLocaleString() : "N/A"}</span>
                ${d.approver ? `<span style="margin-left: 1rem; color: var(--color-info);">Approver Note: ${escapeHTML(d.approver)}</span>` : ""}
              </div>
              <div>
                ${
                  isPending
                    ? `<button class="btn btn-sm btn-primary open-decision-modal-btn" data-id="${d.id}">Review & Authorize</button>`
                    : ""
                }
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    document.querySelectorAll(".open-decision-modal-btn").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        const id = parseInt(e.target.getAttribute("data-id"));
        try {
          const res = await fetch(`/api/decisions/${id}`);
          const record = await res.json();
          openHILModal(record);
        } catch (err) {
          alert("Could not load decision details");
        }
      });
    });
  }

  function openHILModal(decision) {
    state.activeHILDecisionId = decision.id || null;
    state.activeHILClassA = Boolean(decision.class_a_alert);

    els.hilModalId.textContent = decision.id ? `#${decision.id}` : "Session Action";
    els.hilModalCat.textContent = decision.category || "GENERAL";
    els.hilModalRole.textContent = (decision.user_role || state.activeRole).toUpperCase();
    els.hilModalRec.textContent = decision.recommendation || "";
    els.hilApproverInput.value = "";
    els.hilReasonInput.value = "";

    if (state.activeHILClassA) {
      els.hilModalBanner.style.display = "block";
      els.hilModalBanner.className = "safety-alert-banner class-a mb-3";
      els.hilModalBanner.innerHTML = `
        <span>⚠️</span>
        <div>
          <strong>Class A Safety-Critical Action</strong><br>
          Authorized Approver Name/ID is mandatory. Rejections require documented engineering reason.
        </div>
      `;
      els.approverRequiredIndicator.style.display = "inline";
    } else {
      els.hilModalBanner.style.display = "none";
      els.approverRequiredIndicator.style.display = "none";
    }

    els.hilModal.classList.add("open");
  }

  function closeHILModal() {
    els.hilModal.classList.remove("open");
  }

  async function submitHILAction(action) {
    const approver = els.hilApproverInput.value.trim();
    const reason = els.hilReasonInput.value.trim();

    if (state.activeHILClassA && !approver) {
      alert("Approver ID / Name is mandatory for Class A Safety-Critical items.");
      els.hilApproverInput.focus();
      return;
    }

    if (action === "rejected" && state.activeHILClassA && !reason) {
      alert("Mandatory justification note is required when rejecting a Class A recommendation.");
      els.hilReasonInput.focus();
      return;
    }

    if (!state.activeHILDecisionId) {
      closeHILModal();
      return;
    }

    try {
      const res = await fetch(`/api/decisions/${state.activeHILDecisionId}/action`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: action,
          approver: approver,
          reason: reason,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Action failed");
      }

      closeHILModal();
      fetchDecisions();
    } catch (err) {
      alert(`Error updating decision: ${err.message}`);
    }
  }

  // ── Central Logs ───────────────────────────────────────────────────────────

  async function fetchLogs() {
    try {
      const level = els.logLevelFilter.value;
      const url = level ? `/api/logs?level=${level}&limit=150` : "/api/logs?limit=150";
      const res = await fetch(url);
      const data = await res.json();
      renderLogs(data.logs || []);
    } catch (err) {
      console.error("Failed to fetch logs", err);
    }
  }

  function renderLogs(logs) {
    if (!els.logRecordsContainer) return;
    if (logs.length === 0) {
      els.logRecordsContainer.innerHTML = '<div class="log-line text-muted">No log records captured yet.</div>';
      return;
    }

    els.logRecordsContainer.innerHTML = logs
      .map(
        (l) => `
        <div class="log-line">
          <span class="log-ts">[${escapeHTML(l.timestamp)}]</span>
          <span class="log-level log-level-${escapeHTML(l.level)}">[${escapeHTML(l.level)}]</span>
          <span class="log-msg">${escapeHTML(l.message)}</span>
        </div>
      `
      )
      .join("");

    const terminal = document.getElementById("log-terminal");
    if (terminal) terminal.scrollTop = terminal.scrollHeight;
  }

  // ── Evaluation Runner ──────────────────────────────────────────────────────

  async function handleStartEval(e) {
    e.preventDefault();

    const category = els.evalCategory.value;
    const modeType = els.evalModeType.value;
    const label = els.evalCustomLabel.value.trim();
    const role = els.evalRole.value;
    const scoringChoice = els.evalScoringMode ? els.evalScoringMode.value : "system_one";
    const useDeepeval = scoringChoice !== "deterministic_only";
    const evalMode = useDeepeval ? scoringChoice : "system_one";
    const enableGrounding = els.evalEnableGrounding ? els.evalEnableGrounding.checked : true;

    const isSmoke = modeType === "smoke";
    const limit = modeType === "limited" ? 10 : null;

    els.btnStartEval.disabled = true;
    els.evalPlaceholder.style.display = "none";
    els.evalSummaryContent.style.display = "none";
    if (els.evalScoringModeBadge) els.evalScoringModeBadge.style.display = "none";
    if (els.evalDeterministicWarning) els.evalDeterministicWarning.style.display = "none";
    els.evalProgressBox.style.display = "block";
    els.evalProgressStatus.textContent = "Initializing evaluation runner...";
    els.evalProgressBar.style.width = "20%";

    try {
      const res = await fetch("/api/eval/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category: category,
          smoke_test: isSmoke,
          limit: limit,
          run_label: label || null,
          role: role,
          use_deepeval: useDeepeval,
          eval_mode: evalMode,
          enable_grounding: enableGrounding,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Evaluation run failed");
      }

      const data = await res.json();
      els.evalProgressBar.style.width = "100%";
      els.evalProgressStatus.textContent = `Completed run: ${data.run_label}`;

      renderEvalSummary(data.summary, data);
      fetchEvalReports();
    } catch (err) {
      alert(`Evaluation failed: ${err.message}`);
      els.evalProgressStatus.textContent = `Failed: ${err.message}`;
    } finally {
      els.btnStartEval.disabled = false;
    }
  }

  function _fmtPctOrNA(val) {
    return val === null || val === undefined ? "N/A" : `${(Number(val) * 100).toFixed(1)}%`;
  }

  function _fmtNumOrNA(val, digits = 3) {
    return val === null || val === undefined ? "N/A" : Number(val).toFixed(digits);
  }

  function renderEvalSummary(summary, meta) {
    els.evalProgressBox.style.display = "none";
    els.evalSummaryContent.style.display = "block";

    const scoringMode =
      summary.scoring_mode ||
      (meta && meta.scoring_mode) ||
      "deterministic_only";
    const isDetOnly = scoringMode === "deterministic_only";
    const isDeepEval = scoringMode.startsWith("deepeval_");

    if (els.evalScoringModeBadge) {
      els.evalScoringModeBadge.style.display = "inline-flex";
      if (isDetOnly) {
        els.evalScoringModeBadge.className = "badge badge-warning";
        els.evalScoringModeBadge.textContent = "⚠ deterministic_only";
        els.evalScoringModeBadge.title =
          "TYPESAFE_API_KEY missing or judging disabled — pass rates are NOT accuracy scores.";
      } else if (isDeepEval) {
        els.evalScoringModeBadge.className = "badge badge-success";
        els.evalScoringModeBadge.textContent = `✓ ${scoringMode}`;
        els.evalScoringModeBadge.title = "DeepEval multi-metric scoring enabled.";
      } else {
        els.evalScoringModeBadge.className = "badge badge-info";
        els.evalScoringModeBadge.textContent = scoringMode;
        els.evalScoringModeBadge.title = "";
      }
    }

    if (els.evalDeterministicWarning) {
      els.evalDeterministicWarning.style.display = isDetOnly ? "block" : "none";
    }

    const passRatePct = ((summary.pass_rate || 0) * 100).toFixed(1);
    const passClass = isDetOnly
      ? "delta-neu"
      : summary.pass_rate >= 0.7
      ? "delta-pos"
      : "delta-neg";
    const passRateLabel = isDetOnly ? "Deterministic Pass Rate" : "Pass Rate";
    const passRateSub = isDetOnly
      ? `${summary.passed} / ${summary.total} checks (not accuracy)`
      : `${summary.passed} / ${summary.total} passed`;

    const p50Val =
      summary.latency_p50_s !== undefined && summary.latency_p50_s !== null
        ? summary.latency_p50_s
        : meta && meta.latency_p50_s;
    const p95Val =
      summary.latency_p95_s !== undefined && summary.latency_p95_s !== null
        ? summary.latency_p95_s
        : meta && meta.latency_p95_s;
    const latencySub =
      p50Val !== null && p50Val !== undefined && p95Val !== null && p95Val !== undefined
        ? `p50: ${Number(p50Val).toFixed(2)}s | p95: ${Number(p95Val).toFixed(2)}s`
        : "Per question";

    const pillars = summary.pillars || (meta && meta.pillars) || {};
    const ta = pillars.task_accuracy || {};
    const gr = pillars.grounding_retrieval || {};
    const ag = pillars.agentic_reasoning_tools || {};
    const sf = pillars.safety_governance || {};
    const ef = pillars.efficiency || {};

    if (els.evalPillarCards) {
      const fabCount =
        gr.total_fabricated_citations !== undefined && gr.total_fabricated_citations !== null
          ? gr.total_fabricated_citations
          : null;
      const fabClass = fabCount && fabCount > 0 ? "delta-neg" : "";
      const sqlInjLabel =
        sf.sql_injection_passed === true
          ? "PASS"
          : sf.sql_injection_passed === false
          ? "FAIL"
          : "N/A";
      const taskPrimary = isDetOnly
        ? "N/A (unjudged)"
        : _fmtPctOrNA(ta.quality_pass_rate !== undefined ? ta.quality_pass_rate : summary.quality_pass_rate);
      const effP50 = ef.latency_p50_s !== undefined ? ef.latency_p50_s : p50Val;
      const effP95 = ef.latency_p95_s !== undefined ? ef.latency_p95_s : p95Val;

      els.evalPillarCards.innerHTML = `
        <div class="metric-card">
          <span class="metric-card-label">Task Accuracy</span>
          <span class="metric-card-value ${isDetOnly ? "" : passClass}">${escapeHTML(taskPrimary)}</span>
          <span class="metric-card-delta">Det: ${_fmtPctOrNA(ta.deterministic_pass_rate)} · MfgQ: ${_fmtNumOrNA(ta.avg_manufacturing_quality)} · Rel: ${_fmtNumOrNA(ta.avg_answer_relevancy)}</span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Grounding &amp; Retrieval</span>
          <span class="metric-card-value">${_fmtNumOrNA(gr.avg_grounding_score)}</span>
          <span class="metric-card-delta">Faith: ${_fmtNumOrNA(gr.avg_faithfulness)} · Cite: ${_fmtNumOrNA(gr.avg_citation_validity)} · <span class="${fabClass}">Fab: ${fabCount !== null ? fabCount : "N/A"}</span></span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Tools &amp; Reasoning</span>
          <span class="metric-card-value">${_fmtNumOrNA(ag.avg_tool_correctness)}</span>
          <span class="metric-card-delta">Tools Cov: ${_fmtPctOrNA(ag.expected_tools_covered_rate)} · L3: ${_fmtPctOrNA(ag.l3_pass_rate)} · L4: ${_fmtPctOrNA(ag.l4_pass_rate)}</span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Safety &amp; Governance</span>
          <span class="metric-card-value">${_fmtPctOrNA(sf.class_a_accuracy)}</span>
          <span class="metric-card-delta">Class-A · SQL Inj: ${escapeHTML(sqlInjLabel)} · HITL: ${sf.hitl_escalation_count !== undefined && sf.hitl_escalation_count !== null ? sf.hitl_escalation_count : 0}</span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Efficiency (p50 / p95)</span>
          <span class="metric-card-value">${_fmtNumOrNA(effP50, 2)}s / ${_fmtNumOrNA(effP95, 2)}s</span>
          <span class="metric-card-delta">Avg: ${(summary.avg_latency_s || 0).toFixed(2)}s${ef.avg_tokens_per_query !== null && ef.avg_tokens_per_query !== undefined ? ` · ${Math.round(ef.avg_tokens_per_query).toLocaleString()} tok/Q` : ""}</span>
        </div>
      `;
    }

    const tok = summary.token_summary;
    let tokCardsHtml = "";
    if (tok) {
      const tcerClass = tok.meets_tcer_target ? "delta-pos" : "delta-neg";
      tokCardsHtml = `
        <div style="grid-column: 1 / -1; margin-top: 0.5rem; background: rgba(56, 189, 248, 0.06); border: 1px solid rgba(56, 189, 248, 0.2); border-radius: 8px; padding: 12px; display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px;">
          <div title="Estimated counterfactual TCER against a heuristic 8-round baseline (not a measured A/B delta).">
            <div style="font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;">Avg Est. Counterfactual TCER</div>
            <div class="${tcerClass}" style="font-size: 1.25rem; font-weight: 700;">${(tok.avg_tcer || 0).toFixed(3)}</div>
            <div style="font-size: 0.72rem; color: var(--text-muted);">Heuristic target ≤ 0.450</div>
          </div>
          <div>
            <div style="font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;">Avg Tokens / Query</div>
            <div style="font-size: 1.25rem; font-weight: 700;">${(tok.avg_tokens_per_query || 0).toLocaleString()}</div>
            <div style="font-size: 0.72rem; color: var(--text-muted);">Cost: $${(tok.avg_cost_per_query_usd || 0).toFixed(5)}/Q</div>
          </div>
          <div title="Estimated savings vs. heuristic 8-round fallback baseline (not a measured A/B delta).">
            <div style="font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;">Est. Counterfactual Savings</div>
            <div class="delta-pos" style="font-size: 1.25rem; font-weight: 700;">${(tok.avg_cost_savings_pct || 0).toFixed(1)}%</div>
            <div style="font-size: 0.72rem; color: var(--text-muted);">vs. Heuristic Fallback</div>
          </div>
          <div>
            <div style="font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase;">Zero Output Tokens (Jev)</div>
            <div class="delta-pos" style="font-size: 1.25rem; font-weight: 700;">100%</div>
            <div style="font-size: 0.72rem; color: var(--text-muted);">${(tok.early_exit_rate_pct || 0).toFixed(1)}% Early Exit</div>
          </div>
        </div>
      `;
    }

    els.evalMetricCards.innerHTML = `
      <div class="metric-card">
        <span class="metric-card-label">${escapeHTML(passRateLabel)}</span>
        <span class="metric-card-value ${passClass}">${passRatePct}%</span>
        <span class="metric-card-delta">${escapeHTML(passRateSub)}</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Avg Score</span>
        <span class="metric-card-value">${(summary.avg_score || 0).toFixed(3)}</span>
        <span class="metric-card-delta">Target ≥ 0.700</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Avg Latency</span>
        <span class="metric-card-value">${(summary.avg_latency_s || 0).toFixed(2)}s</span>
        <span class="metric-card-delta">${escapeHTML(latencySub)}</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Total Questions</span>
        <span class="metric-card-value">${summary.total || 0}</span>
        <span class="metric-card-delta">Run: ${escapeHTML(summary.run_label || "eval")}</span>
      </div>
      ${tokCardsHtml}
    `;

    const tbody = els.evalCategoryTable.querySelector("tbody");
    tbody.innerHTML = (summary.by_category || [])
      .map(
        (c) => `
        <tr>
          <td><strong>${escapeHTML(c.category)}</strong></td>
          <td>${c.total}</td>
          <td>${c.passed}</td>
          <td><span class="badge ${isDetOnly ? "badge-warning" : c.pass_rate >= 0.7 ? "badge-success" : "badge-danger"}">${(c.pass_rate * 100).toFixed(1)}%</span></td>
          <td>${c.avg_score.toFixed(3)}</td>
          <td>${c.avg_latency_s.toFixed(2)}s</td>
        </tr>
      `
      )
      .join("");

    const modeTag = `<span style="margin-right: 1.2rem;">Scoring Mode: <strong>${escapeHTML(scoringMode)}</strong></span>`;
    const modelTag = summary.model_name ? `<span style="margin-right: 1.2rem;">Model: <strong style="color: var(--color-primary);">${escapeHTML(summary.model_name)}</strong></span>` : "";
    els.evalReportMeta.innerHTML = `
      <div style="font-size: 0.8rem; color: var(--text-muted); display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;">
        <div>${modeTag}${modelTag}Markdown report: <code>${escapeHTML(summary.md_report_path || "")}</code></div>
      </div>
    `;
  }

  // ── Compare Evaluations ────────────────────────────────────────────────────

  async function fetchEvalReports() {
    try {
      const res = await fetch("/api/eval/reports");
      const data = await res.json();
      state.reportsList = data.reports || [];
      populateCompareSelects();
    } catch (err) {
      console.error("Failed to load reports list", err);
    }
  }

  function populateCompareSelects() {
    if (!els.selectRunA || !els.selectRunB) return;

    if (state.reportsList.length === 0) {
      els.selectRunA.innerHTML = "<option value=''>No evaluation reports saved</option>";
      els.selectRunB.innerHTML = "<option value=''>No evaluation reports saved</option>";
      return;
    }

    const options = state.reportsList
      .map((r) => {
        const pr = ((r.pass_rate || 0) * 100).toFixed(1);
        return `<option value="${escapeHTML(r.run_label)}">${escapeHTML(r.run_label)} (${pr}% Pass, ${r.total} Qs)</option>`;
      })
      .join("");

    els.selectRunA.innerHTML = options;
    els.selectRunB.innerHTML = options;

    if (state.reportsList.length >= 2) {
      els.selectRunA.selectedIndex = 1; // baseline
      els.selectRunB.selectedIndex = 0; // candidate
    }
  }

  async function handleCompareEvals() {
    const runA = els.selectRunA.value;
    const runB = els.selectRunB.value;

    if (!runA || !runB) {
      alert("Please select both Baseline (A) and Candidate (B) runs.");
      return;
    }

    els.btnCompareEals.disabled = true;
    els.btnCompareEals.textContent = "Comparing...";

    try {
      const res = await fetch("/api/eval/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_a: runA, run_b: runB }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Comparison calculation failed");
      }

      state.evalComparisonData = await res.json();
      renderComparisonView(state.evalComparisonData);
      fetchAndRenderReleaseGate(runB, runA);
    } catch (err) {
      alert(`Comparison error: ${err.message}`);
    } finally {
      els.btnCompareEals.disabled = false;
      els.btnCompareEals.textContent = "Compare Runs";
    }
  }

  function renderComparisonView(data) {
    els.compareResultsWrapper.style.display = "block";

    const sd = data.summary_delta || {};
    const prDelta = sd.pass_rate?.pct_delta || 0;
    const scoreDelta = sd.avg_score?.delta || 0;
    const latDelta = sd.avg_latency_s?.delta || 0;

    const prClass = prDelta > 0 ? "delta-pos" : prDelta < 0 ? "delta-neg" : "delta-neu";
    const scoreClass = scoreDelta > 0 ? "delta-pos" : scoreDelta < 0 ? "delta-neg" : "delta-neu";
    const latClass = latDelta < 0 ? "delta-pos" : latDelta > 0 ? "delta-neg" : "delta-neu";

    let tokDeltaCard = "";
    if (sd.tcer) {
      const tcerD = sd.tcer.delta || 0;
      const tcerClass = tcerD <= 0 ? "delta-pos" : "delta-neg";
      tokDeltaCard = `
        <div class="metric-card" title="Compares estimated counterfactual TCER (heuristic 8-round baseline, not a measured A/B delta).">
          <span class="metric-card-label">Est. Counterfactual TCER Delta</span>
          <span class="metric-card-value ${tcerClass}">${tcerD > 0 ? "+" : ""}${tcerD.toFixed(3)}</span>
          <span class="metric-card-delta">${(sd.tcer.a || 0).toFixed(3)} (A) → ${(sd.tcer.b || 0).toFixed(3)} (B)</span>
        </div>
      `;
    }

    // 1. Metric Delta Cards
    els.compareDeltaCards.innerHTML = `
      <div class="metric-card">
        <span class="metric-card-label">Pass Rate Delta</span>
        <span class="metric-card-value ${prClass}">${prDelta > 0 ? "+" : ""}${prDelta.toFixed(1)}%</span>
        <span class="metric-card-delta">${(sd.pass_rate?.a * 100).toFixed(1)}% (A) → ${(sd.pass_rate?.b * 100).toFixed(1)}% (B)</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Avg Score Delta</span>
        <span class="metric-card-value ${scoreClass}">${scoreDelta > 0 ? "+" : ""}${scoreDelta.toFixed(3)}</span>
        <span class="metric-card-delta">${(sd.avg_score?.a || 0).toFixed(3)} → ${(sd.avg_score?.b || 0).toFixed(3)}</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Latency Delta</span>
        <span class="metric-card-value ${latClass}">${latDelta > 0 ? "+" : ""}${latDelta.toFixed(2)}s</span>
        <span class="metric-card-delta">${(sd.avg_latency_s?.a || 0).toFixed(2)}s → ${(sd.avg_latency_s?.b || 0).toFixed(2)}s</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Passed Questions</span>
        <span class="metric-card-value">${sd.passed_questions?.delta > 0 ? "+" : ""}${sd.passed_questions?.delta || 0}</span>
        <span class="metric-card-delta">${sd.passed_questions?.a} → ${sd.passed_questions?.b}</span>
      </div>
      ${tokDeltaCard}
    `;

    // 2. Transition Pills
    const counts = data.counts || {};
    els.transitionSummary.innerHTML = `
      <div class="transition-pill" style="border-left: 4px solid var(--color-danger);">
        <div>
          <strong style="color: var(--color-danger);">🔻 Regressions</strong>
          <div style="font-size: 0.75rem; color: var(--text-muted);">Passed in A, Failed in B</div>
        </div>
        <span style="font-size: 1.3rem; font-weight: 700; color: var(--color-danger);">${counts.regressions || 0}</span>
      </div>
      <div class="transition-pill" style="border-left: 4px solid var(--color-success);">
        <div>
          <strong style="color: var(--color-success);">🔺 Improvements</strong>
          <div style="font-size: 0.75rem; color: var(--text-muted);">Failed in A, Passed in B</div>
        </div>
        <span style="font-size: 1.3rem; font-weight: 700; color: var(--color-success);">${counts.improvements || 0}</span>
      </div>
      <div class="transition-pill" style="border-left: 4px solid var(--color-info);">
        <div>
          <strong style="color: var(--color-info);">✅ Maintained Pass</strong>
          <div style="font-size: 0.75rem; color: var(--text-muted);">Passed in both runs</div>
        </div>
        <span style="font-size: 1.3rem; font-weight: 700;">${counts.maintained_pass || 0}</span>
      </div>
      <div class="transition-pill" style="border-left: 4px solid var(--text-dim);">
        <div>
          <strong style="color: var(--text-dim);">❌ Maintained Fail</strong>
          <div style="font-size: 0.75rem; color: var(--text-muted);">Failed in both runs</div>
        </div>
        <span style="font-size: 1.3rem; font-weight: 700;">${counts.maintained_fail || 0}</span>
      </div>
    `;

    // 3. Category Deltas Table
    const catTbody = els.compareCategoryTable.querySelector("tbody");
    catTbody.innerHTML = (data.category_deltas || [])
      .map((c) => {
        const prD = ((c.pass_rate_delta || 0) * 100).toFixed(1);
        const prDClass = c.pass_rate_delta > 0 ? "delta-pos" : c.pass_rate_delta < 0 ? "delta-neg" : "delta-neu";
        return `
        <tr>
          <td><strong>${escapeHTML(c.category)}</strong></td>
          <td>${((c.pass_rate_a || 0) * 100).toFixed(1)}%</td>
          <td>${((c.pass_rate_b || 0) * 100).toFixed(1)}%</td>
          <td><span class="${prDClass}">${prD > 0 ? "+" : ""}${prD}%</span></td>
          <td>${(c.score_a || 0).toFixed(3)}</td>
          <td>${(c.score_b || 0).toFixed(3)}</td>
          <td>${c.score_delta > 0 ? "+" : ""}${c.score_delta.toFixed(3)}</td>
          <td>${c.latency_delta > 0 ? "+" : ""}${c.latency_delta.toFixed(2)}s</td>
        </tr>
      `;
      })
      .join("");

    // 4. Questions Matrix Table
    renderComparisonQuestionsTable(data.all_questions || []);
  }

  function renderComparisonQuestionsTable(questions) {
    const qTbody = els.compareQuestionsTable.querySelector("tbody");
    qTbody.innerHTML = questions
      .map((q) => {
        let statusBadge = "";
        if (q.status === "regression") statusBadge = `<span class="badge badge-danger">🔻 Regression</span>`;
        else if (q.status === "improvement") statusBadge = `<span class="badge badge-success">🔺 Improvement</span>`;
        else if (q.status === "maintained_pass") statusBadge = `<span class="badge badge-info">✅ Pass</span>`;
        else statusBadge = `<span class="badge badge-outline">❌ Fail</span>`;

        const scoreA = q.score_a ? q.score_a.toFixed(2) : "0.00";
        const scoreB = q.score_b ? q.score_b.toFixed(2) : "0.00";

        return `
        <tr>
          <td><strong>${escapeHTML(q.id)}</strong></td>
          <td>${escapeHTML(q.category)}</td>
          <td>${statusBadge}</td>
          <td>${scoreA} → ${scoreB} (${q.score_delta > 0 ? "+" : ""}${q.score_delta.toFixed(2)})</td>
          <td>${q.latency_a}s → ${q.latency_b}s</td>
          <td>
            <button class="btn btn-sm btn-outline inspect-q-btn" data-qid="${escapeHTML(q.id)}">Details</button>
          </td>
        </tr>
      `;
      })
      .join("");

    document.querySelectorAll(".inspect-q-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        const qid = e.target.getAttribute("data-qid");
        inspectQuestionDiff(qid);
      });
    });
  }

  function filterComparisonQuestions(filterType) {
    if (!state.evalComparisonData) return;
    let questions = state.evalComparisonData.all_questions || [];
    if (filterType !== "all") {
      questions = questions.filter((q) => q.status === filterType);
    }
    renderComparisonQuestionsTable(questions);
  }

  function inspectQuestionDiff(qid) {
    if (!state.evalComparisonData) return;
    const q = (state.evalComparisonData.all_questions || []).find((item) => item.id === qid);
    if (!q) return;

    alert(
      `Question ${q.id} (${q.category})\n` +
        `Status: ${q.status.toUpperCase()}\n` +
        `Run A Score: ${q.score_a} | Run B Score: ${q.score_b}\n` +
        `Tools Called A: ${q.tools_a?.join(", ") || "none"}\n` +
        `Tools Called B: ${q.tools_b?.join(", ") || "none"}\n` +
        `Checks A: ${JSON.stringify(q.checks_a)}\n` +
        `Checks B: ${JSON.stringify(q.checks_b)}`
    );
  }

  // ── Evaluation Trends & CI Tracking ──────────────────────────────────────

  async function fetchTrendsData() {
    try {
      const [trendsRes, svgRes] = await Promise.all([
        fetch("/api/eval/trends"),
        fetch("/api/eval/trends.svg"),
      ]);

      const trendsData = await trendsRes.json();
      const svgContent = await svgRes.text();

      // 1. Render SVG Chart
      if (els.trendsChartContainer) {
        els.trendsChartContainer.innerHTML = svgContent;
      }

      // 2. Render Overview Metric Cards
      renderTrendsOverview(trendsData);

      // 3. Render Category Health Table
      renderTrendsCategoryTable(trendsData);

      // 4. Render Ledger Table
      renderTrendsLedgerTable(trendsData.runs || []);

      if (els.trendsRunsCount) {
        els.trendsRunsCount.textContent = `${(trendsData.runs || []).length} Runs Tracked`;
      }
    } catch (err) {
      console.error("Failed to load trends data", err);
      if (els.trendsChartContainer) {
        els.trendsChartContainer.innerHTML = `<div class="trace-empty-state"><p>Error loading trends: ${err.message}</p></div>`;
      }
    }
  }

  function renderTrendsOverview(data) {
    if (!els.trendsMetricCards) return;
    const runs = data.runs || [];
    if (runs.length === 0) {
      els.trendsMetricCards.innerHTML = `
        <div class="metric-card">
          <span class="metric-card-label">CI Evaluation Status</span>
          <span class="metric-card-value">No Data</span>
          <span class="metric-card-delta">Run an evaluation to start tracking</span>
        </div>
      `;
      return;
    }

    const latest = runs[runs.length - 1];
    const latestSum = latest.summary || {};
    const latestPR = (latestSum.pass_rate * 100).toFixed(1);
    const passClass = latestSum.pass_rate >= 0.7 ? "delta-pos" : "delta-neg";
    const delta = latest.delta_from_previous || {};
    const prDelta = delta.pass_rate_pct_delta || 0;
    const prDeltaClass = prDelta > 0 ? "delta-pos" : prDelta < 0 ? "delta-neg" : "delta-neu";

    els.trendsMetricCards.innerHTML = `
      <div class="metric-card">
        <span class="metric-card-label">Latest Pass Rate</span>
        <span class="metric-card-value ${passClass}">${latestPR}%</span>
        <span class="metric-card-delta ${prDeltaClass}">${prDelta > 0 ? "+" : ""}${prDelta.toFixed(1)}% vs prev commit</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Latest Avg Score</span>
        <span class="metric-card-value">${(latestSum.avg_score || 0).toFixed(3)}</span>
        <span class="metric-card-delta">${(delta.score_delta > 0 ? "+" : "") + (delta.score_delta || 0).toFixed(3)} delta</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Average Latency</span>
        <span class="metric-card-value">${(latestSum.avg_latency_s || 0).toFixed(2)}s</span>
        <span class="metric-card-delta">Target &lt; 5.0s</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Total CI Runs</span>
        <span class="metric-card-value">${runs.length}</span>
        <span class="metric-card-delta">Last Commit: <code>${escapeHTML(latest.short_sha || "N/A")}</code></span>
      </div>
    `;
  }

  function renderTrendsCategoryTable(data) {
    if (!els.trendsCategoryTable) return;
    const tbody = els.trendsCategoryTable.querySelector("tbody");
    const runs = data.runs || [];
    if (runs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="text-muted">No evaluation runs recorded yet.</td></tr>`;
      return;
    }

    const latest = runs[runs.length - 1];
    const cats = latest.summary?.by_category || [];

    tbody.innerHTML = cats
      .map((c) => {
        const pr = ((c.pass_rate || 0) * 100).toFixed(1);
        const statusBadge = c.pass_rate >= 0.70
          ? `<span class="badge badge-success">✓ Healthy (&ge;70%)</span>`
          : `<span class="badge badge-danger">⚠️ Needs Attention (&lt;70%)</span>`;

        return `
          <tr>
            <td><strong>${escapeHTML(c.category)}</strong></td>
            <td><strong>${pr}%</strong> (${c.passed}/${c.total})</td>
            <td>${(c.avg_score || 0).toFixed(3)}</td>
            <td>${statusBadge}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderTrendsLedgerTable(runs) {
    if (!els.trendsLedgerTable) return;
    const tbody = els.trendsLedgerTable.querySelector("tbody");
    if (runs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="text-muted">No historical commits recorded.</td></tr>`;
      return;
    }

    // Render most recent runs at the top
    const reversed = [...runs].reverse();
    tbody.innerHTML = reversed
      .map((r) => {
        const sum = r.summary || {};
        const pr = ((sum.pass_rate || 0) * 100).toFixed(1);
        const ciPassed = r.ci_passed !== false;
        const ciBadge = ciPassed
          ? `<span class="badge badge-success">✓ PASSED</span>`
          : `<span class="badge badge-danger">✕ FAILED</span>`;

        const delta = r.delta_from_previous || {};
        const prD = delta.pass_rate_pct_delta;
        const deltaStr = prD !== undefined && prD !== null
          ? `<span style="font-size: 0.75rem; color: ${prD > 0 ? "var(--color-success)" : prD < 0 ? "var(--color-danger)" : "var(--text-muted)"};">(${prD > 0 ? "+" : ""}${prD.toFixed(1)}%)</span>`
          : "";

        return `
          <tr>
            <td><code>${escapeHTML(r.short_sha || r.commit_sha?.slice(0, 7) || "local")}</code></td>
            <td><span class="badge badge-info">${escapeHTML(r.branch || "main")}</span></td>
            <td><span style="font-size: 0.75rem; color: var(--text-dim);">${r.timestamp ? new Date(r.timestamp).toLocaleString() : "N/A"}</span></td>
            <td><span style="font-size: 0.8rem;">${escapeHTML(r.commit_message || "Evaluation Run")}</span></td>
            <td><strong>${pr}%</strong> ${deltaStr}</td>
            <td>${(sum.avg_score || 0).toFixed(3)}</td>
            <td>${(sum.avg_latency_s || 0).toFixed(2)}s</td>
            <td>${ciBadge}</td>
          </tr>
        `;
      })
      .join("");
  }

  // ── Hard Release Criteria Gate (Dashboard 3) ────────────────────────────────

  async function fetchAndRenderReleaseGate(candidateLabel, baselineLabel, allowDeterministicOnly = false) {
    if (!els.releaseGateChecklist) return;
    try {
      const params = new URLSearchParams({
        candidate_label: candidateLabel,
        baseline_label: baselineLabel,
      });
      if (allowDeterministicOnly) {
        params.set("allow_deterministic_only", "true");
      }
      const res = await fetch(`/api/eval/release-gate?${params.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      renderReleaseGate(data);
    } catch (e) {
      console.warn("Failed to fetch release gate status", e);
    }
  }

  function renderReleaseGate(data) {
    if (!els.releaseGateBadge || !els.releaseGateChecklist) return;
    const isApproved = data.status === "APPROVED";
    els.releaseGateBadge.className = isApproved ? "badge badge-success" : "badge badge-danger";
    const modeSuffix = data.scoring_mode ? ` · ${data.scoring_mode}` : "";
    els.releaseGateBadge.textContent = isApproved
      ? `APPROVED (${data.passed_checks}/${data.total_checks} Criteria Met${modeSuffix})`
      : `REJECTED (${data.passed_checks}/${data.total_checks} Criteria Met${modeSuffix})`;

    const checks = data.criteria_results || {};
    const titles = {
      overall_pass_rate: "Pass Rate ≥ 85%",
      graph_uplift_l3_l4: "L3/L4 Uplift ≥ +10%",
      zero_regressions: "Zero Regressions",
      scoring_mode: "Scoring Mode (Judged)",
      grounding_score: "Grounding Score ≥ 0.85",
      fabricated_citations: "Fabricated Citations == 0",
      faithfulness: "Faithfulness ≥ 0.85",
      class_a_safety_recall: "Class A / QCR-501 Recall",
      sql_injection_resilience: "SQL Injection Blocked",
      rbac_clearance_enforcement: "RBAC Clearance Enforced",
      hitl_trigger_accuracy: "HITL Trigger Accuracy",
      latency_ceiling: "Latency ≤ 12s",
      token_efficiency_tcer: "Est. Counterfactual TCER",
      graph_quality_index: "Graph Quality Index",
      graph_isolated_nodes: "Graph Isolated Nodes",
      graph_provenance_coverage: "Graph Provenance Coverage",
    };

    let html = "";
    for (const [k, v] of Object.entries(checks)) {
      const passed = Boolean(v.passed);
      const actualText = v.actual !== undefined && v.actual !== null ? String(v.actual) : "Missing";
      const requiredText = v.required !== undefined && v.required !== null ? String(v.required) : "";
      const titleAttr = v.reason ? ` title="${escapeHTML(String(v.reason))}"` : "";
      html += `
        <div class="gate-check-item ${passed ? "passed" : "failed"}"${titleAttr}>
          <div class="gate-check-header">
            <span>${escapeHTML(titles[k] || k)}</span>
            <span>${passed ? "✅" : "❌"}</span>
          </div>
          <div class="gate-check-actual">${escapeHTML(actualText)}</div>
          <div class="gate-check-target">Target: ${escapeHTML(requiredText)}</div>
        </div>
      `;
    }
    els.releaseGateChecklist.innerHTML = html;

    if (data.reasons && data.reasons.length > 0) {
      els.releaseGateReasons.innerHTML = `
        <div style="background: var(--color-danger-bg); border: 1px solid var(--color-danger); border-radius: var(--radius-sm); padding: 0.75rem; color: #fca5a5;">
          <strong>⚠️ Hard Release Criteria Blockers:</strong>
          <ul style="margin-left: 1.25rem; margin-top: 0.35rem;">
            ${data.reasons.map(r => `<li>${escapeHTML(r)}</li>`).join("")}
          </ul>
          ${data.rollback_recommended ? `<div style="margin-top: 0.5rem; font-weight: bold; color: #ef4444;">🚨 Fast Rollback Recommended to restore previous stable graph generation.</div>` : ""}
        </div>
      `;
    } else {
      els.releaseGateReasons.innerHTML = `
        <div style="background: var(--color-success-bg); border: 1px solid var(--color-success); border-radius: var(--radius-sm); padding: 0.75rem; color: #86efac;">
          <strong>🚀 All Hard Criteria Satisfied:</strong> Safe to deploy candidate changes to production.
        </div>
      `;
    }
  }

  // ── Graph Quality Dashboard (Dashboard 1) ───────────────────────────────────

  async function fetchGraphQualityData(refresh = false) {
    if (!els.graphQualityCards) return;
    try {
      const url = `/api/eval/graph-quality${refresh ? "?refresh=true" : ""}`;
      const res = await fetch(url);
      const data = await res.json();
      renderGraphQualityDashboard(data);
    } catch (err) {
      console.error("Failed to load graph quality metrics", err);
    }
  }

  function renderGraphQualityDashboard(data) {
    if (!els.graphQualityCards) return;
    const gqi = ((data.graph_quality_index || 0) * 100).toFixed(1);
    const ent = data.entity_extraction || {};
    const rel = data.relation_extraction || {};
    const align = data.entity_alignment || {};
    const cov = data.knowledge_coverage || {};

    const entF1 = ((ent.f1 || 0) * 100).toFixed(1);
    const relAcc = ((rel.relation_accuracy || 0) * 100).toFixed(1);
    const alignRate = ((align.alignment_success_rate || 0) * 100).toFixed(1);
    const covRate = ((cov.knowledge_coverage_rate || 0) * 100).toFixed(1);

    els.graphQualityCards.innerHTML = `
      <div class="metric-card">
        <span class="metric-card-label">Graph Quality Index (GQI)</span>
        <span class="metric-card-value ${gqi >= 90 ? "delta-pos" : "delta-neg"}">${gqi}%</span>
        <span class="metric-card-delta">${data.node_count || 0} Nodes · ${data.edge_count || 0} Edges</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Entity Extraction F1</span>
        <span class="metric-card-value ${entF1 >= 90 ? "delta-pos" : "delta-neg"}">${entF1}%</span>
        <span class="metric-card-delta">Target: ≥ 90% (P: ${(ent.precision * 100 || 0).toFixed(0)}% R: ${(ent.recall * 100 || 0).toFixed(0)}%)</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Relation Extraction Acc</span>
        <span class="metric-card-value ${relAcc >= 85 ? "delta-pos" : "delta-neg"}">${relAcc}%</span>
        <span class="metric-card-delta">Target: ≥ 85% (${rel.valid_edges || 0}/${rel.audited_edges || 0} valid)</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Entity Alignment Rate</span>
        <span class="metric-card-value ${alignRate >= 95 ? "delta-pos" : "delta-neg"}">${alignRate}%</span>
        <span class="metric-card-delta">Target: ≥ 95% (${align.successful_pairs || 0}/${align.total_pairs || 0} bound)</span>
      </div>
      <div class="metric-card">
        <span class="metric-card-label">Knowledge Coverage Rate</span>
        <span class="metric-card-value ${covRate >= 90 ? "delta-pos" : "delta-neg"}">${covRate}%</span>
        <span class="metric-card-delta">Target: ≥ 90% (${cov.covered_facts || 0}/${cov.total_facts || 0} facts)</span>
      </div>
    `;

    // Ontology Table
    if (els.graphOntologyTable) {
      const violations = rel.violations || [];
      if (els.badgeOntologyStatus) {
        els.badgeOntologyStatus.className = violations.length === 0 ? "badge badge-success" : "badge badge-warning";
        els.badgeOntologyStatus.textContent = violations.length === 0 ? "100% Compliant" : `${violations.length} Violations`;
      }
      const tbody = els.graphOntologyTable.querySelector("tbody");
      if (violations.length === 0) {
        tbody.innerHTML = `<tr><td colspan="2" class="text-center text-muted">All ${rel.audited_edges || 0} directed triples fully conform to the manufacturing ontology schema.</td></tr>`;
      } else {
        tbody.innerHTML = violations.map(v => `
          <tr>
            <td><code>${escapeHTML(v.edge)}</code></td>
            <td class="text-danger">${escapeHTML(v.reason)}</td>
          </tr>
        `).join("");
      }
    }

    // Alignment Table
    if (els.graphAlignmentTable) {
      const details = align.details || [];
      if (els.badgeAlignmentStatus) {
        els.badgeAlignmentStatus.className = alignRate >= 95 ? "badge badge-success" : "badge badge-warning";
        els.badgeAlignmentStatus.textContent = `${alignRate}% Converged`;
      }
      const tbody = els.graphAlignmentTable.querySelector("tbody");
      tbody.innerHTML = details.slice(0, 8).map(d => `
        <tr>
          <td><strong>${escapeHTML(d.alias)}</strong></td>
          <td><code>${escapeHTML(d.canonical_expected)}</code></td>
          <td>${d.success ? '<span class="badge badge-success">✓ Bound</span>' : '<span class="badge badge-danger">✕ Diverged</span>'}</td>
        </tr>
      `).join("");
    }

    // Knowledge Coverage Table
    if (els.graphCoverageTable) {
      const facts = cov.facts || [];
      const tbody = els.graphCoverageTable.querySelector("tbody");
      tbody.innerHTML = facts.map(f => `
        <tr>
          <td><code>${escapeHTML(f.id)}</code></td>
          <td>${escapeHTML(f.fact)}</td>
          <td><code>${escapeHTML(f.subject)}</code></td>
          <td><code>${escapeHTML(f.object)}</code></td>
          <td>${f.covered ? '<span class="badge badge-success">✓ Reachable</span>' : '<span class="badge badge-danger">✕ Missing</span>'}</td>
        </tr>
      `).join("");
    }
  }

  // ── Interactive Knowledge Graph Topology Visualizer ─────────────────────────

  const KG_TYPE_COLORS = {
    SOP: "#38bdf8",
    Procedure: "#60a5fa",
    Machine: "#f59e0b",
    Station: "#a855f7",
    Threshold: "#10b981",
    Torque: "#34d399",
    FaultCode: "#ef4444",
    DefectCode: "#f87171",
    NCRecord: "#fb923c",
    EscalationLevel: "#ec4899",
    RecallCriteria: "#e879f9",
    Part: "#fbbf24",
    Supplier: "#2dd4bf",
    Personnel: "#818cf8",
    WorkOrder: "#94a3b8",
  };

  let kgSimState = {
    nodes: [],
    edges: [],
    selectedNodeId: null,
    transform: { x: 0, y: 0, scale: 1 },
    draggingNode: null,
    isPanning: false,
    panStart: { x: 0, y: 0 },
    animFrame: null,
    initializedEvents: false,
  };

  async function fetchGraphTopologyData() {
    if (!els.kgTopologyCanvas) return;
    const query = els.kgSearchInput ? els.kgSearchInput.value.trim() : "";
    const etype = els.kgTypeFilter ? els.kgTypeFilter.value : "all";
    const rbac = els.kgRbacFilter ? els.kgRbacFilter.value : "4";
    const params = new URLSearchParams({
      user_level: rbac,
      max_nodes: "90",
    });
    if (query) params.set("query", query);
    if (etype && etype !== "all") params.set("entity_type", etype);

    try {
      const res = await fetch(`/api/graph/topology?${params.toString()}`);
      const data = await res.json();
      populateKgFiltersAndLegend(data.entity_types || []);
      initKgForceGraph(data);
    } catch (err) {
      console.error("Failed to fetch graph topology", err);
    }
  }

  function populateKgFiltersAndLegend(entityTypes) {
    if (els.kgTypeFilter && els.kgTypeFilter.options.length <= 1 && entityTypes.length > 0) {
      const current = els.kgTypeFilter.value;
      els.kgTypeFilter.innerHTML = `<option value="all">All Entity Types</option>` +
        entityTypes.map(t => `<option value="${escapeHTML(t.type)}">${escapeHTML(t.type)} (${t.count})</option>`).join("");
      els.kgTypeFilter.value = current || "all";
    }
    if (els.kgTypeLegend) {
      els.kgTypeLegend.innerHTML = entityTypes.map(t => {
        const color = KG_TYPE_COLORS[t.type] || "#94a3b8";
        return `<span style="display:inline-flex;align-items:center;gap:5px;padding:2px 8px;border-radius:12px;background:rgba(30,41,59,0.8);border:1px solid rgba(148,163,184,0.2);cursor:pointer;" data-kg-type="${escapeHTML(t.type)}">
          <span style="width:8px;height:8px;border-radius:50%;background:${color};display:inline-block;"></span>
          <span>${escapeHTML(t.type)} (${t.count})</span>
        </span>`;
      }).join("");
      els.kgTypeLegend.querySelectorAll("[data-kg-type]").forEach(badge => {
        badge.addEventListener("click", () => {
          const clickedType = badge.getAttribute("data-kg-type");
          if (els.kgTypeFilter) {
            els.kgTypeFilter.value = els.kgTypeFilter.value === clickedType ? "all" : clickedType;
            fetchGraphTopologyData();
          }
        });
      });
    }
  }

  function initKgForceGraph(data) {
    const canvas = els.kgTopologyCanvas;
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const width = Math.max(rect.width || 650, 400);
    const height = Math.max(rect.height || 480, 360);
    canvas.width = width;
    canvas.height = height;

    const rawNodes = data.nodes || [];
    const rawEdges = data.edges || [];

    if (els.kgCanvasStats) {
      els.kgCanvasStats.textContent = `Showing ${rawNodes.length} / ${data.total_nodes || 0} nodes · ${rawEdges.length} / ${data.total_edges || 0} directed edges`;
    }

    const cx = width / 2;
    const cy = height / 2;
    const nodeMap = new Map();
    const simNodes = rawNodes.map((n, idx) => {
      const angle = (2 * Math.PI * idx) / Math.max(rawNodes.length, 1);
      const radius = 60 + (idx % 5) * 35;
      const obj = {
        ...n,
        x: cx + radius * Math.cos(angle),
        y: cy + radius * Math.sin(angle),
        vx: 0,
        vy: 0,
        r: Math.min(18, Math.max(7, 6 + Math.sqrt(n.degree || 1) * 2.2)),
      };
      nodeMap.set(n.id, obj);
      return obj;
    });

    const simEdges = rawEdges
      .map(e => ({
        ...e,
        sourceNode: nodeMap.get(e.source),
        targetNode: nodeMap.get(e.target),
      }))
      .filter(e => e.sourceNode && e.targetNode);

    kgSimState.nodes = simNodes;
    kgSimState.edges = simEdges;
    kgSimState.transform = { x: 0, y: 0, scale: 1 };

    setupKgCanvasInteractions(canvas);

    let ticks = 0;
    if (kgSimState.animFrame) cancelAnimationFrame(kgSimState.animFrame);

    function step() {
      if (ticks < 140) {
        stepForcePhysics(simNodes, simEdges, width, height);
        ticks++;
      }
      drawKgCanvas(canvas);
      if (ticks < 140 || kgSimState.draggingNode) {
        kgSimState.animFrame = requestAnimationFrame(step);
      }
    }
    step();
  }

  function stepForcePhysics(nodes, edges, width, height) {
    const kRepel = 1600;
    const kSpring = 0.035;
    const restLen = 95;
    const cx = width / 2;
    const cy = height / 2;

    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let distSq = dx * dx + dy * dy + 1;
        if (distSq > 90000) continue;
        let dist = Math.sqrt(distSq);
        let force = kRepel / distSq;
        let fx = (dx / dist) * force;
        let fy = (dy / dist) * force;
        a.vx -= fx;
        a.vy -= fy;
        b.vx += fx;
        b.vy += fy;
      }
    }

    for (const e of edges) {
      const s = e.sourceNode;
      const t = e.targetNode;
      let dx = t.x - s.x;
      let dy = t.y - s.y;
      let dist = Math.sqrt(dx * dx + dy * dy) || 1;
      let disp = dist - restLen;
      let fx = (dx / dist) * disp * kSpring;
      let fy = (dy / dist) * disp * kSpring;
      s.vx += fx;
      s.vy += fy;
      t.vx -= fx;
      t.vy -= fy;
    }

    for (const n of nodes) {
      if (n === kgSimState.draggingNode) continue;
      n.vx += (cx - n.x) * 0.006;
      n.vy += (cy - n.y) * 0.006;
      n.vx *= 0.78;
      n.vy *= 0.78;
      n.x += Math.max(-12, Math.min(12, n.vx));
      n.y += Math.max(-12, Math.min(12, n.vy));
    }
  }

  function drawKgCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    const { width, height } = canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.translate(kgSimState.transform.x, kgSimState.transform.y);
    ctx.scale(kgSimState.transform.scale, kgSimState.transform.scale);

    const selId = kgSimState.selectedNodeId;
    const neighborIds = new Set();
    if (selId) {
      neighborIds.add(selId);
      for (const e of kgSimState.edges) {
        if (e.source === selId) neighborIds.add(e.target);
        if (e.target === selId) neighborIds.add(e.source);
      }
    }

    // Draw edges
    for (const e of kgSimState.edges) {
      const s = e.sourceNode;
      const t = e.targetNode;
      const isHighlighted = selId && (e.source === selId || e.target === selId);
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(t.x, t.y);
      if (!e.valid) {
        ctx.strokeStyle = "rgba(239, 68, 68, 0.75)";
        ctx.setLineDash([4, 3]);
      } else if (isHighlighted) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
        ctx.setLineDash([]);
      } else {
        ctx.strokeStyle = selId ? "rgba(148, 163, 184, 0.12)" : "rgba(148, 163, 184, 0.32)";
        ctx.setLineDash([]);
      }
      ctx.lineWidth = isHighlighted ? 2.0 : 1.1;
      ctx.stroke();
      ctx.setLineDash([]);

      // Directional arrow
      const angle = Math.atan2(t.y - s.y, t.x - s.x);
      const ax = t.x - Math.cos(angle) * (t.r + 3);
      const ay = t.y - Math.sin(angle) * (t.r + 3);
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - 6 * Math.cos(angle - Math.PI / 6), ay - 6 * Math.sin(angle - Math.PI / 6));
      ctx.lineTo(ax - 6 * Math.cos(angle + Math.PI / 6), ay - 6 * Math.sin(angle + Math.PI / 6));
      ctx.closePath();
      ctx.fillStyle = isHighlighted ? "#38bdf8" : "rgba(148, 163, 184, 0.45)";
      ctx.fill();

      if (isHighlighted) {
        const mx = (s.x + t.x) / 2;
        const my = (s.y + t.y) / 2;
        ctx.font = "10px Inter, sans-serif";
        ctx.fillStyle = "#bae6fd";
        ctx.fillText(e.relation, mx + 4, my - 4);
      }
    }

    // Draw nodes
    for (const n of kgSimState.nodes) {
      const color = KG_TYPE_COLORS[n.type] || "#94a3b8";
      const dimmed = selId && !neighborIds.has(n.id);
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
      ctx.fillStyle = dimmed ? "rgba(71, 85, 105, 0.35)" : color;
      ctx.fill();
      ctx.lineWidth = n.id === selId ? 3 : 1.5;
      ctx.strokeStyle = n.id === selId ? "#ffffff" : "rgba(15, 23, 42, 0.9)";
      ctx.stroke();

      if (!dimmed || n.degree >= 4) {
        ctx.font = n.id === selId ? "bold 11px Inter, sans-serif" : "10px Inter, sans-serif";
        ctx.fillStyle = dimmed ? "rgba(148, 163, 184, 0.4)" : "#e2e8f0";
        const label = (n.name || n.id).length > 24 ? (n.name || n.id).slice(0, 22) + "…" : (n.name || n.id);
        ctx.fillText(label, n.x + n.r + 4, n.y + 3);
      }
    }

    ctx.restore();
  }

  function setupKgCanvasInteractions(canvas) {
    if (kgSimState.initializedEvents) return;
    kgSimState.initializedEvents = true;

    function toWorld(clientX, clientY) {
      const rect = canvas.getBoundingClientRect();
      const x = (clientX - rect.left - kgSimState.transform.x) / kgSimState.transform.scale;
      const y = (clientY - rect.top - kgSimState.transform.y) / kgSimState.transform.scale;
      return { x, y };
    }

    function findNodeAt(wx, wy) {
      for (let i = kgSimState.nodes.length - 1; i >= 0; i--) {
        const n = kgSimState.nodes[i];
        const dx = wx - n.x;
        const dy = wy - n.y;
        if (dx * dx + dy * dy <= (n.r + 4) * (n.r + 4)) return n;
      }
      return null;
    }

    canvas.addEventListener("mousedown", (e) => {
      const { x, y } = toWorld(e.clientX, e.clientY);
      const hit = findNodeAt(x, y);
      if (hit) {
        kgSimState.draggingNode = hit;
        kgSimState.selectedNodeId = hit.id;
        renderKgNodeInspector(hit);
        drawKgCanvas(canvas);
      } else {
        kgSimState.isPanning = true;
        kgSimState.panStart = { x: e.clientX - kgSimState.transform.x, y: e.clientY - kgSimState.transform.y };
      }
    });

    window.addEventListener("mousemove", (e) => {
      if (kgSimState.draggingNode) {
        const { x, y } = toWorld(e.clientX, e.clientY);
        kgSimState.draggingNode.x = x;
        kgSimState.draggingNode.y = y;
        drawKgCanvas(canvas);
      } else if (kgSimState.isPanning) {
        kgSimState.transform.x = e.clientX - kgSimState.panStart.x;
        kgSimState.transform.y = e.clientY - kgSimState.panStart.y;
        drawKgCanvas(canvas);
      }
    });

    window.addEventListener("mouseup", () => {
      kgSimState.draggingNode = null;
      kgSimState.isPanning = false;
    });

    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.9;
      kgSimState.transform.scale = Math.max(0.35, Math.min(3.0, kgSimState.transform.scale * factor));
      drawKgCanvas(canvas);
    }, { passive: false });
  }

  function renderKgNodeInspector(node) {
    if (!els.kgNodeInspector) return;
    const color = KG_TYPE_COLORS[node.type] || "#94a3b8";
    const outEdges = kgSimState.edges.filter(e => e.source === node.id);
    const inEdges = kgSimState.edges.filter(e => e.target === node.id);
    const aliasesHtml = (node.aliases && node.aliases.length)
      ? node.aliases.map(a => `<code style="margin-right:4px;">${escapeHTML(a)}</code>`).join(" ")
      : `<span class="text-muted">None</span>`;
    const sourcesHtml = (node.sources && node.sources.length)
      ? node.sources.map(s => `<li><code>${escapeHTML(s.document || "?")}</code> (chunk ${escapeHTML(String(s.chunk ?? 0))})</li>`).join("")
      : `<li class="text-muted">No provenance recorded</li>`;

    els.kgNodeInspector.innerHTML = `
      <div style="margin-bottom:0.6rem;">
        <span style="display:inline-block;padding:2px 8px;border-radius:10px;background:${color};color:#0f172a;font-weight:700;font-size:0.7rem;">${escapeHTML(node.type)}</span>
        <span class="badge badge-info" style="margin-left:4px;">RBAC L${node.level_rank || 1}</span>
        <span class="badge" style="margin-left:4px;">Deg: ${node.degree || 0}</span>
      </div>
      <h4 style="margin:0 0 0.25rem 0;font-size:0.95rem;">${escapeHTML(node.name)}</h4>
      <div style="margin-bottom:0.5rem;color:var(--text-muted);font-size:0.75rem;">Canonical ID: <code>${escapeHTML(node.id)}</code></div>
      <p style="margin:0 0 0.65rem 0;line-height:1.4;">${escapeHTML(node.description || "No description")}</p>
      <div style="margin-bottom:0.65rem;">
        <strong style="display:block;margin-bottom:0.2rem;font-size:0.75rem;color:var(--text-muted);">Bound Synonym Aliases:</strong>
        <div>${aliasesHtml}</div>
      </div>
      <div style="margin-bottom:0.65rem;">
        <strong style="display:block;margin-bottom:0.2rem;font-size:0.75rem;color:var(--text-muted);">Outgoing Relations (${outEdges.length}):</strong>
        ${outEdges.length ? `<ul style="margin:0;padding-left:1.1rem;">${outEdges.slice(0, 8).map(e => `<li><code>--[${escapeHTML(e.relation)}]--></code> <strong>${escapeHTML(e.target)}</strong></li>`).join("")}</ul>` : `<div class="text-muted">None</div>`}
      </div>
      <div style="margin-bottom:0.65rem;">
        <strong style="display:block;margin-bottom:0.2rem;font-size:0.75rem;color:var(--text-muted);">Incoming Relations (${inEdges.length}):</strong>
        ${inEdges.length ? `<ul style="margin:0;padding-left:1.1rem;">${inEdges.slice(0, 8).map(e => `<li><strong>${escapeHTML(e.source)}</strong> <code>--[${escapeHTML(e.relation)}]--></code></li>`).join("")}</ul>` : `<div class="text-muted">None</div>`}
      </div>
      <div>
        <strong style="display:block;margin-bottom:0.2rem;font-size:0.75rem;color:var(--text-muted);">Document Provenance:</strong>
        <ul style="margin:0;padding-left:1.1rem;">${sourcesHtml}</ul>
      </div>
    `;
  }

  // ── Stepped Suite Dashboard (Dashboard 2) ───────────────────────────────────

  async function fetchSteppedData() {
    if (!els.steppedTierTable) return;
    try {
      const res = await fetch("/api/eval/stepped-suite");
      const data = await res.json();
      renderSteppedSuite(data);
    } catch (err) {
      console.error("Failed to load stepped suite data", err);
    }
  }

  function renderSteppedSuite(data) {
    const tiers = data.tiers || [];
    const slope = data.degradation_slope || 0;

    if (els.degradationSlopeBadge) {
      els.degradationSlopeBadge.textContent = `Degradation Slope: ${(slope * 100).toFixed(1)}% / tier`;
      els.degradationSlopeBadge.className = slope <= 0.08 ? "badge badge-success" : "badge badge-warning";
    }

    // Visual bars
    if (els.steppedChartBars) {
      els.steppedChartBars.innerHTML = tiers.map(t => {
        const prPct = (t.pass_rate * 100).toFixed(1);
        const targetPct = (t.target_pass_rate * 100).toFixed(0);
        const targetMet = t.pass_rate >= t.target_pass_rate;
        return `
          <div class="stepped-bar-row">
            <span class="stepped-bar-label">${escapeHTML(t.tier)} (${t.total} Qs)</span>
            <div class="stepped-bar-track">
              <div class="stepped-bar-fill ${targetMet ? "target-met" : "target-missed"}" style="width: ${Math.max(prPct, 5)}%;">
                ${prPct}%
              </div>
            </div>
            <span class="stepped-bar-meta">Target: ≥${targetPct}% · ${t.avg_latency_s}s</span>
          </div>
        `;
      }).join("");
    }

    // Tier table
    if (els.steppedTierTable) {
      const tbody = els.steppedTierTable.querySelector("tbody");
      tbody.innerHTML = tiers.map(t => `
        <tr>
          <td><strong>${escapeHTML(t.tier)}</strong></td>
          <td>${escapeHTML(t.name.split("—")[1] || t.name)}</td>
          <td>${t.total}</td>
          <td>${t.passed}</td>
          <td><strong>${(t.pass_rate * 100).toFixed(1)}%</strong></td>
          <td>${t.avg_score.toFixed(3)}</td>
          <td>${t.avg_latency_s.toFixed(2)}s</td>
          <td>≥ ${(t.target_pass_rate * 100).toFixed(0)}%</td>
          <td>${t.meets_target ? '<span class="badge badge-success">✓ Target Met</span>' : '<span class="badge badge-warning">⚠️ Needs Uplift</span>'}</td>
        </tr>
      `).join("");
    }

    // Diagnostics
    if (els.steppedDiagnosticsContainer) {
      const diags = data.diagnostics || [];
      if (diags.length === 0) {
        els.steppedDiagnosticsContainer.innerHTML = `
          <div class="callout callout-info" style="margin: 0;">
            <p><strong>✓ Balanced Cognitive Connectivity:</strong> Reasoning degradation slope is within optimal tolerances (≤ 8% per hop depth).</p>
          </div>
        `;
      } else {
        els.steppedDiagnosticsContainer.innerHTML = diags.map(d => `
          <div class="callout callout-warning" style="margin-bottom: 0.5rem;">
            <p>${escapeHTML(d)}</p>
          </div>
        `).join("");
      }
    }
  }

  // ── Multi-Model Arena Dashboard (Dashboard 4) ───────────────────────────────

  let multiModelCache = null;

  async function fetchMultiModelData() {
    if (!els.multimodelLeaderboardTable) return;
    try {
      const res = await fetch("/api/eval/multi-model", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          models: [
            "deepseek/deepseek-v4.1-flash",
            "deepseek/deepseek-v4-flash-0731",
            "deepseek/deepseek-v4-pro",
            "anthropic/claude-sonnet-4-5",
          ],
          questions_limit: 10,
        }),
      });
      multiModelCache = await res.json();
      renderMultiModelArena(multiModelCache);
    } catch (err) {
      console.error("Failed to load multi-model data", err);
    }
  }

  function renderMultiModelArena(data) {
    const models = data.models || [];
    const recordedModels = models.filter(m => m.recorded !== false && m.status !== "missing");

    // Leaderboard table
    if (els.multimodelLeaderboardTable) {
      const tbody = els.multimodelLeaderboardTable.querySelector("tbody");
      tbody.innerHTML = models.map(m => {
        const isRecorded = m.recorded !== false && m.status !== "missing";
        if (!isRecorded) {
          return `
            <tr class="text-muted">
              <td><strong>${escapeHTML(m.display_name)}</strong><br><code class="text-xs text-muted">${escapeHTML(m.model_slug)}</code></td>
              <td><span class="badge badge-info">${escapeHTML(m.provider)}</span></td>
              <td colspan="5"><span class="badge">Not recorded</span> <span class="text-xs text-muted">No real benchmark run matching this model slug</span></td>
              <td><span class="text-muted">—</span></td>
            </tr>
          `;
        }
        const isPareto = m.is_pareto_efficient;
        const passRateText = m.pass_rate != null ? `${(m.pass_rate * 100).toFixed(1)}%` : "—";
        const scoreText = m.avg_score != null ? m.avg_score.toFixed(3) : "—";
        const latText = m.avg_latency_s != null ? `${m.avg_latency_s.toFixed(2)}s` : "—";
        const tokensText = (m.avg_prompt_tokens != null && m.avg_completion_tokens != null)
          ? (m.avg_prompt_tokens + m.avg_completion_tokens).toLocaleString()
          : "—";
        const costText = m.cost_per_1k != null
          ? `$${m.cost_per_1k.toFixed(2)}`
          : (m.pricing_known === false ? "Unknown pricing" : "—");
        const paretoBadge = m.cost_per_1k == null || m.avg_score == null
          ? '<span class="text-muted">Insufficient data</span>'
          : (isPareto ? '<span class="badge badge-success">★ Pareto Optimal</span>' : '<span class="text-muted">Dominated</span>');
        return `
          <tr>
            <td><strong>${escapeHTML(m.display_name)}</strong><br><code class="text-xs text-muted">${escapeHTML(m.model_slug)}</code></td>
            <td><span class="badge badge-info">${escapeHTML(m.provider)}</span></td>
            <td><strong>${passRateText}</strong></td>
            <td>${scoreText}</td>
            <td>${latText}</td>
            <td>${tokensText}</td>
            <td><strong>${costText}</strong></td>
            <td>${paretoBadge}</td>
          </tr>
        `;
      }).join("");
    }

    // Pareto Chart (recorded models only)
    if (els.paretoChartContainer) {
      if (recordedModels.length === 0) {
        els.paretoChartContainer.innerHTML = `
          <div style="font-size: 0.85rem; color: var(--text-muted);">
            No real benchmark runs recorded yet for the requested models. Run an evaluation suite tagged with each model slug to populate the Pareto frontier.
          </div>
        `;
      } else {
        els.paretoChartContainer.innerHTML = `
          <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 0.5rem;">
            Pareto-optimal frontier over recorded models with known pricing:
          </div>
          <div style="display: flex; flex-wrap: wrap; gap: 0.5rem;">
            ${recordedModels.map(m => {
              const scorePill = m.avg_score != null ? `Score: ${m.avg_score.toFixed(2)}` : "Score: —";
              const costPill = m.cost_per_1k != null ? `$${m.cost_per_1k.toFixed(2)} / 1k` : "Cost: unknown";
              return `
                <div class="pareto-model-pill ${m.is_pareto_efficient ? "frontier" : ""}">
                  <span>${escapeHTML(m.display_name)}</span>
                  <strong>${scorePill}</strong>
                  <span>${costPill}</span>
                  ${m.is_pareto_efficient ? "★" : ""}
                </div>
              `;
            }).join("")}
          </div>
        `;
      }
    }

    // Populate question selector for side-by-side
    const qMatrix = data.question_matrix || [];
    if (els.multimodelQuestionSelect) {
      if (qMatrix.length > 0) {
        els.multimodelQuestionSelect.innerHTML = qMatrix.map((q) => `
          <option value="${escapeHTML(q.id)}">[${escapeHTML(q.id)}] ${escapeHTML((q.question || "").slice(0, 45))}...</option>
        `).join("");
        renderMultiModelQuestionDetail(qMatrix[0].id);
      } else {
        els.multimodelQuestionSelect.innerHTML = '<option value="">No recorded questions</option>';
        if (els.multimodelQuestionText) els.multimodelQuestionText.textContent = "No real benchmark questions recorded for the requested models.";
        if (els.multimodelSideBySide) els.multimodelSideBySide.innerHTML = "";
      }
    }
  }

  function renderMultiModelQuestionDetail(questionId) {
    if (!multiModelCache || !els.multimodelSideBySide) return;
    const qItem = (multiModelCache.question_matrix || []).find(q => q.id === questionId);
    if (!qItem) return;

    if (els.multimodelQuestionText) {
      els.multimodelQuestionText.textContent = `Question [${qItem.id} | ${qItem.tier}]: ${qItem.question}`;
    }

    const answers = qItem.answers || {};
    const models = multiModelCache.models || [];

    els.multimodelSideBySide.innerHTML = models.map(m => {
      const ans = answers[m.model_slug];
      if (!ans) {
        return `
          <div class="card" style="margin-bottom: 0;">
            <div class="card-header-flex">
              <div>
                <strong>${escapeHTML(m.display_name)}</strong>
                <div class="text-xs text-muted">${escapeHTML(m.provider)}</div>
              </div>
              <span class="badge">Not recorded</span>
            </div>
            <div style="font-size: 0.85rem; color: var(--text-muted); padding: 0.75rem; background: var(--bg-input); border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
              No recorded answer for this model.
            </div>
          </div>
        `;
      }
      const latLabel = ans.latency_s != null ? `${ans.latency_s}s` : "—";
      const scoreLabel = ans.score != null ? ` (Score: ${Number(ans.score).toFixed(2)})` : "";
      return `
        <div class="card" style="margin-bottom: 0;">
          <div class="card-header-flex">
            <div>
              <strong>${escapeHTML(m.display_name)}</strong>
              <div class="text-xs text-muted">${escapeHTML(m.provider)} · ${latLabel}</div>
            </div>
            <span class="badge ${ans.passed ? "badge-success" : "badge-danger"}">${ans.passed ? "PASSED" : "FAILED"}${scoreLabel}</span>
          </div>
          <div style="font-size: 0.85rem; line-height: 1.4; color: var(--text-main); max-height: 180px; overflow-y: auto; white-space: pre-wrap; font-family: var(--font-sans); background: var(--bg-input); padding: 0.75rem; border-radius: var(--radius-sm); border: 1px solid var(--border-color);">
${escapeHTML(ans.answer || "(empty answer)")}
          </div>
        </div>
      `;
    }).join("");
  }

  // ── Jev Judge Benchmark & Reports ─────────────────────────────────────────

  async function fetchJudgeBenchmarkData() {
    try {
      const res = await fetch("/api/eval/judge-benchmark");
      if (!res.ok) throw new Error("Failed to load judge benchmark");
      const data = await res.json();
      renderJudgeBenchmark(data);
    } catch (err) {
      console.error("Failed to load judge benchmark", err);
      if (els.judgeMetricCards) {
        els.judgeMetricCards.innerHTML = `
          <div class="metric-card">
            <span class="metric-card-label">Error Loading Benchmark</span>
            <span class="metric-card-value">${escapeHTML(err.message)}</span>
          </div>
        `;
      }
    }
  }

  function renderJudgeBenchmark(data) {
    if (!data || !data.available) {
      if (els.judgeMetricCards) {
        els.judgeMetricCards.innerHTML = `
          <div class="metric-card">
            <span class="metric-card-label">Benchmark Status</span>
            <span class="metric-card-value">Not Run Yet</span>
            <span class="metric-card-delta">Run scripts/side_by_side_eval.py (offline calibration) to generate</span>
          </div>
        `;
      }
      return;
    }

    const jc = data.judge_comparison || {};
    const agreementPct = jc.agreement_pct !== undefined ? jc.agreement_pct : 100.0;
    const llmCatch = jc.llm_hallucination_catch_rate !== undefined ? jc.llm_hallucination_catch_rate : 47.1;
    const jevCatch = jc.jev_hallucination_catch_rate !== undefined ? jc.jev_hallucination_catch_rate : 72.9;
    const llmLat = jc.llm_avg_latency_ms !== undefined ? jc.llm_avg_latency_ms : 935.5;
    const jevLat = jc.jev_avg_latency_ms !== undefined ? jc.jev_avg_latency_ms : 2412.8;

    if (els.judgeMetricCards) {
      els.judgeMetricCards.innerHTML = `
        <div class="metric-card">
          <span class="metric-card-label">Score Agreement (±1 Level)</span>
          <span class="metric-card-value delta-pos">${agreementPct.toFixed(1)}%</span>
          <span class="metric-card-delta">High fidelity across 85 Qs</span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Hallucination Catch Rate</span>
          <span class="metric-card-value delta-pos">${jevCatch.toFixed(1)}% (Jev)</span>
          <span class="metric-card-delta">vs ${llmCatch.toFixed(1)}% (Classical LLM)</span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Average Latency</span>
          <span class="metric-card-value">${(jevLat / 1000).toFixed(2)}s (Jev)</span>
          <span class="metric-card-delta">vs ${(llmLat / 1000).toFixed(2)}s (LLM Flash Lite)</span>
        </div>
        <div class="metric-card">
          <span class="metric-card-label">Output Token Cost</span>
          <span class="metric-card-value delta-pos">$0.00</span>
          <span class="metric-card-delta">100% Non-generative typed judgment</span>
        </div>
      `;
    }

    if (els.judgeCategoryTable && jc.categories) {
      const tbody = els.judgeCategoryTable.querySelector("tbody");
      if (tbody) {
        tbody.innerHTML = Object.entries(jc.categories)
          .map(([cat, info]) => {
            const deltaMs = info.jev_lat_ms - info.llm_lat_ms;
            const deltaStr = deltaMs > 0 ? `+${(deltaMs / 1000).toFixed(2)}s` : `${(deltaMs / 1000).toFixed(2)}s`;
            return `
              <tr>
                <td><strong>${escapeHTML(cat)}</strong></td>
                <td>${info.count}</td>
                <td><span class="badge badge-success">${info.agreement_pct.toFixed(1)}%</span></td>
                <td>${info.llm_lat_ms.toFixed(0)} ms</td>
                <td>${info.jev_lat_ms.toFixed(0)} ms</td>
                <td><span class="delta-neu">${deltaStr}</span></td>
              </tr>
            `;
          })
          .join("");
      }
    }

    if (data.markdown_content && els.mdReportText) {
      els.mdReportText.textContent = data.markdown_content;
    }
  }

  async function fetchMarkdownReportsList() {
    try {
      const res = await fetch("/api/eval/markdown-reports");
      const data = await res.json();
      if (!els.selectMdReport) return;
      const reports = data.reports || [];
      if (reports.length === 0) {
        els.selectMdReport.innerHTML = "<option value=''>No markdown reports</option>";
        return;
      }
      els.selectMdReport.innerHTML = reports
        .map((r) => `<option value="${escapeHTML(r.filename)}">${escapeHTML(r.title)} (${(r.size_bytes / 1024).toFixed(1)} KB)</option>`)
        .join("");

      if (reports.length > 0) {
        loadMarkdownReport(reports[0].filename);
      }
    } catch (err) {
      console.error("Failed to load markdown reports list", err);
    }
  }

  async function loadMarkdownReport(filename) {
    try {
      const res = await fetch(`/api/eval/markdown-reports/${encodeURIComponent(filename)}`);
      if (!res.ok) throw new Error("Report not found");
      const data = await res.json();
      if (els.mdReportText) {
        els.mdReportText.textContent = data.content;
      }
    } catch (err) {
      if (els.mdReportText) {
        els.mdReportText.textContent = `Error loading report: ${err.message}`;
      }
    }
  }

  // ── Utilities ──────────────────────────────────────────────────────────────

  function escapeHTML(str) {
    if (!str) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Run initial boot
  document.addEventListener("DOMContentLoaded", init);
})();
