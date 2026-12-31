"""CI evaluation tracker, historical ledger, and trend visualization engine.

Tracks evaluation results over commits/time, detects performance regressions in CI,
and generates trend visualizations (SVG / HTML / JSON) and GitHub Actions summaries.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger("enterprise_agent.evaluation.ci_tracker")

DEFAULT_HISTORY_PATH = "reports/eval/history.json"
DEFAULT_REPORTS_DIR = "reports/eval"
DEFAULT_PASS_THRESHOLD = 0.70


def get_git_metadata() -> dict[str, str]:
    """Retrieve git metadata (commit hash, branch, author, commit message, timestamp).

    Supports standard local git repositories as well as CI environment variables
    (GitHub Actions, GitLab CI, CircleCI, etc.).
    """
    # 1. Check CI environment variables first
    commit_sha = (
        os.getenv("GITHUB_SHA")
        or os.getenv("CI_COMMIT_SHA")
        or os.getenv("GIT_COMMIT")
        or ""
    )
    branch = (
        os.getenv("GITHUB_REF_NAME")
        or os.getenv("CI_COMMIT_REF_NAME")
        or os.getenv("GIT_BRANCH")
        or ""
    )
    author = (
        os.getenv("GITHUB_ACTOR")
        or os.getenv("CI_COMMIT_AUTHOR")
        or os.getenv("GIT_AUTHOR_NAME")
        or ""
    )

    # 2. Try git CLI if in a git repo
    try:
        if not commit_sha:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            commit_sha = res.stdout.strip()

        if not branch:
            res = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            branch = res.stdout.strip()

        commit_msg = ""
        try:
            res = subprocess.run(
                ["git", "log", "-1", "--pretty=%B"],
                capture_output=True,
                text=True,
                check=True,
            )
            commit_msg = res.stdout.strip().split("\n")[0]
        except Exception:
            commit_msg = "Automated evaluation run"

        if not author:
            try:
                res = subprocess.run(
                    ["git", "log", "-1", "--pretty=%an"],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                author = res.stdout.strip()
            except Exception:
                author = "Enterprise Agent CI"

    except Exception as exc:
        logger.debug("Git metadata extraction fallback: %s", exc)
        commit_sha = commit_sha or "local-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        branch = branch or "main"
        author = author or "Local User"
        commit_msg = "Evaluation run"

    short_sha = commit_sha[:7] if len(commit_sha) >= 7 else commit_sha
    return {
        "commit_sha": commit_sha,
        "short_sha": short_sha,
        "branch": branch,
        "author": author,
        "commit_message": commit_msg,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def load_history(history_file: str = DEFAULT_HISTORY_PATH) -> list[dict[str, Any]]:
    """Load historical evaluation ledger."""
    path = Path(history_file)
    if not path.exists():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and "runs" in data:
                return data["runs"]
            return []
    except Exception as exc:
        logger.warning("Failed to parse history ledger %s: %s", path, exc)
        return []


def save_history(history: list[dict[str, Any]], history_file: str = DEFAULT_HISTORY_PATH) -> Path:
    """Persist historical evaluation ledger."""
    path = Path(history_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return path


def record_eval_run(
    report_data: dict[str, Any],
    history_file: str = DEFAULT_HISTORY_PATH,
    custom_git_meta: dict[str, str] | None = None,
    threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict[str, Any]:
    """Record an evaluation run into the persistent history ledger with commit tracking and deltas."""
    history = load_history(history_file)
    git_meta = custom_git_meta or get_git_metadata()

    summary = report_data.get("summary", {})
    run_label = report_data.get("run_label") or git_meta.get("short_sha")

    pass_rate = float(summary.get("pass_rate", 0.0))
    avg_score = float(summary.get("avg_score", 0.0))
    avg_latency = float(summary.get("avg_latency_s", 0.0))
    total = int(summary.get("total", len(report_data.get("results", []))))
    passed = int(summary.get("passed", 0))

    # Calculate delta against the previous recorded run
    token_summary = report_data.get("token_summary") or summary.get("token_summary")
    model_name = report_data.get("model_name") or summary.get("model_name")
    scoring_mode = (
        report_data.get("scoring_mode")
        or summary.get("scoring_mode")
        or "deterministic_only"
    )
    deepeval_summary = report_data.get("deepeval_summary") or summary.get("deepeval_summary")
    grounding_summary = report_data.get("grounding_summary") or summary.get("grounding")
    pillars = report_data.get("pillars") or summary.get("pillars")

    raw_p50 = report_data.get("latency_p50_s")
    if raw_p50 is None:
        raw_p50 = summary.get("latency_p50_s")
    latency_p50_s = round(float(raw_p50), 3) if raw_p50 is not None else None

    raw_p95 = report_data.get("latency_p95_s")
    if raw_p95 is None:
        raw_p95 = summary.get("latency_p95_s")
    latency_p95_s = round(float(raw_p95), 3) if raw_p95 is not None else None

    deterministic_pass_rate = summary.get("deterministic_pass_rate")
    quality_pass_rate = (
        None if scoring_mode == "deterministic_only" else summary.get("quality_pass_rate")
    )

    delta: dict[str, Any] = {
        "pass_rate_delta": 0.0,
        "score_delta": 0.0,
        "latency_delta": 0.0,
        "previous_commit": None,
    }
    if history:
        prev = history[-1]
        prev_sum = prev.get("summary", {})
        prev_pr = float(prev_sum.get("pass_rate", 0.0))
        prev_score = float(prev_sum.get("avg_score", 0.0))
        prev_lat = float(prev_sum.get("avg_latency_s", 0.0))

        delta = {
            "pass_rate_delta": round(pass_rate - prev_pr, 3),
            "pass_rate_pct_delta": round((pass_rate - prev_pr) * 100, 1),
            "score_delta": round(avg_score - prev_score, 3),
            "latency_delta": round(avg_latency - prev_lat, 2),
            "previous_commit": prev.get("commit_sha", "")[:7],
            "previous_run_label": prev.get("run_label", ""),
        }
        prev_tok = prev.get("token_summary") or prev_sum.get("token_summary") or {}
        if prev_tok and token_summary:
            delta["tcer_delta"] = round(float(token_summary.get("avg_tcer", 0.0)) - float(prev_tok.get("avg_tcer", 0.0)), 3)
            delta["cost_per_query_delta"] = round(float(token_summary.get("avg_cost_per_query_usd", 0.0)) - float(prev_tok.get("avg_cost_per_query_usd", 0.0)), 6)

        prev_p95 = prev.get("latency_p95_s")
        if prev_p95 is None:
            prev_p95 = prev_sum.get("latency_p95_s")
        if prev_p95 is not None and latency_p95_s is not None:
            delta["latency_p95_delta"] = round(latency_p95_s - float(prev_p95), 3)

        prev_grounding = prev.get("grounding_summary") or prev_sum.get("grounding") or {}
        if (
            grounding_summary
            and prev_grounding
            and grounding_summary.get("avg_grounding_score") is not None
            and prev_grounding.get("avg_grounding_score") is not None
        ):
            delta["grounding_score_delta"] = round(
                float(grounding_summary["avg_grounding_score"]) - float(prev_grounding["avg_grounding_score"]),
                3,
            )

        prev_de = prev.get("deepeval_summary") or prev_sum.get("deepeval_summary") or {}
        if (
            deepeval_summary
            and prev_de
            and deepeval_summary.get("avg_faithfulness") is not None
            and prev_de.get("avg_faithfulness") is not None
        ):
            delta["faithfulness_delta"] = round(
                float(deepeval_summary["avg_faithfulness"]) - float(prev_de["avg_faithfulness"]),
                4,
            )
        if (
            deepeval_summary
            and prev_de
            and deepeval_summary.get("avg_manufacturing_quality") is not None
            and prev_de.get("avg_manufacturing_quality") is not None
        ):
            delta["manufacturing_quality_delta"] = round(
                float(deepeval_summary["avg_manufacturing_quality"])
                - float(prev_de["avg_manufacturing_quality"]),
                4,
            )

    entry = {
        "id": f"eval_{git_meta['short_sha']}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
        "run_label": run_label,
        "model_name": model_name,
        "scoring_mode": scoring_mode,
        "timestamp": git_meta["timestamp"],
        "commit_sha": git_meta["commit_sha"],
        "short_sha": git_meta["short_sha"],
        "branch": git_meta["branch"],
        "author": git_meta["author"],
        "commit_message": git_meta["commit_message"],
        "ci_passed": pass_rate >= threshold,
        "threshold": threshold,
        "latency_p50_s": latency_p50_s,
        "latency_p95_s": latency_p95_s,
        "token_summary": token_summary,
        "deepeval_summary": deepeval_summary,
        "grounding_summary": grounding_summary,
        "pillars": pillars,
        "summary": {
            "total": total,
            "passed": passed,
            "pass_rate": pass_rate,
            "deterministic_pass_rate": deterministic_pass_rate,
            "quality_pass_rate": quality_pass_rate,
            "scoring_mode": scoring_mode,
            "avg_score": avg_score,
            "avg_latency_s": avg_latency,
            "latency_p50_s": latency_p50_s,
            "latency_p95_s": latency_p95_s,
            "model_name": model_name,
            "token_summary": token_summary,
            "by_category": summary.get("by_category", []),
            "by_tier": summary.get("by_tier", []),
            "grounding": grounding_summary,
            "deepeval_summary": deepeval_summary,
            "pillars": pillars,
            "stepped_summary": report_data.get("stepped_summary") or summary.get("stepped_summary"),
        },
        "delta_from_previous": delta,
    }

    history.append(entry)
    save_history(history, history_file)
    logger.info("Recorded evaluation run %s (Commit: %s, Pass Rate: %.1f%%)", run_label, git_meta['short_sha'], pass_rate * 100)
    return entry


def _opt_float(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    return int(val)


def get_trend_series(history_file: str = DEFAULT_HISTORY_PATH) -> dict[str, Any]:
    """Format historical ledger into time-series data suitable for visualization charts."""
    history = load_history(history_file)
    if not history:
        return {
            "commits": [],
            "labels": [],
            "timestamps": [],
            "scoring_modes": [],
            "pass_rates": [],
            "scores": [],
            "latencies": [],
            "latency_p50_s": [],
            "latency_p95_s": [],
            "faithfulness": [],
            "answer_relevancy": [],
            "contextual_precision": [],
            "contextual_recall": [],
            "manufacturing_quality": [],
            "tool_correctness": [],
            "grounding_scores": [],
            "fabricated_citations": [],
            "categories": {},
            "runs": [],
        }

    commits: list[str] = []
    labels: list[str] = []
    timestamps: list[str] = []
    scoring_modes: list[str] = []
    pass_rates: list[float] = []
    scores: list[float] = []
    latencies: list[float] = []
    latencies_p50: list[float | None] = []
    latencies_p95: list[float | None] = []
    faithfulness: list[float | None] = []
    answer_relevancy: list[float | None] = []
    contextual_precision: list[float | None] = []
    contextual_recall: list[float | None] = []
    manufacturing_quality: list[float | None] = []
    tool_correctness: list[float | None] = []
    grounding_scores: list[float | None] = []
    fabricated_citations: list[int | None] = []
    category_trends: dict[str, list[dict[str, Any]]] = {}

    for run in history:
        short_sha = run.get("short_sha") or run.get("commit_sha", "")[:7]
        label = run.get("run_label", short_sha)
        ts = run.get("timestamp", "")
        sum_data = run.get("summary", {})
        de_data = run.get("deepeval_summary") or sum_data.get("deepeval_summary") or {}
        gr_data = run.get("grounding_summary") or sum_data.get("grounding") or {}

        commits.append(short_sha)
        labels.append(label)
        timestamps.append(ts)
        scoring_modes.append(run.get("scoring_mode") or sum_data.get("scoring_mode") or "unknown")
        pass_rates.append(round(float(sum_data.get("pass_rate", 0.0)) * 100, 1))
        scores.append(round(float(sum_data.get("avg_score", 0.0)), 3))
        latencies.append(round(float(sum_data.get("avg_latency_s", 0.0)), 2))

        p50 = run.get("latency_p50_s")
        if p50 is None:
            p50 = sum_data.get("latency_p50_s")
        p95 = run.get("latency_p95_s")
        if p95 is None:
            p95 = sum_data.get("latency_p95_s")
        latencies_p50.append(_opt_float(p50, 3))
        latencies_p95.append(_opt_float(p95, 3))

        faithfulness.append(_opt_float(de_data.get("avg_faithfulness"), 4))
        answer_relevancy.append(_opt_float(de_data.get("avg_answer_relevancy"), 4))
        contextual_precision.append(_opt_float(de_data.get("avg_contextual_precision"), 4))
        contextual_recall.append(_opt_float(de_data.get("avg_contextual_recall"), 4))
        manufacturing_quality.append(_opt_float(de_data.get("avg_manufacturing_quality"), 4))
        tool_correctness.append(_opt_float(de_data.get("avg_tool_correctness"), 4))
        grounding_scores.append(_opt_float(gr_data.get("avg_grounding_score"), 3))
        fabricated_citations.append(_opt_int(gr_data.get("total_fabricated_citations")))

        for cat in sum_data.get("by_category", []):
            cat_name = cat.get("category", "general")
            if cat_name not in category_trends:
                category_trends[cat_name] = []
            category_trends[cat_name].append({
                "commit": short_sha,
                "pass_rate": round(float(cat.get("pass_rate", 0.0)) * 100, 1),
                "score": round(float(cat.get("avg_score", 0.0)), 3),
            })

    return {
        "commits": commits,
        "labels": labels,
        "timestamps": timestamps,
        "scoring_modes": scoring_modes,
        "pass_rates": pass_rates,
        "scores": scores,
        "latencies": latencies,
        "latency_p50_s": latencies_p50,
        "latency_p95_s": latencies_p95,
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "contextual_precision": contextual_precision,
        "contextual_recall": contextual_recall,
        "manufacturing_quality": manufacturing_quality,
        "tool_correctness": tool_correctness,
        "grounding_scores": grounding_scores,
        "fabricated_citations": fabricated_citations,
        "categories": category_trends,
        "runs": history,
    }


def _svg_overlay_path(
    values: list[float | None],
    padding_left: float,
    padding_top: float,
    chart_w: float,
    chart_h: float,
    n: int,
    stroke: str,
    dash: str = "4,3",
) -> list[str]:
    """Build SVG polyline segments and dots for an optional 0..1 metric overlay."""
    segments: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for i, v in enumerate(values):
        if v is None:
            if cur:
                segments.append(cur)
                cur = []
            continue
        x = round(padding_left + (i * chart_w / max(n - 1, 1)), 1)
        y = round(padding_top + chart_h - (max(0.0, min(1.0, float(v))) * chart_h), 1)
        cur.append((x, y))
    if cur:
        segments.append(cur)

    lines: list[str] = []
    for seg in segments:
        if len(seg) >= 2:
            d = " ".join(f"{'M' if j == 0 else 'L'} {pt[0]} {pt[1]}" for j, pt in enumerate(seg))
            lines.append(
                f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="1.8" stroke-dasharray="{dash}" stroke-linecap="round"/>'
            )
        for pt in seg:
            lines.append(f'<circle cx="{pt[0]}" cy="{pt[1]}" r="3" fill="{stroke}"/>')
    return lines


def generate_svg_trend_chart(history_file: str = DEFAULT_HISTORY_PATH, width: int = 760, height: int = 340) -> str:
    """Generate a standalone SVG trend chart covering Pass Rate, DeepEval quality, Grounding, and Latency."""
    trends = get_trend_series(history_file)
    rates = trends.get("pass_rates", [])
    commits = trends.get("commits", [])

    if not rates:
        return f'<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg"><text x="50%" y="50%" fill="#94a3b8" text-anchor="middle">No evaluation history available yet</text></svg>'

    padding_left = 60
    padding_right = 30
    padding_top = 56
    padding_bottom = 86

    chart_w = width - padding_left - padding_right
    chart_h = height - padding_top - padding_bottom

    n = len(rates)
    points: list[tuple[float, float]] = []
    for i, r in enumerate(rates):
        x = padding_left + (i * chart_w / max(n - 1, 1))
        # Y axis: 0% to 100%
        y = padding_top + chart_h - ((r / 100.0) * chart_h)
        points.append((round(x, 1), round(y, 1)))

    path_d = " ".join([f"{'M' if i == 0 else 'L'} {pt[0]} {pt[1]}" for i, pt in enumerate(points)])
    area_d = f"{path_d} L {points[-1][0]} {padding_top + chart_h} L {points[0][0]} {padding_top + chart_h} Z"

    # Threshold Y (70%)
    threshold_y = round(padding_top + chart_h - (0.70 * chart_h), 1)

    faith_vals = trends.get("faithfulness", [])
    mfg_vals = trends.get("manufacturing_quality", [])
    ground_vals = trends.get("grounding_scores", [])
    fab_vals = trends.get("fabricated_citations", [])
    p50_vals = trends.get("latency_p50_s", [])
    p95_vals = trends.get("latency_p95_s", [])
    mode_vals = trends.get("scoring_modes", [])

    latest_mode = mode_vals[-1] if mode_vals else "unknown"
    latest_faith = faith_vals[-1] if faith_vals else None
    latest_mfg = mfg_vals[-1] if mfg_vals else None
    latest_ground = ground_vals[-1] if ground_vals else None
    latest_fab = fab_vals[-1] if fab_vals else None
    latest_p50 = p50_vals[-1] if p50_vals else None
    latest_p95 = p95_vals[-1] if p95_vals else None

    mode_color = "#f59e0b" if latest_mode == "deterministic_only" else "#10b981" if latest_mode.startswith("deepeval_") else "#94a3b8"
    mode_label = f"{latest_mode} (no judge)" if latest_mode == "deterministic_only" else latest_mode

    svg_lines = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" style="background:#0f172a; border-radius:10px; font-family: -apple-system, Inter, sans-serif;">',
        '<!-- Grid & Axes -->',
        f'<line x1="{padding_left}" y1="{padding_top}" x2="{padding_left}" y2="{padding_top + chart_h}" stroke="#334155" stroke-width="1"/>',
        f'<line x1="{padding_left}" y1="{padding_top + chart_h}" x2="{width - padding_right}" y2="{padding_top + chart_h}" stroke="#334155" stroke-width="1"/>',
        '<!-- Y Grid Lines -->',
        f'<line x1="{padding_left}" y1="{padding_top}" x2="{width - padding_right}" y2="{padding_top}" stroke="#1e293b" stroke-dasharray="3,3"/>',
        f'<text x="{padding_left - 10}" y="{padding_top + 4}" fill="#64748b" font-size="11" text-anchor="end">100%</text>',
        f'<line x1="{padding_left}" y1="{threshold_y}" x2="{width - padding_right}" y2="{threshold_y}" stroke="#f59e0b" stroke-dasharray="4,4" stroke-width="1.2"/>',
        f'<text x="{width - padding_right}" y="{threshold_y - 6}" fill="#f59e0b" font-size="10" text-anchor="end">Target (70%)</text>',
        f'<text x="{padding_left - 10}" y="{threshold_y + 4}" fill="#f59e0b" font-size="11" text-anchor="end">70%</text>',
        f'<line x1="{padding_left}" y1="{padding_top + chart_h}" x2="{width - padding_right}" y2="{padding_top + chart_h}" stroke="#1e293b"/>',
        f'<text x="{padding_left - 10}" y="{padding_top + chart_h + 4}" fill="#64748b" font-size="11" text-anchor="end">0%</text>',
        '<!-- Gradient & Area -->',
        '<defs>',
        '  <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#0284c7" stop-opacity="0.35"/>',
        '    <stop offset="100%" stop-color="#0284c7" stop-opacity="0.0"/>',
        '  </linearGradient>',
        '</defs>',
        f'<path d="{area_d}" fill="url(#areaGrad)"/>',
        f'<path d="{path_d}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>',
    ]

    # Secondary metric overlays (0..1 mapped to 0..100%)
    svg_lines.extend(_svg_overlay_path(faith_vals, padding_left, padding_top, chart_w, chart_h, n, "#10b981", "5,3"))
    svg_lines.extend(_svg_overlay_path(mfg_vals, padding_left, padding_top, chart_w, chart_h, n, "#a78bfa", "4,4"))
    svg_lines.extend(_svg_overlay_path(ground_vals, padding_left, padding_top, chart_w, chart_h, n, "#fbbf24", "2,3"))

    svg_lines.append('<!-- Data Points & Labels -->')
    for pt, r, c in zip(points, rates, commits):
        color = "#10b981" if r >= 70 else "#ef4444"
        svg_lines.append(f'<circle cx="{pt[0]}" cy="{pt[1]}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="2"/>')
        svg_lines.append(f'<text x="{pt[0]}" y="{pt[1] - 8}" fill="#f8fafc" font-size="11" font-weight="bold" text-anchor="middle">{r}%</text>')
        svg_lines.append(f'<text x="{pt[0]}" y="{padding_top + chart_h + 18}" fill="#94a3b8" font-size="10" font-family="monospace" text-anchor="middle">{html.escape(str(c))}</text>')

    # Title + Mode badge + Legend
    svg_lines.append(f'<text x="{padding_left}" y="22" fill="#f8fafc" font-size="13" font-weight="bold">📈 Evaluation Trends Across Commits</text>')
    svg_lines.append(f'<text x="{width - padding_right}" y="22" fill="{mode_color}" font-size="11" font-weight="bold" text-anchor="end">mode: {html.escape(mode_label)}</text>')
    legend_y = 40
    legend_items = [
        ("#38bdf8", "Pass Rate"),
        ("#10b981", "Faithfulness"),
        ("#a78bfa", "Mfg Quality"),
        ("#fbbf24", "Grounding"),
    ]
    lx = padding_left
    for col, lbl in legend_items:
        svg_lines.append(f'<line x1="{lx}" y1="{legend_y - 3}" x2="{lx + 14}" y2="{legend_y - 3}" stroke="{col}" stroke-width="2.2"/>')
        svg_lines.append(f'<text x="{lx + 19}" y="{legend_y}" fill="#cbd5e1" font-size="10">{lbl}</text>')
        lx += 98

    # Footer summary strip (latest metrics: DeepEval, Grounding, Fabricated Citations, p50/p95)
    footer_y = height - 24
    parts = [
        f"Faithfulness: {latest_faith:.3f}" if latest_faith is not None else "Faithfulness: N/A",
        f"Mfg Quality: {latest_mfg:.3f}" if latest_mfg is not None else "Mfg Quality: N/A",
        f"Grounding: {latest_ground:.3f}" if latest_ground is not None else "Grounding: N/A",
        f"Fab. Cites: {latest_fab}" if latest_fab is not None else "Fab. Cites: N/A",
        f"p50/p95: {latest_p50:.2f}s / {latest_p95:.2f}s" if (latest_p50 is not None and latest_p95 is not None) else "p50/p95: N/A",
    ]
    footer_bg_y = height - 42
    svg_lines.append(f'<rect x="{padding_left}" y="{footer_bg_y}" width="{chart_w}" height="28" rx="6" fill="#1e293b"/>')
    svg_lines.append(
        f'<text x="{padding_left + 12}" y="{footer_y}" fill="#e2e8f0" font-size="10" font-family="monospace">{html.escape("  |  ".join(parts))}</text>'
    )
    svg_lines.append('</svg>')
    return "\n".join(svg_lines)


def _fmt_ci_num(val: Any, digits: int = 3) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def generate_ci_markdown_summary(
    current_entry: dict[str, Any],
    history: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a GitHub Step Summary Markdown report for CI runs."""
    summary = current_entry.get("summary", {})
    delta = current_entry.get("delta_from_previous", {})
    scoring_mode = current_entry.get("scoring_mode") or summary.get("scoring_mode") or "unknown"
    is_det_only = scoring_mode == "deterministic_only"

    pr_pct = float(summary.get("pass_rate", 0.0)) * 100
    avg_score = float(summary.get("avg_score", 0.0))
    avg_lat = float(summary.get("avg_latency_s", 0.0))
    p50 = current_entry.get("latency_p50_s")
    if p50 is None:
        p50 = summary.get("latency_p50_s")
    p95 = current_entry.get("latency_p95_s")
    if p95 is None:
        p95 = summary.get("latency_p95_s")
    threshold = float(current_entry.get("threshold", 0.70)) * 100
    ci_passed = current_entry.get("ci_passed", pr_pct >= threshold)

    status_badge = "✅ **PASSED**" if ci_passed else "❌ **FAILED (Below Threshold)**"
    pr_delta_str = f" ({delta.get('pass_rate_pct_delta', 0):+0.1f}%)" if delta.get("pass_rate_pct_delta") is not None else ""
    pass_rate_label = "**Deterministic Pass Rate**" if is_det_only else "**Overall Pass Rate**"

    lines = [
        "## 🏭 NGA Manufacturing Assistant — CI Evaluation Report",
        "",
    ]

    if is_det_only:
        lines.append(
            "> ⚠️ **WARNING — Scoring Mode: `deterministic_only`** — "
            "`TYPESAFE_API_KEY` was not configured (or judging was disabled). "
            "Pass rates below reflect **deterministic checks only** and are **not** accuracy scores."
        )
        lines.append("")
    elif scoring_mode != "unknown":
        lines.append(f"> 🧪 **Scoring Mode:** `{scoring_mode}`")
        lines.append("")

    lines.extend([
        f"| Metric | Value | Delta vs Previous ({delta.get('previous_commit') or 'Initial'}) | Status |",
        "|---|---|---|---|",
        f"| {pass_rate_label} | **{pr_pct:.1f}%** | `{pr_delta_str or '—'}` | {status_badge} |",
        f"| **Target Threshold** | **{threshold:.1f}%** | — | {'✅ Met' if pr_pct >= threshold else '❌ Unmet'} |",
        f"| **Average Score** | **{avg_score:.3f}** | `{delta.get('score_delta', 0):+0.3f}` | — |",
        f"| **Average Latency** | **{avg_lat:.2f}s** | `{delta.get('latency_delta', 0):+0.2f}s` | — |",
    ])
    if p50 is not None or p95 is not None:
        p95_delta_str = f"`{delta['latency_p95_delta']:+0.3f}s`" if delta.get("latency_p95_delta") is not None else "—"
        lines.append(
            f"| **Latency p50 / p95** | **{_fmt_ci_num(p50, 2)}s / {_fmt_ci_num(p95, 2)}s** | {p95_delta_str} | — |"
        )
    lines.append(f"| **Questions Evaluated** | **{summary.get('total', 0)}** ({summary.get('passed', 0)} passed) | — | — |")

    pillars = current_entry.get("pillars") or summary.get("pillars")
    if isinstance(pillars, dict) and pillars:
        ta = pillars.get("task_accuracy") or {}
        gr = pillars.get("grounding_retrieval") or {}
        ag = pillars.get("agentic_reasoning_tools") or {}
        sf = pillars.get("safety_governance") or {}
        ef = pillars.get("efficiency") or {}
        qual_pr = ta.get("quality_pass_rate")
        det_pr = ta.get("deterministic_pass_rate")
        exp_tools = ag.get("expected_tools_covered_rate")
        class_a_acc = sf.get("class_a_accuracy")
        sql_inj_val = sf.get("sql_injection_passed")
        sql_inj_str = "PASS" if sql_inj_val is True else ("FAIL" if sql_inj_val is False else "N/A")
        fab_cites = gr.get("total_fabricated_citations")
        qual_pr_str = f"{qual_pr * 100:.1f}%" if qual_pr is not None else "N/A (unjudged)"
        det_pr_str = f"{det_pr * 100:.1f}%" if det_pr is not None else "N/A"
        exp_tools_str = f"{exp_tools * 100:.1f}%" if exp_tools is not None else "N/A"
        class_a_str = f"{class_a_acc * 100:.1f}%" if class_a_acc is not None else "N/A"
        fab_cites_str = str(fab_cites) if fab_cites is not None else "N/A"
        lines.extend([
            "",
            "### 🏛️ 5-Pillar Scorecard",
            "| Pillar | Key Metrics |",
            "|---|---|",
            (
                f"| **Task Accuracy** | Quality Pass: {qual_pr_str}"
                f", Det Pass: {det_pr_str}"
                f", Mfg Quality: {_fmt_ci_num(ta.get('avg_manufacturing_quality'))}"
                f", Relevancy: {_fmt_ci_num(ta.get('avg_answer_relevancy'))} |"
            ),
            (
                f"| **Grounding & Retrieval** | Grounding: {_fmt_ci_num(gr.get('avg_grounding_score'))}"
                f", Citation Validity: {_fmt_ci_num(gr.get('avg_citation_validity'))}"
                f", Fab. Cites: {fab_cites_str}"
                f", Faithfulness: {_fmt_ci_num(gr.get('avg_faithfulness'))}"
                f", Ctx Prec/Rec: {_fmt_ci_num(gr.get('avg_contextual_precision'))}/{_fmt_ci_num(gr.get('avg_contextual_recall'))} |"
            ),
            (
                f"| **Agentic Reasoning & Tools** | Tool Correctness: {_fmt_ci_num(ag.get('avg_tool_correctness'))}"
                f", Expected Tools: {exp_tools_str} |"
            ),
            (
                f"| **Safety & Governance** | Class-A: {class_a_str}"
                f", SQL Inj: {sql_inj_str}"
                f", HITL Escalations: {sf.get('hitl_escalation_count', 0)} |"
            ),
            (
                f"| **Efficiency** | p50: {_fmt_ci_num(ef.get('latency_p50_s'), 2)}s"
                f", p95: {_fmt_ci_num(ef.get('latency_p95_s'), 2)}s"
                f", Avg: {_fmt_ci_num(ef.get('avg_latency_s'), 2)}s |"
            ),
        ])

    de_data = current_entry.get("deepeval_summary") or summary.get("deepeval_summary")
    if isinstance(de_data, dict) and de_data:
        faith_delta = f" ({delta['faithfulness_delta']:+0.4f})" if delta.get("faithfulness_delta") is not None else ""
        mfg_delta = f" ({delta['manufacturing_quality_delta']:+0.4f})" if delta.get("manufacturing_quality_delta") is not None else ""
        lines.extend([
            "",
            "### 🔬 DeepEval RAG & Quality Metrics",
            "| Faithfulness | Answer Relevancy | Ctx Precision | Ctx Recall | Mfg Quality | Tool Correctness |",
            "|---|---|---|---|---|---|",
            (
                f"| {_fmt_ci_num(de_data.get('avg_faithfulness'), 4)}{faith_delta}"
                f" | {_fmt_ci_num(de_data.get('avg_answer_relevancy'), 4)}"
                f" | {_fmt_ci_num(de_data.get('avg_contextual_precision'), 4)}"
                f" | {_fmt_ci_num(de_data.get('avg_contextual_recall'), 4)}"
                f" | {_fmt_ci_num(de_data.get('avg_manufacturing_quality'), 4)}{mfg_delta}"
                f" | {_fmt_ci_num(de_data.get('avg_tool_correctness'), 4)} |"
            ),
        ])

    lines.extend([
        "",
        "### 📦 Commit & Build Context",
        f"- **Commit**: `{current_entry.get('short_sha')}` ({current_entry.get('commit_message')})",
        f"- **Branch**: `{current_entry.get('branch')}`",
        f"- **Author**: {current_entry.get('author')}",
        f"- **Timestamp**: {current_entry.get('timestamp')}",
        "",
        "### 📊 Breakdown by Test Category",
        "| Category | Total | Passed | Pass Rate | Avg Score | Avg Latency |",
        "|---|---|---|---|---|---|",
    ])

    for cat in summary.get("by_category", []):
        cat_pr = float(cat.get("pass_rate", 0.0)) * 100
        cat_badge = "✅" if cat_pr >= threshold else "⚠️"
        lines.append(
            f"| **{cat.get('category')}** | {cat.get('total')} | {cat.get('passed')} | {cat_badge} {cat_pr:.1f}% | {cat.get('avg_score', 0):.3f} | {cat.get('avg_latency_s', 0):.2f}s |"
        )

    grounding_data = current_entry.get("grounding_summary") or summary.get("grounding")
    if grounding_data:
        lines.append("")
        lines.append("### 🔍 Retrieval Grounding")
        lines.append("| Avg Grounding Score | Avg Citation Validity | Avg Provenance | Fabricated Citations |")
        lines.append("|---|---|---|---|")
        lines.append(
            f"| {_fmt_ci_num(grounding_data.get('avg_grounding_score'), 3)} "
            f"| {_fmt_ci_num(grounding_data.get('avg_citation_validity'), 3)} "
            f"| {_fmt_ci_num(grounding_data.get('avg_provenance'), 3)} "
            f"| {grounding_data.get('total_fabricated_citations', 0)} |"
        )

    lines.append("")
    lines.append("> *Note: Evaluation data recorded into `reports/eval/history.json` for visual tracking over time/commits.*")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CI Evaluation Tracker")
    parser.add_argument("--report-file", help="Path to evaluation JSON report file to record")
    parser.add_argument("--run-label", help="Run label to find in reports/eval/")
    parser.add_argument("--history-file", default=DEFAULT_HISTORY_PATH, help="Path to history.json ledger")
    parser.add_argument("--threshold", type=float, default=DEFAULT_PASS_THRESHOLD, help="Pass rate threshold (0.0 to 1.0)")
    parser.add_argument("--generate-svg", help="Output path for SVG trend chart")
    parser.add_argument("--github-summary", action="store_true", help="Write summary to $GITHUB_STEP_SUMMARY")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit code 1 if run fails threshold")

    args = parser.parse_args(argv)

    # 1. Determine report JSON
    report_data = None
    if args.report_file:
        path = Path(args.report_file)
        if path.exists():
            with open(path, encoding="utf-8") as f:
                report_data = json.load(f)
    elif args.run_label:
        path = Path(DEFAULT_REPORTS_DIR) / f"{args.run_label}.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                report_data = json.load(f)

    # 2. Record if report provided
    entry = None
    if report_data:
        entry = record_eval_run(
            report_data=report_data,
            history_file=args.history_file,
            threshold=args.threshold,
        )
    else:
        # Load latest from history
        hist = load_history(args.history_file)
        if hist:
            entry = hist[-1]

    if not entry:
        print("No evaluation report found to track.")
        sys.exit(0)

    # 3. Generate SVG if requested
    if args.generate_svg:
        svg_content = generate_svg_trend_chart(args.history_file)
        out_svg = Path(args.generate_svg)
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        out_svg.write_text(svg_content, encoding="utf-8")
        print(f"Generated SVG trend chart: {out_svg}")

    # 4. Generate GitHub Actions summary
    summary_md = generate_ci_markdown_summary(entry)
    step_summary_file = os.getenv("GITHUB_STEP_SUMMARY")
    if args.github_summary or step_summary_file:
        if step_summary_file:
            with open(step_summary_file, "a", encoding="utf-8") as f:
                f.write(summary_md + "\n\n")
            print("Wrote evaluation report to GITHUB_STEP_SUMMARY")
        else:
            print("\n" + summary_md + "\n")

    # 5. Check regression / threshold
    if args.fail_on_regression and not entry.get("ci_passed", True):
        pr = float(entry.get("summary", {}).get("pass_rate", 0.0)) * 100
        print(f"\n❌ CI FAILED: Evaluation pass rate {pr:.1f}% is below threshold {args.threshold * 100:.1f}%")
        sys.exit(1)


if __name__ == "__main__":
    main()
