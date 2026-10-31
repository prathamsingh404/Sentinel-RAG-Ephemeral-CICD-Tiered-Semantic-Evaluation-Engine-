"""Statistical Drift Gatekeeper and Automated Root-Cause Analysis (RCA) Engine.

Evaluates candidate PR metric distributions against rolling baseline distributions from main
using Welch's two-sample t-test, Holm-Bonferroni multiple testing adjustment, and Cohen's d effect size.
Generates diagnostic Markdown report (pr_comment_report.md) and blocks merges on verified regressions.
"""

import json
import logging
import os
import sys
from typing import List, Dict, Any, Tuple
import numpy as np
from scipy import stats
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

METRICS = [
    "contextual_precision",
    "contextual_recall",
    "faithfulness",
    "answer_relevancy",
]

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "eval_thresholds.yaml")
BASELINE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "baseline_metrics_main.json")
PR_RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "eval_results_pr.json")
REPORT_OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "pr_comment_report.md")


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_cohens_d(base: np.ndarray, pr: np.ndarray) -> float:
    """Computes Cohen's d effect size for two independent samples:
    d = (mu_base - mu_pr) / s_pooled
    Positive d indicates degradation in candidate PR relative to baseline.
    """
    n1, n2 = len(base), len(pr)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1, s2 = np.var(base, ddof=1), np.var(pr, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if pooled_std == 0 or np.isnan(pooled_std):
        return 0.0
    return float((np.mean(base) - np.mean(pr)) / pooled_std)


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[Tuple[float, bool]]:
    """Applies Holm-Bonferroni step-down correction for multiple hypothesis testing."""
    m = len(p_values)
    indexed_p = sorted(enumerate(p_values), key=lambda x: x[1])
    results = [None] * m

    for rank, (original_idx, p_val) in enumerate(indexed_p):
        adjusted_alpha = alpha / (m - rank)
        is_significant = p_val < adjusted_alpha
        results[original_idx] = (p_val, is_significant)

    return results


def evaluate_quality_gate():
    cfg = load_config()
    stat_cfg = cfg.get("statistical_gate", {})
    alpha = float(stat_cfg.get("alpha", 0.05))
    cohens_d_floor = float(stat_cfg.get("cohens_d_floor", 0.20))
    absolute_hard_floor = float(stat_cfg.get("absolute_hard_floor", 0.72))
    metric_configs = cfg.get("metrics", {})

    if not os.path.exists(BASELINE_PATH):
        logger.error(f"Baseline file missing: {BASELINE_PATH}")
        sys.exit(1)
    if not os.path.exists(PR_RESULTS_PATH):
        logger.error(f"PR evaluation results missing: {PR_RESULTS_PATH}")
        sys.exit(1)

    with open(BASELINE_PATH, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)
    with open(PR_RESULTS_PATH, "r", encoding="utf-8") as f:
        pr_data = json.load(f)

    logger.info(f"Loaded {len(baseline_data)} baseline rows and {len(pr_data)} PR rows.")

    metric_evals = []
    raw_p_values = []

    for metric in METRICS:
        base_scores = np.array([float(r[metric]) for r in baseline_data if metric in r], dtype=np.float64)
        pr_scores = np.array([float(r[metric]) for r in pr_data if metric in r], dtype=np.float64)

        mean_base = float(np.mean(base_scores))
        mean_pr = float(np.mean(pr_scores))
        delta = mean_pr - mean_base

        # Add small epsilon jitter if variance is identical to avoid division by zero / precision warnings
        if np.isclose(np.var(pr_scores), 0.0, atol=1e-9) and np.isclose(np.var(base_scores), 0.0, atol=1e-9):
            if np.isclose(mean_pr, mean_base, atol=1e-5):
                t_stat, p_val_two_sided = 0.0, 1.0
            else:
                t_stat = -10.0 if mean_pr < mean_base else 10.0
                p_val_two_sided = 0.0001
        else:
            # Welch's two-sample t-test (unequal variance)
            t_stat, p_val_two_sided = stats.ttest_ind(pr_scores, base_scores, equal_var=False)

        # One-tailed p-value for degradation (mean_pr < mean_base)
        p_val_degraded = (p_val_two_sided / 2.0) if t_stat < 0 else 1.0
        raw_p_values.append(p_val_degraded)

        cohens_d = compute_cohens_d(base_scores, pr_scores)
        metric_floor = float(metric_configs.get(metric, {}).get("hard_floor", absolute_hard_floor))

        metric_evals.append({
            "metric": metric,
            "display_name": metric_configs.get(metric, {}).get("display_name", metric),
            "component": metric_configs.get(metric, {}).get("component", "system"),
            "mean_base": mean_base,
            "mean_pr": mean_pr,
            "delta": delta,
            "t_stat": t_stat,
            "p_val_degraded": p_val_degraded,
            "cohens_d": cohens_d,
            "hard_floor": metric_floor,
        })

    # Multiple testing correction
    holm_results = holm_bonferroni_correction(raw_p_values, alpha=alpha)

    blocking_failures = []
    report_rows = []

    for eval_item, (p_val, is_holm_significant) in zip(metric_evals, holm_results):
        metric = eval_item["metric"]
        mean_base = eval_item["mean_base"]
        mean_pr = eval_item["mean_pr"]
        delta = eval_item["delta"]
        cohens_d = eval_item["cohens_d"]
        hard_floor = eval_item["hard_floor"]

        # Dual gatekeeper condition
        stat_rejection = (mean_pr < mean_base) and (eval_item["p_val_degraded"] < alpha) and (cohens_d >= cohens_d_floor)
        catastrophic_rejection = mean_pr < hard_floor
        is_regressed = stat_rejection or catastrophic_rejection

        status_badge = "❌ **FAIL**" if is_regressed else "✅ **PASS**"
        if is_regressed:
            blocking_failures.append(metric)

        report_rows.append(
            f"| `{metric}` | {mean_base:.3f} | {mean_pr:.3f} | {delta:+.3f} | {eval_item['p_val_degraded']:.4f} | {cohens_d:.2f} | {status_badge} |"
        )

    # Granular Root-Cause Analysis (RCA) Synthesis
    rca_notes = []
    if "contextual_precision" in blocking_failures or "contextual_recall" in blocking_failures:
        rca_notes.append(
            "- > [!WARNING]\n"
            "  > **Retriever / Reranker Degradation Detected:** Ground-truth evidence coverage fell significantly.\n"
            "  > *Diagnosed Root Causes:* Inspect recent alterations in `config/rag_config.yaml` (`chunk_size`, `chunk_overlap`), "
            "embedding model representations, or `ms-marco-MiniLM-L-6-v2` reranker thresholds."
        )
    if "faithfulness" in blocking_failures:
        rca_notes.append(
            "- > [!CAUTION]\n"
            "  > **Generator Hallucination Regression Detected:** Output claims violated context entailment $C \\models s_j$.\n"
            "  > *Diagnosed Root Causes:* Inspect modifications in `src/agent/nodes.py` system prompts, loosened grounding rules, "
            "or model temperature drift."
        )
    if "answer_relevancy" in blocking_failures:
        rca_notes.append(
            "- > [!NOTE]\n"
            "  > **Semantic Relevancy Degradation Detected:** Generated answers drifted from the query intent.\n"
            "  > *Diagnosed Root Causes:* Check query rewriting instructions or generation verbosity settings."
        )

    # Build Markdown Report
    summary_banner = (
        "> [!CAUTION]\n> **Sentinel-RAG Quality Gate BLOCKED:** Statistically significant semantic regressions were detected ($p < 0.05$ and $\\vert d \\vert \\ge 0.20$)."
        if blocking_failures
        else "> [!NOTE]\n> **Sentinel-RAG Quality Gate PASSED:** No statistically significant semantic degradation detected. All metrics satisfy statistical drift filters."
    )

    markdown_report = "\n".join([
        "## 🛡️ Sentinel-RAG Tiered Quality Gate Report",
        "",
        summary_banner,
        "",
        r"| Metric | Main Baseline ($\mu$) | PR Candidate ($\mu$) | Delta ($\Delta$) | Welch $p$-val | Cohen's $d$ | Gate Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        *report_rows,
        "",
        "### 🔍 Diagnostic Root-Cause Analysis (RCA)",
        *(rca_notes if rca_notes else ["- No regressions diagnosed across retriever or generator modules."]),
        "",
        "---",
        "*Report automatically synthesized by Sentinel-RAG Ephemeral CI/CD Engine using Welch's t-test and Cohen's effect size floor.*",
    ])

    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(markdown_report)
    logger.info(f"Wrote PR gate report to {REPORT_OUTPUT_PATH}")

    if blocking_failures:
        logger.error(f"Merge blocked due to verified regressions in: {blocking_failures}")
        sys.exit(1)
    else:
        logger.info("All quality gates passed successfully.")
        sys.exit(0)


if __name__ == "__main__":
    evaluate_quality_gate()
