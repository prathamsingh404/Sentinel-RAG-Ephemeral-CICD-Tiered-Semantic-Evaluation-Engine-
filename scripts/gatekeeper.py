"""Statistical Drift Gatekeeper and Automated Root-Cause Analysis (RCA) Engine.

Evaluates candidate PR metric distributions against the configured reference distribution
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
    """Positive values indicate a drop. Use the limiting effect for constant samples."""
    n1, n2 = len(base), len(pr)
    if min(n1, n2) < 2:
        raise ValueError("At least two scores per distribution are required")
    if np.ptp(base) == 0 and np.ptp(pr) == 0:
        return float(np.sign(base[0] - pr[0]) * np.inf) if base[0] != pr[0] else 0.0
    pooled_var = ((n1 - 1) * np.var(base, ddof=1) + (n2 - 1) * np.var(pr, ddof=1)) / (n1 + n2 - 2)
    return float((np.mean(base) - np.mean(pr)) / np.sqrt(pooled_var))


def holm_bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> List[Tuple[float, bool]]:
    """Return monotone Holm-adjusted p-values and decisions in the original order."""
    results = [(1.0, False)] * len(p_values)
    adjusted = 0.0
    for rank, (index, p_value) in enumerate(sorted(enumerate(p_values), key=lambda item: item[1])):
        adjusted = max(adjusted, min(1.0, (len(p_values) - rank) * p_value))
        results[index] = adjusted, adjusted < alpha
    return results


def validate_scores(rows, label):
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError(f"{label} requires at least two case results")
    case_ids = set()
    evaluators = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{label} contains a missing case ID")
        case_id = row["id"]
        if case_id in case_ids:
            raise ValueError(f"{label} contains duplicate case ID {case_id}")
        case_ids.add(case_id)
        evaluator = row.get("evaluator")
        if evaluator is not None and (not isinstance(evaluator, str) or not evaluator.strip()):
            raise ValueError(f"{label} case {case_id} has an invalid evaluator")
        evaluators.add(evaluator)
        for metric in METRICS:
            score = row.get(metric)
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError(f"{label} case {case_id} requires a finite {metric} score in [0, 1]")
    if len(evaluators) != 1:
        raise ValueError(f"{label} mixes evaluator backends or omits provenance for some cases")
    return case_ids, evaluators.pop()


def compare_scores(baseline_data, pr_data, cfg):
    baseline_ids, baseline_evaluator = validate_scores(baseline_data, "Baseline")
    pr_ids, candidate_evaluator = validate_scores(pr_data, "Candidate")
    if baseline_evaluator and candidate_evaluator != baseline_evaluator:
        raise ValueError("Candidate evaluator differs from the baseline evaluator")
    if baseline_ids != pr_ids:
        raise ValueError(f"Candidate case IDs differ from baseline ({len(baseline_ids - pr_ids)} missing, "
                         f"{len(pr_ids - baseline_ids)} unexpected)")

    stat_cfg = cfg["statistical_gate"]
    alpha = float(stat_cfg["alpha"])
    effect_floor = float(stat_cfg["cohens_d_floor"])
    if not 0 < alpha < 1 or not (np.isfinite(effect_floor) and effect_floor >= 0):
        raise ValueError("Invalid alpha or Cohen's d threshold in statistical_gate")
    comparisons = []
    for metric in METRICS:
        base = np.asarray([row[metric] for row in baseline_data], dtype=float)
        pr = np.asarray([row[metric] for row in pr_data], dtype=float)
        hard_floor = float(cfg["metrics"][metric].get("hard_floor", stat_cfg["absolute_hard_floor"]))
        if not 0 <= hard_floor <= 1:
            raise ValueError(f"Invalid hard floor for {metric}")
        # Welch's statistic has a zero denominator for two constant samples.
        if np.ptp(base) == 0 and np.ptp(pr) == 0:
            p_value = 0.0 if pr[0] < base[0] else 1.0
        else:
            p_value = float(stats.ttest_ind(pr, base, equal_var=False, alternative="less").pvalue)
        comparisons.append({
            "metric": metric, "mean_base": float(base.mean()), "mean_pr": float(pr.mean()),
            "p_value": p_value, "cohens_d": compute_cohens_d(base, pr), "hard_floor": hard_floor,
        })

    corrected = holm_bonferroni_correction([item["p_value"] for item in comparisons], alpha)
    for item, (adjusted, significant) in zip(comparisons, corrected):
        item["adjusted_p"] = adjusted
        reasons = []
        if significant and item["mean_pr"] < item["mean_base"] and item["cohens_d"] >= effect_floor:
            reasons.append("drift")
        if item["mean_pr"] < item["hard_floor"]:
            reasons.append("below floor")
        item["reasons"] = reasons
    return comparisons


def evaluate_quality_gate():
    try:
        cfg = load_config()
        with open(BASELINE_PATH, encoding="utf-8") as f:
            baseline = json.load(f)
        with open(PR_RESULTS_PATH, encoding="utf-8") as f:
            candidate = json.load(f)
        results = compare_scores(baseline, candidate, cfg)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        logger.error("Cannot evaluate quality gate: %s", exc)
        with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
            f.write("## Sentinel-RAG quality gate blocked\n\nInvalid or missing evaluation inputs. See the gate log.\n")
        sys.exit(1)

    blocked = any(row["reasons"] for row in results)
    status = "BLOCKED" if blocked else "PASSED"
    lines = [
        f"## Sentinel-RAG quality gate {status}",
        "",
        f"Compared {len(candidate)} case IDs with the reference in `data/baseline_metrics_main.json`.",
        f"Baseline evaluator: {baseline[0].get('evaluator') or 'unspecified (the bundled reference uses synthetic scores)'}. "
        f"Candidate evaluator: {candidate[0].get('evaluator') or 'unspecified'}.",
        f"Drift requires a lower mean, Holm-adjusted one-sided Welch p < {cfg['statistical_gate']['alpha']} "
        f"and Cohen's d ≥ {cfg['statistical_gate']['cohens_d_floor']}. A mean below its hard floor also blocks.",
        "",
        "| Metric | Reference | Candidate | Delta | Welch p | Holm p | Cohen's d | Floor | Decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        reasons = ["below reference" if reason == "drift" and not baseline[0].get("evaluator")
                   else reason for reason in row["reasons"]]
        outcome = ", ".join(reasons) or "pass"
        lines.append(f"| {row['metric']} | {row['mean_base']:.3f} | {row['mean_pr']:.3f} | "
                     f"{row['mean_pr'] - row['mean_base']:+.3f} | {row['p_value']:.4g} | "
                     f"{row['adjusted_p']:.4g} | {row['cohens_d']:.2f} | {row['hard_floor']:.3f} | {outcome} |")
    if any(np.isinf(row["cohens_d"]) for row in results):
        lines.extend(["", "For different constant scores the gate uses the zero-variance limit of Welch p and Cohen's d."])
    failed = {row["metric"] for row in results if row["reasons"]}
    if failed.intersection({"contextual_precision", "contextual_recall"}):
        lines.extend(["", "Inspect retrieved passages and their order for cases with lower retrieval scores."])
    if failed.intersection({"faithfulness", "answer_relevancy"}):
        lines.extend(["", "Compare candidate answers with the question and retrieved passages for cases with lower answer scores."])

    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Quality gate %s. Report written to %s", status, REPORT_OUTPUT_PATH)
    sys.exit(int(blocked))


if __name__ == "__main__":
    evaluate_quality_gate()
