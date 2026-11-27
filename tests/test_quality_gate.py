"""Gate decisions and offline indicators that can otherwise silently pass CI."""

import json

import numpy as np
import pytest

from scripts import gatekeeper as gate
from tests.eval_evaluators import evaluate_rag_case


def rows(scores):
    return [{"id": str(i), **dict.fromkeys(gate.METRICS, score)} for i, score in enumerate(scores)]


def test_holm_stops_rejection_after_first_miss():
    results = gate.holm_bonferroni_correction([0.03, 0.001, 0.02, 0.035])
    assert [p for p, _ in results] == pytest.approx([0.06, 0.004, 0.06, 0.06])
    assert [reject for _, reject in results] == [False, True, False, False]


def test_gate_uses_corrected_p_value():
    baseline = rows(np.linspace(0.78, 0.96, 30).tolist())
    candidate = [dict(row) for row in baseline]
    for row in candidate:
        row["faithfulness"] -= 0.028
    faith = next(r for r in gate.compare_scores(baseline, candidate, gate.load_config()) if r["metric"] == "faithfulness")
    assert faith["cohens_d"] > 0.2
    assert faith["p_value"] < 0.05 < faith["adjusted_p"]
    assert not faith["reasons"]


def test_constant_scores_separate_floor_and_drift():
    cfg = gate.load_config()
    assert all(r["reasons"] == ["drift"] for r in gate.compare_scores(rows([0.9]*3), rows([0.8]*3), cfg))
    assert all(r["reasons"] == ["below floor"] for r in gate.compare_scores(rows([0.6]*3), rows([0.6]*3), cfg))


@pytest.mark.parametrize("candidate", [
    [], rows([0.9]), rows([0.9, 0.9, 0.9]), rows([float("nan"), 0.9]),
    rows([1.2, 0.9]), rows([True, 0.9]), [{"id": "0"}, {"id": "1"}],
    [rows([0.9])[0]] * 2,
    [dict(rows([0.9])[0], evaluator="a"), rows([0.8, 0.9])[1]],
])
def test_invalid_candidate_blocks_and_replaces_previous_report(candidate, monkeypatch, tmp_path):
    for setting, name in [("BASELINE_PATH", "base"), ("PR_RESULTS_PATH", "pr"), ("REPORT_OUTPUT_PATH", "report")]:
        monkeypatch.setattr(gate, setting, tmp_path / name)
    gate.BASELINE_PATH.write_text(json.dumps(rows([0.9, 0.9])))
    gate.PR_RESULTS_PATH.write_text(json.dumps(candidate))
    gate.REPORT_OUTPUT_PATH.write_text("stale pass")
    with pytest.raises(SystemExit) as exc:
        gate.evaluate_quality_gate()
    assert exc.value.code == 1
    assert "Invalid or missing" in gate.REPORT_OUTPUT_PATH.read_text()


def test_gate_requires_same_measured_backend():
    baseline = [dict(row, evaluator="deepeval:gpt-4o-mini") for row in rows([0.9, 0.9])]
    candidate = [dict(row, evaluator="deterministic:lexical-v2") for row in baseline]
    with pytest.raises(ValueError, match="evaluator differs"):
        gate.compare_scores(baseline, candidate, gate.load_config())


def test_lexical_metrics_do_not_credit_substrings_or_unrelated_short_answers(monkeypatch):
    monkeypatch.setenv("USE_LOCAL_EVALUATOR", "true")
    scores = evaluate_rag_case("art", "art", "art", ["particle"])
    assert scores["evaluator"] == "deterministic:lexical-v2"
    assert scores["answer_relevancy"] == 1.0
    assert all(scores[key] == 0 for key in ("contextual_precision", "contextual_recall", "faithfulness"))
    empty = evaluate_rag_case("matrix", "", "", ["arbitrary context"])
    assert all(empty[key] == 0 for key in gate.METRICS)


def test_lexical_refusal_requires_matching_reference(monkeypatch):
    monkeypatch.setenv("USE_LOCAL_EVALUATOR", "true")
    refusal = "There is no information available."
    expected = evaluate_rag_case("quantum", refusal, refusal, [])
    assert expected["faithfulness"] == expected["answer_relevancy"] == 1
    unexpected = evaluate_rag_case("quantum", refusal, "physics", ["physics"])
    assert unexpected["faithfulness"] == unexpected["answer_relevancy"] == 0
