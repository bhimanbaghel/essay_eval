"""Tests for psychometric QWK scorer, JSON validation, and leak-free 3-mode feedback."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ESSAY_EVAL_ROOT = Path(__file__).resolve().parents[2]
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.feedback import format_asap_feedback  # noqa: E402
from apo_asap.scorer import (  # noqa: E402
    cohen_quadratic_kappa,
    evaluate_predictions,
    extract_json,
    parse_score_response,
    score_prediction,
    set_midpoint,
    soft_qwk,
)


def test_cohen_qwk_matches_sklearn_exactly():
    rng = random.Random(123)
    for r_min, r_max in ((2, 12), (1, 6), (0, 3), (0, 4), (0, 24), (0, 60)):
        y_t = [rng.randint(r_min, r_max) for _ in range(40)]
        y_p = [rng.randint(r_min, r_max) for _ in range(40)]
        ours = cohen_quadratic_kappa(y_t, y_p, r_min, r_max)
        sk = float(cohen_kappa_score(y_t, y_p, labels=list(range(r_min, r_max + 1)), weights="quadratic"))
        assert abs(ours - sk) < 1e-10

    assert cohen_quadratic_kappa([3, 3, 3], [3, 3, 3], 0, 3) == 0.0


def test_strict_json_and_range_validation():
    # Rejects bool, float, str, out-of-range
    for bad_val in (True, False, 4.5, 4.0, "4", 13, 1):
        res = parse_score_response(json.dumps({"reasoning": "x", "score": bad_val}), 1)
        assert not res["valid"], f"Expected rejection for score={bad_val!r}"

    # Accepts valid integer inside [2, 12]
    ok = parse_score_response(
        '<think>let me check</think>\n```json\n{"reasoning": "solid", "score": 8}\n```',
        1,
    )
    assert ok["valid"] and ok["score_pred"] == 8

    # extract_json recovers trailing comma
    obj = extract_json('{"reasoning": "ok", "score": 3,}')
    assert obj["score"] == 3


def test_full_denominator_penalizes_invalid_predictions():
    records = [
        score_prediction('{"reasoning": "ok", "score": 8}', 8, 1),
        score_prediction('{"reasoning": "ok", "score": 10}', 10, 1),
        score_prediction('{"reasoning": "ok", "score": 4}', 4, 1),
        score_prediction("NOT JSON AT ALL", 12, 1),
    ]
    assert records[3]["valid_json"] is False
    assert records[3]["soft_qwk"] == 0.0
    assert set_midpoint(1) == 7
    agg = evaluate_predictions(records)
    assert agg["n"] == 4
    assert agg["invalid_json_rate"] == 0.25
    assert agg["valid_json_rate"] == 0.75
    assert abs(agg["select_score"] - 0.5 * (agg["macro_set_qwk"] + agg["mean_soft_qwk"])) < 1e-5


def test_soft_qwk_monotone_and_bounded():
    assert soft_qwk(8, 8, 1) == 1.0
    assert 0.0 <= soft_qwk(2, 12, 1) < soft_qwk(6, 8, 1) < 1.0


def test_three_mode_feedback_leak_free():
    scored_over = score_prediction('{"reasoning": "long", "score": 11}', 7, 1)
    essay_item = {
        "essay_id": 999,
        "essay_set": 1,
        "ling_features": {"WORD_COUNT": 900, "ENTITY_TAG_COUNT": 5},
    }

    fb_bin = format_asap_feedback(scored_over, essay_item=essay_item, feedback_mode="binary_pass_fail")
    assert "FAIL" in fb_bin
    assert "7" not in fb_bin and "OVER-SCORED" not in fb_bin

    fb_dir = format_asap_feedback(scored_over, essay_item=essay_item, feedback_mode="verdicts_directional")
    assert "OVER-SCORED by +4" in fb_dir
    assert "Adjacent-Band" not in fb_dir and "ANALYTIC TRAIT" not in fb_dir

    fb_full = format_asap_feedback(scored_over, essay_item=essay_item, feedback_mode="full_rationale")
    assert "OVER-SCORED by +4" in fb_full
    assert "top-quartile length" in fb_full
    assert "Adjacent-Band" not in fb_full and "ANALYTIC TRAIT" not in fb_full
