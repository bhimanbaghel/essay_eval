"""Tests for ASAP data staging, anchor deduplication, linguistic features, and 4-fold splits."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ESSAY_EVAL_ROOT = Path(__file__).resolve().parents[2]
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.constants import DATA_DIR, LING_FEATURE_NAMES, SET_METADATA  # noqa: E402
from apo_asap.ling_features import compute_ling_features, format_ling_feature_block  # noqa: E402
from apo_asap.prepare_data import load_jsonl  # noqa: E402


def test_verified_set_metadata_ranges():
    assert SET_METADATA[1]["r_min"] == 2 and SET_METADATA[1]["r_max"] == 12 and SET_METADATA[1]["tol"] == 1
    assert SET_METADATA[2]["r_min"] == 1 and SET_METADATA[2]["r_max"] == 6 and SET_METADATA[2]["tol"] == 1
    assert SET_METADATA[7]["r_min"] == 0 and SET_METADATA[7]["r_max"] == 24 and SET_METADATA[7]["tol"] == 2
    assert SET_METADATA[8]["r_min"] == 0 and SET_METADATA[8]["r_max"] == 60 and SET_METADATA[8]["tol"] == 5
    for s in (3, 4):
        assert SET_METADATA[s]["r_min"] == 0 and SET_METADATA[s]["r_max"] == 3 and SET_METADATA[s]["tol"] == 0
    for s in (5, 6):
        assert SET_METADATA[s]["r_min"] == 0 and SET_METADATA[s]["r_max"] == 4 and SET_METADATA[s]["tol"] == 0


def test_cv_splits_disjointness_and_stratification():
    cv_meta = json.loads((DATA_DIR / "asap_cv_splits.json").read_text(encoding="utf-8"))
    assert len(cv_meta["folds"]) == 4
    assert cv_meta["dedup_report"]["removed_count"] == 0

    all_test_ids = []
    for fold in range(4):
        tr = load_jsonl(DATA_DIR / "folds" / f"fold{fold}_train.jsonl")
        se = load_jsonl(DATA_DIR / "folds" / f"fold{fold}_select.jsonl")
        te = load_jsonl(DATA_DIR / "folds" / f"fold{fold}_test.jsonl")
        assert len(tr) == 48
        assert len(se) == 32
        assert len(te) == 64

        tr_ids = {int(x["essay_id"]) for x in tr}
        se_ids = {int(x["essay_id"]) for x in se}
        te_ids = {int(x["essay_id"]) for x in te}
        assert not (tr_ids & se_ids)
        assert not (tr_ids & te_ids)
        assert not (se_ids & te_ids)
        assert 10534 not in (tr_ids | se_ids | te_ids)

        for rows, exp_per_set in ((tr, 6), (se, 4), (te, 8)):
            counts = Counter(int(x["essay_set"]) for x in rows)
            assert len(counts) == 8
            for s in range(1, 9):
                assert counts[s] == exp_per_set
                scores = [int(x["score"]) for x in rows if int(x["essay_set"]) == s]
                assert len(set(scores)) >= 2, f"Zero score variance in fold={fold} set={s}"
                meta = SET_METADATA[s]
                assert all(meta["r_min"] <= sc <= meta["r_max"] for sc in scores)

        all_test_ids.extend(te_ids)

    assert len(all_test_ids) == 256
    assert len(set(all_test_ids)) == 256


def test_ling_features_and_split4_calibration():
    calib = json.loads((DATA_DIR / "split4_calibration.json").read_text(encoding="utf-8"))
    assert calib["calibration_split"] == 4
    assert calib["total_essays"] >= 2500
    for s in range(1, 9):
        sc = calib["sets"][str(s)]
        assert "score_median" in sc
        for feat in LING_FEATURE_NAMES:
            assert feat in sc["features"]
            assert sc["features"][feat]["q25"] <= sc["features"][feat]["q50"] <= sc["features"][feat]["q75"]

    sample_text = "Students use @CAPS1 computers at @ORGANIZATION1. However, @PERSON1 argued carefully!"
    feats = compute_ling_features(sample_text)
    assert feats["ENTITY_TAG_COUNT"] == 3
    assert feats["SENTENCE_COUNT"] == 2
    assert feats["WORD_COUNT"] >= 8
    block = format_ling_feature_block(feats, calib["sets"]["1"])
    assert "CALIBRATED LINGUISTIC FEATURES" in block
    assert "Anonymization placeholders" in block
