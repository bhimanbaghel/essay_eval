#!/usr/bin/env python3
"""Stage ASAP 5-split corpus, deduplicate official anchors, precompute linguistic features,
compute Split-4 calibration quartiles/correlations, and emit 4-fold stratified CV splits.

Zero modification to legacy essay_eval files or cluster source CSV.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import os
import random
import re
import shutil
import stat
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

APO_ASAP_ROOT = Path(__file__).resolve().parent
ESSAY_EVAL_ROOT = APO_ASAP_ROOT.parent
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))
if str(ESSAY_EVAL_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT / "src"))

from apo_asap.constants import (  # noqa: E402
    DATA_DIR,
    DEFAULT_SOURCE_CSV,
    FOLDS_DIR,
    LING_FEATURE_NAMES,
    SET_METADATA,
)
from apo_asap.ling_features import compute_ling_features, format_ling_feature_block  # noqa: E402


def _norm_text(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _word_tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _ngrams(tokens: Sequence[str], n: int = 5) -> Set[Tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _rank_average_ties(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    rx = _rank_average_ties(xs)
    ry = _rank_average_ties(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def stage_raw_csv(source_csv: Path, dest_csv: Path) -> Path:
    dest_csv.parent.mkdir(parents=True, exist_ok=True)
    if not source_csv.is_file():
        raise FileNotFoundError(f"Source ASAP CSV not found: {source_csv}")
    if dest_csv.exists():
        # Verify same size/sha256; refresh if mismatch
        src_bytes = source_csv.read_bytes()
        dst_bytes = dest_csv.read_bytes()
        if hashlib.sha256(src_bytes).hexdigest() == hashlib.sha256(dst_bytes).hexdigest():
            return dest_csv
        os.chmod(dest_csv, 0o644)
    shutil.copy2(source_csv, dest_csv)
    os.chmod(dest_csv, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return dest_csv


def load_asap_csv(csv_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            essay_id = int(float(r["essay_id"]))
            essay_set = int(float(r["essay_set"]))
            score = int(round(float(r["score"])))
            split = int(float(r["split"]))
            meta = SET_METADATA[essay_set]
            if not (meta["r_min"] <= score <= meta["r_max"]):
                raise ValueError(
                    f"Out-of-range score {score} for essay_id={essay_id} set={essay_set} "
                    f"(expected [{meta['r_min']}, {meta['r_max']}])"
                )
            rows.append(
                {
                    "essay_id": essay_id,
                    "essay_set": essay_set,
                    "essay": str(r["essay"]),
                    "score": score,
                    "split": split,
                }
            )
    return rows


def detect_and_deduplicate_anchors(
    rows: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Remove any corpus essay matching official examples_set_1..8 anchors."""
    import essay_meta_data as emd

    anchors_by_set: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s_idx, desc in enumerate(emd.essay_set_descriptions, 1):
        for ex_idx, ex in enumerate(desc.get("examples", [])):
            txt = ex.get("essay") or ""
            norm = _norm_text(txt)
            toks = _word_tokens(txt)
            anchors_by_set[s_idx].append(
                {
                    "example_idx": ex_idx,
                    "norm": norm,
                    "grams5": _ngrams(toks, 5),
                }
            )

    removed: List[Dict[str, Any]] = []
    kept: List[Dict[str, Any]] = []

    for r in rows:
        s_idx = r["essay_set"]
        rn = _norm_text(r["essay"])
        rg = _ngrams(_word_tokens(r["essay"]), 5)
        matched_info: Optional[Dict[str, Any]] = None

        for anc in anchors_by_set.get(s_idx, []):
            an = anc["norm"]
            ag = anc["grams5"]
            reason = None
            ratio = 0.0
            if rn == an:
                reason = "exact_normalized_match"
                ratio = 1.0
            elif len(an) >= 150 and len(rn) >= 150 and rn[:150] == an[:150]:
                seq_r = difflib.SequenceMatcher(None, rn, an).ratio()
                if seq_r >= 0.70:
                    reason = "prefix_150_match"
                    ratio = seq_r
            elif ag and rg:
                ov = len(ag & rg) / max(1, len(ag))
                if ov >= 0.65:
                    seq_r = difflib.SequenceMatcher(None, rn, an).ratio()
                    if seq_r >= 0.75:
                        reason = f"5gram_{ov:.2f}_seq_{seq_r:.2f}"
                        ratio = seq_r
            if reason is not None:
                matched_info = {
                    "essay_id": r["essay_id"],
                    "essay_set": s_idx,
                    "split": r["split"],
                    "score": r["score"],
                    "example_idx": anc["example_idx"],
                    "reason": reason,
                    "similarity": round(ratio, 4),
                }
                break

        if matched_info is not None:
            removed.append(matched_info)
        else:
            kept.append(r)

    report = {
        "total_input_essays": len(rows),
        "removed_count": len(removed),
        "kept_count": len(kept),
        "removed_items": removed,
        "anchors_checked": sum(len(v) for v in anchors_by_set.values()),
    }
    return kept, report


def compute_split4_calibration(
    rows_with_feats: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute set-specific quartile bands and Spearman correlations strictly on split == 4."""
    split4 = [r for r in rows_with_feats if r["split"] == 4]
    by_set: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in split4:
        by_set[r["essay_set"]].append(r)

    calibration: Dict[str, Any] = {
        "calibration_split": 4,
        "total_essays": len(split4),
        "sets": {},
    }
    for s in range(1, 9):
        s_rows = by_set[s]
        scores = sorted(float(r["score"]) for r in s_rows)
        score_raw = [float(r["score"]) for r in s_rows]
        feat_stats: Dict[str, Any] = {}
        for feat in LING_FEATURE_NAMES:
            vals = [float(r["ling_features"][feat]) for r in s_rows]
            svals = sorted(vals)
            mean_v = sum(vals) / len(vals) if vals else 0.0
            var_v = sum((v - mean_v) ** 2 for v in vals) / max(1, len(vals))
            feat_stats[feat] = {
                "min": round(min(svals), 2) if svals else 0.0,
                "q25": round(_quantile(svals, 0.25), 2),
                "q50": round(_quantile(svals, 0.50), 2),
                "q75": round(_quantile(svals, 0.75), 2),
                "max": round(max(svals), 2) if svals else 0.0,
                "mean": round(mean_v, 2),
                "std": round(math.sqrt(var_v), 2),
                "spearman_r": round(spearman_corr(vals, score_raw), 4),
            }
        calibration["sets"][str(s)] = {
            "essay_set": s,
            "n": len(s_rows),
            "r_min": SET_METADATA[s]["r_min"],
            "r_max": SET_METADATA[s]["r_max"],
            "score_min": int(min(scores)) if scores else 0,
            "score_q25": round(_quantile(scores, 0.25), 2),
            "score_median": round(_quantile(scores, 0.50), 2),
            "score_q75": round(_quantile(scores, 0.75), 2),
            "score_max": int(max(scores)) if scores else 0,
            "features": feat_stats,
        }
    return calibration


def _stratified_quantile_sample(
    candidates: List[Dict[str, Any]],
    k: int,
    rng: random.Random,
    *,
    require_variance: bool = False,
) -> List[Dict[str, Any]]:
    """Sample k items stratified evenly across score-sorted quantile strata."""
    if len(candidates) < k:
        raise ValueError(f"Need {k} candidates, only {len(candidates)} available")
    # Deterministic pre-shuffle within same score before sorting by (score, rand_tie)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    ordered = sorted(shuffled, key=lambda r: (r["score"], r["essay_id"]))

    # Partition into k contiguous strata and sample 1 from each stratum
    chosen: List[Dict[str, Any]] = []
    n = len(ordered)
    for i in range(k):
        lo = (i * n) // k
        hi = ((i + 1) * n) // k
        if hi <= lo:
            hi = min(n, lo + 1)
        bucket = ordered[lo:hi]
        chosen.append(rng.choice(bucket))

    if require_variance and len({r["score"] for r in chosen}) < 2:
        # Ensure at least two distinct score levels if pool allows
        distinct_pool = {r["score"] for r in ordered}
        if len(distinct_pool) >= 2:
            chosen_ids = {r["essay_id"] for r in chosen}
            target_score = chosen[0]["score"]
            alt_candidates = [r for r in ordered if r["score"] != target_score and r["essay_id"] not in chosen_ids]
            if alt_candidates:
                chosen[-1] = rng.choice(alt_candidates)

    rng.shuffle(chosen)
    return chosen


def build_4fold_splits(
    rows_with_feats: List[Dict[str, Any]],
    calibration: Dict[str, Any],
    *,
    base_seed: int = 42,
    train_per_set: int = 6,
    select_per_set: int = 4,
    test_per_set: int = 8,
) -> Dict[str, Any]:
    """Construct leak-free 4-fold CV splits from splits 0..3 (split 4 excluded)."""
    cv_pool = [r for r in rows_with_feats if r["split"] in (0, 1, 2, 3)]

    def _enrich(row: Dict[str, Any]) -> Dict[str, Any]:
        s = row["essay_set"]
        meta = SET_METADATA[s]
        set_calib = calibration["sets"][str(s)]
        return {
            "essay_id": row["essay_id"],
            "essay_set": s,
            "essay": row["essay"],
            "score": row["score"],
            "split": row["split"],
            "r_min": meta["r_min"],
            "r_max": meta["r_max"],
            "tol": meta["tol"],
            "genre": meta["genre"],
            "ling_features": row["ling_features"],
            "ling_feature_block": format_ling_feature_block(row["ling_features"], set_calib),
        }

    folds: Dict[str, Any] = {}
    all_test_ids: Set[int] = set()

    for fold in range(4):
        rng = random.Random(base_seed + fold)
        train_rows: List[Dict[str, Any]] = []
        select_rows: List[Dict[str, Any]] = []
        test_rows: List[Dict[str, Any]] = []

        for s in range(1, 9):
            test_pool = [r for r in cv_pool if r["essay_set"] == s and r["split"] == fold]
            dev_pool = [r for r in cv_pool if r["essay_set"] == s and r["split"] != fold]

            test_s = _stratified_quantile_sample(test_pool, test_per_set, rng, require_variance=True)
            select_s = _stratified_quantile_sample(dev_pool, select_per_set, rng, require_variance=True)
            select_ids = {r["essay_id"] for r in select_s}
            train_pool = [r for r in dev_pool if r["essay_id"] not in select_ids]
            train_s = _stratified_quantile_sample(train_pool, train_per_set, rng, require_variance=True)

            train_rows.extend(_enrich(r) for r in train_s)
            select_rows.extend(_enrich(r) for r in select_s)
            test_rows.extend(_enrich(r) for r in test_s)

        # Deterministic genre-interleaved ordering so minibatches of size 4 cover diverse sets/genres
        def _interleave(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            by_set = {s: [x for x in items if x["essay_set"] == s] for s in range(1, 9)}
            # Order sets to cycle across Persuasive (1,2), Source-Dependent (3,4,5,6), Narrative (7,8)
            set_cycle = [1, 3, 7, 2, 4, 8, 5, 6]
            out: List[Dict[str, Any]] = []
            max_len = max(len(v) for v in by_set.values())
            for idx in range(max_len):
                for s in set_cycle:
                    if idx < len(by_set[s]):
                        out.append(by_set[s][idx])
            return out

        train_rows = _interleave(train_rows)
        select_rows = _interleave(select_rows)
        test_rows = _interleave(test_rows)

        # Integrity checks
        tr_ids = {r["essay_id"] for r in train_rows}
        se_ids = {r["essay_id"] for r in select_rows}
        te_ids = {r["essay_id"] for r in test_rows}
        assert len(train_rows) == 8 * train_per_set
        assert len(select_rows) == 8 * select_per_set
        assert len(test_rows) == 8 * test_per_set
        assert not (tr_ids & se_ids), f"Fold {fold}: train/select overlap"
        assert not (tr_ids & te_ids), f"Fold {fold}: train/test overlap"
        assert not (se_ids & te_ids), f"Fold {fold}: select/test overlap"
        assert not (all_test_ids & te_ids), f"Fold {fold}: cross-fold test overlap"
        all_test_ids.update(te_ids)

        for name, subset in (("train", train_rows), ("select", select_rows), ("test", test_rows)):
            for s in range(1, 9):
                scores_s = [r["score"] for r in subset if r["essay_set"] == s]
                assert len(set(scores_s)) >= 2, f"Fold {fold} {name} set {s} has zero score variance"

        folds[f"fold{fold}"] = {
            "fold": fold,
            "seed": base_seed + fold,
            "train": train_rows,
            "select": select_rows,
            "test": test_rows,
        }

    assert len(all_test_ids) == 4 * 8 * test_per_set
    return folds


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare leak-free ASAP data, ling_features, and 4-fold CV splits")
    p.add_argument("--source-csv", type=Path, default=DEFAULT_SOURCE_CSV)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw_csv = stage_raw_csv(args.source_csv, args.data_dir / "raw" / "asap_5_splits.csv")
    print(f"Staged raw CSV -> {raw_csv}")

    all_rows = load_asap_csv(raw_csv)
    dedup_rows, dedup_report = detect_and_deduplicate_anchors(all_rows)
    print(
        f"Loaded {dedup_report['total_input_essays']} essays; "
        f"anchor-deduplicated={dedup_report['removed_count']}, kept={dedup_report['kept_count']}"
    )

    # Precompute linguistic features across all kept essays
    rows_with_feats: List[Dict[str, Any]] = []
    feat_csv_path = args.data_dir / "ling_features_all.csv"
    feat_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(feat_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["essay_id", "essay_set", "score", "split", *LING_FEATURE_NAMES, "ENTITY_TAG_COUNT"],
        )
        writer.writeheader()
        for r in dedup_rows:
            lf = compute_ling_features(r["essay"])
            r_out = dict(r)
            r_out["ling_features"] = lf
            rows_with_feats.append(r_out)
            writer.writerow(
                {
                    "essay_id": r["essay_id"],
                    "essay_set": r["essay_set"],
                    "score": r["score"],
                    "split": r["split"],
                    **lf,
                }
            )
    print(f"Precomputed linguistic features -> {feat_csv_path}")

    calibration = compute_split4_calibration(rows_with_feats)
    calib_path = args.data_dir / "split4_calibration.json"
    calib_path.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Split-4 calibration quartiles -> {calib_path} (n={calibration['total_essays']})")

    folds = build_4fold_splits(rows_with_feats, calibration, base_seed=args.seed)
    folds_dir = args.data_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "seed": args.seed,
        "source_csv": str(args.source_csv),
        "staged_csv": str(raw_csv),
        "dedup_report": dedup_report,
        "split4_calibration_path": str(calib_path),
        "ling_features_csv": str(feat_csv_path),
        "folds": {},
    }

    for fold_key, fdata in folds.items():
        for split_name in ("train", "select", "test"):
            out_jsonl = folds_dir / f"{fold_key}_{split_name}.jsonl"
            write_jsonl(out_jsonl, fdata[split_name])
        manifest["folds"][fold_key] = {
            "fold": fdata["fold"],
            "seed": fdata["seed"],
            "train_n": len(fdata["train"]),
            "select_n": len(fdata["select"]),
            "test_n": len(fdata["test"]),
            "train_essay_ids": [r["essay_id"] for r in fdata["train"]],
            "select_essay_ids": [r["essay_id"] for r in fdata["select"]],
            "test_essay_ids": [r["essay_id"] for r in fdata["test"]],
        }

    # Build Phase-0 Gate 3 8-essay smoke splits (1 per set from fold0 train/select)
    smoke_train8 = folds["fold0"]["train"][:8]
    smoke_select8 = folds["fold0"]["select"][:8]
    assert len({r["essay_set"] for r in smoke_train8}) == 8
    assert len({r["essay_set"] for r in smoke_select8}) == 8
    write_jsonl(folds_dir / "smoke_train8.jsonl", smoke_train8)
    write_jsonl(folds_dir / "smoke_select8.jsonl", smoke_select8)

    manifest_path = args.data_dir / "asap_cv_splits.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 4-fold CV manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
