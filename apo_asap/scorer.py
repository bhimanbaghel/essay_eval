"""Programmatic psychometric scorer for ASAP Automated Essay Scoring (Sets 1-8).

Fixes legacy essay_eval bugs:
  - Verified domain1_score ranges (Set 1 [2, 12] all integers; Set 7 [0, 24] not [0, 30])
  - Single-pass bracket-balanced JSON parser (no 2nd LLM parser call, no \\d regex)
  - Strictly rejects bools/floats/strings/out-of-range scores
  - Never drops invalid predictions (soft_qwk=0.0, full-denominator QWK via midpoint)
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from apo_asap.constants import SET_METADATA


def _escape_control_chars_in_strings(json_text: str) -> str:
    out: List[str] = []
    in_string = False
    escape = False
    for c in json_text:
        if escape:
            out.append(c)
            escape = False
            continue
        if c == "\\":
            out.append(c)
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            out.append(c)
            continue
        if in_string:
            if c == "\n":
                out.append("\\n")
            elif c == "\r":
                out.append("\\r")
            elif c == "\t":
                out.append("\\t")
            elif ord(c) < 0x20:
                out.append(f"\\u{ord(c):04x}")
            else:
                out.append(c)
        else:
            out.append(c)
    return "".join(out)


def _strip_trailing_commas(json_text: str) -> str:
    out: List[str] = []
    in_string = False
    escape = False
    n = len(json_text)
    for i, c in enumerate(json_text):
        if escape:
            out.append(c)
            escape = False
            continue
        if c == "\\":
            out.append(c)
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            out.append(c)
            continue
        if not in_string and c == ",":
            j = i + 1
            while j < n and json_text[j] in " \t\r\n":
                j += 1
            if j < n and json_text[j] in "}]":
                continue
        out.append(c)
    return "".join(out)


def _try_parse_json(json_text: str) -> Any:
    try:
        return json.loads(json_text)
    except json.JSONDecodeError as first_err:
        repaired = _escape_control_chars_in_strings(json_text)
        if repaired != json_text:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass
        no_trailing = _strip_trailing_commas(repaired)
        if no_trailing == json_text:
            raise first_err
        try:
            return json.loads(no_trailing)
        except json.JSONDecodeError:
            raise first_err


def extract_json(text: str) -> dict:
    """Single-pass JSON extractor matching Events/inference/providers.py."""
    if not text or not isinstance(text, str):
        raise ValueError("Empty or non-string response")

    cleaned_raw = text.strip()
    if "</think>" in cleaned_raw:
        cleaned_raw = cleaned_raw.split("</think>")[-1].strip()

    for pat in (r"```json\s*([\s\S]*?)\s*```", r"```\s*([\s\S]*?)\s*```"):
        m = re.search(pat, cleaned_raw)
        if m:
            try:
                obj = _try_parse_json(m.group(1).strip())
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    cleaned = re.sub(
        r"^\s*(?:Response:|Output:|Answer:)\s*",
        "",
        cleaned_raw,
        flags=re.IGNORECASE,
    )
    start = None
    for i, c in enumerate(cleaned):
        if c == "{":
            start = i
            break
    if start is None:
        raise ValueError("No JSON object found in response")

    stack: List[str] = []
    in_str = False
    esc = False
    for j in range(start, len(cleaned)):
        c = cleaned[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            continue
        if c in "{[":
            stack.append(c)
        elif c in "}]":
            if not stack:
                continue
            stack.pop()
            if not stack:
                obj = _try_parse_json(cleaned[start : j + 1])
                if not isinstance(obj, dict):
                    raise ValueError("Extracted JSON is not a dict")
                return obj
    raise ValueError("Unclosed JSON object in response")


def set_midpoint(essay_set: int) -> int:
    meta = SET_METADATA[int(essay_set)]
    return int(round((meta["r_min"] + meta["r_max"]) / 2.0))


def parse_score_response(raw_text: str, essay_set: int) -> Dict[str, Any]:
    """Parse {"reasoning": ..., "score": <int>} strictly against verified [R_min, R_max]."""
    meta = SET_METADATA[int(essay_set)]
    r_min, r_max = int(meta["r_min"]), int(meta["r_max"])

    try:
        parsed = extract_json(raw_text)
    except Exception as exc:
        return {
            "valid": False,
            "error_type": "INVALID_JSON",
            "error": str(exc),
            "parsed": None,
            "score_pred": None,
            "reasoning": "",
        }

    if "score" not in parsed:
        return {
            "valid": False,
            "error_type": "MISSING_SCORE",
            "error": "JSON object missing 'score' key",
            "parsed": parsed,
            "score_pred": None,
            "reasoning": str(parsed.get("reasoning") or ""),
        }

    raw_score = parsed["score"]
    # Strictly reject booleans (subclass of int), floats, strings, None, etc.
    if type(raw_score) is not int:
        return {
            "valid": False,
            "error_type": "NON_INTEGER_SCORE",
            "error": f"Expected strict int for 'score', got {type(raw_score).__name__}: {raw_score!r}",
            "parsed": parsed,
            "score_pred": None,
            "reasoning": str(parsed.get("reasoning") or ""),
        }

    if not (r_min <= raw_score <= r_max):
        return {
            "valid": False,
            "error_type": "OUT_OF_RANGE",
            "error": f"Score {raw_score} outside verified range [{r_min}, {r_max}] for Set {essay_set}",
            "parsed": parsed,
            "score_pred": None,
            "reasoning": str(parsed.get("reasoning") or ""),
        }

    return {
        "valid": True,
        "error_type": "",
        "error": "",
        "parsed": parsed,
        "score_pred": raw_score,
        "reasoning": str(parsed.get("reasoning") or ""),
    }


def soft_qwk(y_pred: Optional[int], y_true: int, essay_set: int) -> float:
    """Instance-level QWK-aligned soft score in [0.0, 1.0]."""
    if type(y_pred) is not int:
        return 0.0
    meta = SET_METADATA[int(essay_set)]
    r_min, r_max = int(meta["r_min"]), int(meta["r_max"])
    if not (r_min <= y_pred <= r_max):
        return 0.0
    span = r_max - r_min
    if span <= 0:
        return 1.0 if y_pred == y_true else 0.0
    sq_err = ((y_pred - int(y_true)) / float(span)) ** 2
    return max(0.0, min(1.0, 1.0 - sq_err))


def within_band_pass(y_pred: Optional[int], y_true: int, essay_set: int) -> bool:
    """Binary GOLD pass criterion matching single-rater adjacency tolerance."""
    if type(y_pred) is not int:
        return False
    meta = SET_METADATA[int(essay_set)]
    r_min, r_max, tol = int(meta["r_min"]), int(meta["r_max"]), int(meta["tol"])
    if not (r_min <= y_pred <= r_max):
        return False
    return abs(y_pred - int(y_true)) <= tol


def normalized_mae(y_pred: Optional[int], y_true: int, essay_set: int) -> float:
    meta = SET_METADATA[int(essay_set)]
    r_min, r_max = int(meta["r_min"]), int(meta["r_max"])
    if type(y_pred) is not int or not (r_min <= y_pred <= r_max):
        return 1.0
    span = max(1, r_max - r_min)
    return abs(y_pred - int(y_true)) / float(span)


def cohen_quadratic_kappa(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    r_min: int,
    r_max: int,
) -> float:
    """Exact Quadratic Weighted Kappa over discrete integer labels [r_min, r_max].

    Matches sklearn.metrics.cohen_kappa_score(..., labels=range(r_min, r_max+1),
    weights='quadratic'), returning 0.0 cleanly if expected quadratic disagreement
    is zero (zero-variance collapse).
    """
    n_items = len(y_true)
    if n_items == 0 or n_items != len(y_pred):
        return 0.0
    n_cats = r_max - r_min + 1
    if n_cats <= 1:
        return 0.0

    # Observed confusion matrix O and marginals
    hist_true = [0] * n_cats
    hist_pred = [0] * n_cats
    conf = [[0] * n_cats for _ in range(n_cats)]

    for yt, yp in zip(y_true, y_pred):
        it = max(0, min(n_cats - 1, int(yt) - r_min))
        ip = max(0, min(n_cats - 1, int(yp) - r_min))
        hist_true[it] += 1
        hist_pred[ip] += 1
        conf[it][ip] += 1

    denom_scale = float((n_cats - 1) ** 2)
    num = 0.0
    den = 0.0
    inv_n = 1.0 / float(n_items)
    for i in range(n_cats):
        if hist_true[i] == 0:
            # Row i only contributes via E[i, j] when hist_true[i] > 0
            continue
        for j in range(n_cats):
            if conf[i][j] == 0 and hist_pred[j] == 0:
                continue
            w = ((i - j) ** 2) / denom_scale
            num += w * conf[i][j]
            den += w * (hist_true[i] * hist_pred[j] * inv_n)

    if den <= 0.0:
        return 0.0
    return float(1.0 - (num / den))


def score_prediction(
    raw_text: str,
    y_true: int,
    essay_set: int,
) -> Dict[str, Any]:
    """Score a single model output against ground truth without dropping invalid outputs."""
    parsed_info = parse_score_response(raw_text, essay_set)
    y_pred = parsed_info["score_pred"]
    valid = bool(parsed_info["valid"])
    sq = soft_qwk(y_pred, y_true, essay_set)
    wbp = within_band_pass(y_pred, y_true, essay_set)
    exact = bool(valid and y_pred == int(y_true))
    nmae = normalized_mae(y_pred, y_true, essay_set)
    fallback_pred = y_pred if valid else set_midpoint(essay_set)

    return {
        "essay_set": int(essay_set),
        "score_true": int(y_true),
        "score_pred": y_pred,
        "score_pred_for_qwk": int(fallback_pred),
        "valid_json": valid,
        "error_type": parsed_info["error_type"],
        "error": parsed_info["error"],
        "reasoning": parsed_info["reasoning"],
        "soft_qwk": float(sq),
        "within_band_pass": bool(wbp),
        "exact_match": exact,
        "normalized_mae": float(nmae),
    }


def evaluate_predictions(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute full-denominator Macro/Per-Set QWK, soft_qwk, select_score, and compliance rates."""
    if not records:
        return {
            "n": 0,
            "macro_set_qwk": 0.0,
            "mean_soft_qwk": 0.0,
            "select_score": 0.0,
            "within_band_pass_rate": 0.0,
            "exact_match_rate": 0.0,
            "mean_normalized_mae": 1.0,
            "valid_json_rate": 0.0,
            "invalid_json_rate": 1.0,
            "per_set": {},
        }

    by_set: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_set[int(r["essay_set"])].append(r)

    per_set: Dict[str, Dict[str, Any]] = {}
    set_qwks: List[float] = []
    for s in sorted(by_set.keys()):
        s_rows = by_set[s]
        meta = SET_METADATA[s]
        yt = [int(r["score_true"]) for r in s_rows]
        yp = [
            int(r["score_pred_for_qwk"])
            if "score_pred_for_qwk" in r
            else (int(r["score_pred"]) if type(r.get("score_pred")) is int else set_midpoint(s))
            for r in s_rows
        ]
        qwk = cohen_quadratic_kappa(yt, yp, meta["r_min"], meta["r_max"])
        set_qwks.append(qwk)
        n_s = len(s_rows)
        valid_n = sum(1 for r in s_rows if r.get("valid_json"))
        per_set[str(s)] = {
            "essay_set": s,
            "n": n_s,
            "r_min": meta["r_min"],
            "r_max": meta["r_max"],
            "qwk": round(qwk, 6),
            "mean_soft_qwk": round(sum(float(r["soft_qwk"]) for r in s_rows) / n_s, 6),
            "within_band_pass_rate": round(sum(1 for r in s_rows if r.get("within_band_pass")) / n_s, 6),
            "exact_match_rate": round(sum(1 for r in s_rows if r.get("exact_match")) / n_s, 6),
            "mean_normalized_mae": round(sum(float(r["normalized_mae"]) for r in s_rows) / n_s, 6),
            "valid_json_rate": round(valid_n / n_s, 6),
            "invalid_json_rate": round(1.0 - (valid_n / n_s), 6),
        }

    n_all = len(records)
    macro_qwk = sum(set_qwks) / len(set_qwks) if set_qwks else 0.0
    mean_sq = sum(float(r["soft_qwk"]) for r in records) / n_all
    select_sc = 0.5 * macro_qwk + 0.5 * mean_sq
    valid_total = sum(1 for r in records if r.get("valid_json"))

    return {
        "n": n_all,
        "macro_set_qwk": round(macro_qwk, 6),
        "mean_soft_qwk": round(mean_sq, 6),
        "select_score": round(select_sc, 6),
        "within_band_pass_rate": round(sum(1 for r in records if r.get("within_band_pass")) / n_all, 6),
        "exact_match_rate": round(sum(1 for r in records if r.get("exact_match")) / n_all, 6),
        "mean_normalized_mae": round(sum(float(r["normalized_mae"]) for r in records) / n_all, 6),
        "valid_json_rate": round(valid_total / n_all, 6),
        "invalid_json_rate": round(1.0 - (valid_total / n_all), 6),
        "per_set": per_set,
    }
