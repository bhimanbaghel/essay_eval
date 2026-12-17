"""Leak-free 3-mode programmatic feedback formatter for ASAP APO (GEPA & ACE).

Modes:
  - binary_pass_fail: GOLD/FAIL + soft_qwk only (zero gold score or direction leaked)
  - verdicts_directional: Scale-normalized directional error only (zero rubric text leaked)
  - full_rationale: Directional error + programmatic Split-4 median & length/@ENTITY diagnostics
                    (never pastes L2/L3 rubric strings into L0_naive/L1_defs reflection)
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from apo_asap.constants import DATA_DIR, FEEDBACK_MODES, SET_METADATA


@lru_cache(maxsize=4)
def _load_split4_calibration(calib_path: str = "") -> Dict[str, Any]:
    path = Path(calib_path) if calib_path else (DATA_DIR / "split4_calibration.json")
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def format_asap_feedback(
    scored: Dict[str, Any],
    *,
    essay_item: Optional[Dict[str, Any]] = None,
    feedback_mode: str = "verdicts_directional",
    calib_path: str = "",
) -> str:
    """Format programmatic feedback without leaking rubric definitions across tiers."""
    if feedback_mode not in FEEDBACK_MODES:
        raise ValueError(f"Unsupported feedback_mode={feedback_mode!r}; expected one of {FEEDBACK_MODES}")

    essay_set = int(scored["essay_set"])
    meta = SET_METADATA[essay_set]
    r_min, r_max = int(meta["r_min"]), int(meta["r_max"])
    sq = float(scored["soft_qwk"])
    wbp = bool(scored["within_band_pass"])
    valid = bool(scored["valid_json"])
    y_pred = scored.get("score_pred")
    y_true = int(scored["score_true"])

    if feedback_mode == "binary_pass_fail":
        if not valid:
            return f"FAIL (score={sq:.2f}, invalid output)"
        if wbp:
            return f"GOLD (score={sq:.2f}, within tolerance)"
        return f"FAIL (score={sq:.2f}, outside tolerance)"

    # Directional summary shared by verdicts_directional & full_rationale
    if not valid or type(y_pred) is not int:
        err_type = scored.get("error_type") or "INVALID_OUTPUT"
        err_msg = scored.get("error") or "Response failed JSON/range validation"
        base_line = (
            f"Format: {err_type} ({err_msg}); Range: [{r_min}, {r_max}]; "
            f"soft_qwk={sq:.3f}; GOLD={'YES' if wbp else 'NO'}"
        )
    else:
        diff = y_pred - y_true
        band_unit = max(1.0, (r_max - r_min) / 5.0)
        bands = abs(diff) / band_unit
        if diff > 0:
            dir_str = f"OVER-SCORED by +{diff} point{'s' if diff != 1 else ''} ({bands:.1f} band above target)"
        elif diff < 0:
            dir_str = f"UNDER-SCORED by {diff} point{'s' if abs(diff) != 1 else ''} ({bands:.1f} band below target)"
        else:
            dir_str = "EXACT MATCH (0 points error)"
        base_line = (
            f"Format: valid JSON; Range: [{r_min}, {r_max}]; "
            f"Direction: {dir_str}; soft_qwk={sq:.3f}; GOLD={'YES' if wbp else 'NO'}"
        )

    if feedback_mode == "verdicts_directional":
        return base_line

    # full_rationale: add programmatic Split-4 median & length / @ENTITY diagnostics (NO rubric text!)
    diag_lines = [base_line]
    calib = _load_split4_calibration(calib_path)
    set_cal = (calib.get("sets") or {}).get(str(essay_set), {})
    if set_cal:
        med_score = float(set_cal.get("score_median", (r_min + r_max) / 2.0))
        if y_true > med_score:
            pos = "above set median"
        elif y_true < med_score:
            pos = "below set median"
        else:
            pos = "at set median"
        diag_lines.append(
            f"Set {essay_set} ({meta['genre']}) calibration: target sits {pos} "
            f"(dev median={med_score:.1f} on [{r_min}, {r_max}])."
        )

    if essay_item and valid and type(y_pred) is int and y_pred != y_true:
        lf = essay_item.get("ling_features") or {}
        wc = int(lf.get("WORD_COUNT", 0))
        ent = int(lf.get("ENTITY_TAG_COUNT", 0))
        wc_stats = ((set_cal.get("features") or {}).get("WORD_COUNT") or {})
        wc_q25 = float(wc_stats.get("q25", 0.0))
        wc_q75 = float(wc_stats.get("q75", 999999.0))
        diff = y_pred - y_true

        if diff > 0 and wc_stats and wc >= wc_q75:
            diag_lines.append(
                f"Diagnostic: Essay is in top-quartile length (WORD_COUNT={wc} >= Q3={wc_q75:.0f}) "
                f"and prediction over-scored — check whether essay length inflated the score despite substantive gaps."
            )
        elif diff < 0 and wc_stats and wc <= wc_q25:
            diag_lines.append(
                f"Diagnostic: Essay is concise (WORD_COUNT={wc} <= Q1={wc_q25:.0f}) "
                f"and prediction under-scored — check whether brevity caused under-crediting accurate ideas."
            )
        if diff < 0 and ent >= 3:
            diag_lines.append(
                f"Diagnostic: Essay contains {ent} @ENTITY anonymization tags (@CAPS/@PERSON/@NUM/etc.) "
                f"and prediction under-scored — verify redaction placeholders were not treated as errors."
            )

    return "\n".join(diag_lines)
