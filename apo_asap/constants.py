"""Verified ASAP prompt metadata, paths, and model/study constants.

Resolves the legacy essay_eval Set 1 parity distortion and Set 7 [0, 30] vs
true [0, 24] domain1_score range mismatch documented in the ASAP APO plan.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

APO_ASAP_ROOT: Path = Path(__file__).resolve().parent
ESSAY_EVAL_ROOT: Path = APO_ASAP_ROOT.parent
DATA_DIR: Path = APO_ASAP_ROOT / "data"
FOLDS_DIR: Path = DATA_DIR / "folds"
PROMPTS_DIR: Path = APO_ASAP_ROOT / "prompts"
RESULTS_DIR: Path = APO_ASAP_ROOT / "results"

DEFAULT_SOURCE_CSV: Path = Path(
    os.environ.get(
        "ASAP_SOURCE_CSV",
        "/ihome/dvillarreal/alc307/projects/Multi-Scale-BERT-AES/ASAP/init/asap_5_splits.csv",
    )
)
EVENTS_ROOT: Path = Path(os.environ.get("EVENTS_ROOT", "/ix1/xli/bkb45/Events"))
_DEFAULT_ACE_FRAMEWORK = (
    "/vast/xli/bkb45/ace-framework"
    if os.path.isdir("/vast/xli/bkb45/ace-framework")
    else "/ix1/xli/bkb45/GEAR/ace-framework"
)
ACE_FRAMEWORK: Path = Path(os.environ.get("ACE_FRAMEWORK", _DEFAULT_ACE_FRAMEWORK))
DEFAULT_NLTK_DATA: Path = Path(os.environ.get("NLTK_DATA", "/ihome/xli/bkb45/nltk_data"))

# Verified resolved domain1_score integer ranges & single-rater adjacency tolerances
# Set 1: [2, 12] (legacy get_final_score1 erroneously doubled 1..6 into even ints only)
# Set 7: [0, 24] (legacy essay_meta_data declared (0, 30), but Kaggle domain1_score sums 4x 0..3 over 2 raters)
SET_METADATA: Dict[int, Dict[str, Any]] = {
    1: {
        "essay_set": 1,
        "r_min": 2,
        "r_max": 12,
        "tol": 1,
        "genre": "persuasive",
        "grade": 8,
        "set_name": "Persuasive: Effects of Computers",
        "score_structure": "Sum of two independent 1-6 holistic ratings (resolved integer in [2, 12])",
    },
    2: {
        "essay_set": 2,
        "r_min": 1,
        "r_max": 6,
        "tol": 1,
        "genre": "persuasive",
        "grade": 10,
        "set_name": "Persuasive: Library Censorship",
        "score_structure": "Resolved domain1 holistic/Writing Applications integer in [1, 6]",
    },
    3: {
        "essay_set": 3,
        "r_min": 0,
        "r_max": 3,
        "tol": 0,
        "genre": "source_dependent",
        "grade": 10,
        "set_name": "Source-Dependent: Rough Road Ahead (Cyclist)",
        "score_structure": "Resolved integer in [0, 3]",
    },
    4: {
        "essay_set": 4,
        "r_min": 0,
        "r_max": 3,
        "tol": 0,
        "genre": "source_dependent",
        "grade": 10,
        "set_name": "Source-Dependent: Winter Hibiscus",
        "score_structure": "Resolved integer in [0, 3]",
    },
    5: {
        "essay_set": 5,
        "r_min": 0,
        "r_max": 4,
        "tol": 0,
        "genre": "source_dependent",
        "grade": 8,
        "set_name": "Source-Dependent: Narciso Rodriguez Memoir",
        "score_structure": "Resolved integer in [0, 4]",
    },
    6: {
        "essay_set": 6,
        "r_min": 0,
        "r_max": 4,
        "tol": 0,
        "genre": "source_dependent",
        "grade": 10,
        "set_name": "Source-Dependent: The Mooring Mast",
        "score_structure": "Resolved integer in [0, 4]",
    },
    7: {
        "essay_set": 7,
        "r_min": 0,
        "r_max": 24,
        "tol": 2,
        "genre": "narrative",
        "grade": 7,
        "set_name": "Narrative: Patience",
        "score_structure": "Sum of two raters across 4 traits (Ideas, Organization, Style, Conventions; 0-3 each -> [0, 24])",
    },
    8: {
        "essay_set": 8,
        "r_min": 0,
        "r_max": 60,
        "tol": 5,
        "genre": "narrative",
        "grade": 10,
        "set_name": "Narrative: Benefits of Laughter",
        "score_structure": "Sum of two raters across 6 traits (5 traits + 2x Conventions, or 1-6 x 6 -> [0, 60] resolved)",
    },
}

LING_FEATURE_NAMES = (
    "WORD_COUNT",
    "SENTENCE_COUNT",
    "LEMMA_COUNT",
    "COMPLEX_WORDS_DC",
    "HAPAX",
)

LADDER_RUNGS = ("L0_naive", "L1_defs", "L2_nodiag", "L3_expert")
ABLATION_VARIANTS = ("L3_no_ling", "L3_no_anchors")
FEEDBACK_MODES = ("binary_pass_fail", "verdicts_directional", "full_rationale")
