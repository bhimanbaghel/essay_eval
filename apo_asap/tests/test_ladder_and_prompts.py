"""Tests for strictly nested ASAP prompt specificity ladder and R2R prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ESSAY_EVAL_ROOT = Path(__file__).resolve().parents[2]
if str(ESSAY_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT))

from apo_asap.constants import DATA_DIR, PROMPTS_DIR  # noqa: E402
from apo_asap.prepare_data import load_jsonl  # noqa: E402
from apo_asap.prompt_assets import format_asap_messages  # noqa: E402


def _load(name: str):
    return json.loads((PROMPTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def test_strict_system_prefix_nesting_and_schema_parity():
    l0 = _load("asap_L0_naive")
    l1 = _load("asap_L1_defs")
    l2 = _load("asap_L2_nodiag")
    l3 = _load("asap_L3_expert")

    assert l1["system"][: len(l0["system"])] == l0["system"]
    assert l2["system"][: len(l1["system"])] == l1["system"]
    assert l3["system"][: len(l2["system"])] == l2["system"]

    # L0 and L1 must not leak L3 diagnostic rule names
    for cfg in (l0, l1):
        blob = "\n".join(cfg["system"])
        assert "Anti-Length-Gaming" not in blob
        assert "Adjacent-Band Tie-Breaker" not in blob
        assert "@ENTITY" not in blob

    # Identical userTemplate / JSON schema across L0..L3 and L3 ablations
    for cfg in (l1, l2, l3, _load("asap_L3_no_ling"), _load("asap_L3_no_anchors")):
        assert cfg["userTemplate"] == l0["userTemplate"]


def test_monotonic_rendered_user_lengths_and_ablations():
    fold0 = load_jsonl(DATA_DIR / "folds" / "fold0_test.jsonl")
    by_set = {int(x["essay_set"]): x for x in fold0}

    l0 = _load("asap_L0_naive")
    l1 = _load("asap_L1_defs")
    l2 = _load("asap_L2_nodiag")
    l3 = _load("asap_L3_expert")
    no_ling = _load("asap_L3_no_ling")
    no_anc = _load("asap_L3_no_anchors")

    for eset in (1, 4, 7, 8):
        item = by_set[eset]
        _, u0 = format_asap_messages(l0, item)
        _, u1 = format_asap_messages(l1, item)
        _, u2 = format_asap_messages(l2, item)
        _, u3 = format_asap_messages(l3, item)
        _, u_nl = format_asap_messages(no_ling, item)
        _, u_na = format_asap_messages(no_anc, item)

        assert len(u0) < len(u1) < len(u2) < len(u3)
        assert "CALIBRATED LINGUISTIC FEATURES" in u3
        assert "CALIBRATED LINGUISTIC FEATURES" not in u_nl
        assert "Adjacent-Band Tie-Breakers" in u3
        assert "Adjacent-Band Tie-Breakers" not in u_na
        for u in (u0, u1, u2, u3, u_nl, u_na):
            assert "{essay}" not in u
            assert "{tier_assets}" not in u
            assert "{r_min}" not in u


def test_r2r_prompts_exist_and_have_required_placeholders():
    critic = _load("asap_r2r_critic")
    refiner = _load("asap_r2r_refiner")
    c_tmpl = "\n".join(critic["userTemplate"])
    r_tmpl = "\n".join(refiner["userTemplate"])
    for ph in ("{essay}", "{essay_prompt}", "{tier_assets}", "{draft_score}", "{draft_reasoning}"):
        assert ph in c_tmpl
        assert ph in r_tmpl
    assert "{critic_feedback}" in r_tmpl
