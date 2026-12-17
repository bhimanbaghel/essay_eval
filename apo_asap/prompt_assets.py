"""Tier-matched ASAP prompt asset builder (L0_naive .. L3_expert + L3 ablations).

Sources official writing prompts and rubrics from essay_eval/src/essay_meta_data.py
without modifying any legacy files, and renders strictly nested {tier_assets}
blocks for unified cross-set grading across Sets 1-8.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from apo_asap.constants import ESSAY_EVAL_ROOT, PROMPTS_DIR, SET_METADATA

if str(ESSAY_EVAL_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ESSAY_EVAL_ROOT / "src"))


@lru_cache(maxsize=1)
def _load_essay_meta():
    import essay_meta_data as emd

    return emd


# Mid-scale official guide anchor summaries (1 per set, zero tie-breaker language)
MID_ANCHOR_SUMMARIES: Dict[int, str] = {
    1: (
        "Mid-scale Anchor (Score 7-8 on [2, 12], equivalent to two 3.5-4 ratings): "
        "The student takes a clear position on computers and presents 2-3 reasons (e.g., hand-eye coordination, "
        "learning about faraway places, online communication) with a mix of general statements and concrete examples "
        "(using a webcam or looking up geographic locations), satisfactory organization, and basic transitions."
    ),
    2: (
        "Mid-scale Anchor (Score 3-4 on [1, 6]): "
        "The student states a view on library censorship and addresses whether offensive materials should be removed, "
        "supporting the claim with some personal or general examples, adequate organization, and occasional first-draft "
        "conventions errors that do not seriously impede communication."
    ),
    3: (
        "Mid-scale Anchor (Score 2 on [0, 3]): "
        "The response explains several ways the setting affected the cyclist (exhaustion, worsening thirst, fading confidence) "
        "and cites literal text details (heat, rough road, running low on water), demonstrating partial/literal understanding "
        "without fully synthesizing the deeper figurative arc."
    ),
    4: (
        "Mid-scale Anchor (Score 2 on [0, 3]): "
        "The response gives plausible reasons why the author concludes 'Winter Hibiscus' with the final paragraph "
        "(Saeng vowing to retake the test and adapt to her new home), supported by specific quotes or paraphrased text details, "
        "showing partial understanding without deeper thematic synthesis."
    ),
    5: (
        "Mid-scale Anchor (Score 2 on [0, 4]): "
        "The response identifies the memoir's warm/loving/appreciative mood and cites partial text support "
        "(parents sharing cooking or welcoming neighbors), though explanation of how specific details create that mood is incomplete."
    ),
    6: (
        "Mid-scale Anchor (Score 2 on [0, 4]): "
        "The response describes two or three factual obstacles to docking dirigibles on the Empire State Building "
        "(mooring mast engineering, wind pressure/weight stress, safety over Manhattan), showing partial comprehension of the passage."
    ),
    7: (
        "Mid-scale Anchor (Score 12-14 on [0, 24]): "
        "The essay tells a narrative somewhat focused on patience (e.g., waiting for a trip or event) with a mix of general "
        "and specific details, recognizable chronological sequence, and adequate/simple vocabulary and mechanics."
    ),
    8: (
        "Mid-scale Anchor (Score 34-40 on [0, 60]): "
        "The narrative on laughter conveys a clear, understandable central event with functional sequencing, limited but relevant "
        "supporting details, emerging personal voice, everyday word choice, and mostly controlled conventions with minor errors."
    ),
}

# Adjacent-band boundary contrasts distilled from examples_set_1..8 explanations
ADJACENT_BOUNDARY_CONTRASTS: Dict[int, str] = {
    1: (
        "Adjacent-Band Tie-Breakers (Set 1, [2, 12]):\n"
        "  - 5-6 vs 7-8 (Score 3 vs 4 per rater): A 6 relies on list-like or mostly general claims with minimal elaboration; "
        "an 8 mixes general and specific concrete examples (e.g., specific tools, studies, or named scenarios) with clear transitions.\n"
        "  - 7-8 vs 9-10 (Score 4 vs 5 per rater): A 9-10 develops multiple distinct reasons with mostly specific details throughout and "
        "consistent audience awareness; an 8 leaves one or more reasons only partially elaborated.\n"
        "  - 9-10 vs 11-12: Reserve 11-12 for persuasive, fluent writing with fully elaborated specific details and sophisticated transitions; "
        "do NOT award 10-12 solely for length or a formulaic 5-paragraph shell."
    ),
    2: (
        "Adjacent-Band Tie-Breakers (Set 2, [1, 6]):\n"
        "  - 2 vs 3: Score 2 only partially accomplishes the task (very brief or loses focus/rambling); Score 3 minimally accomplishes the "
        "task with an identifiable position even if support and organization are uneven.\n"
        "  - 3 vs 4: Score 4 adequately accomplishes the task and addresses all parts of the prompt with clear reasons and fair/good conventions.\n"
        "  - 4 vs 5-6: Score 5-6 provides solid/thorough persuasive development with nuanced rebuttal or counter-argument and strong control of conventions."
    ),
    3: (
        "Adjacent-Band Tie-Breakers (Set 3, [0, 3]):\n"
        "  - 0 vs 1: Score 0 shows no text comprehension (off-topic, pure prompt copy, or misreads); Score 1 gives at least 1-2 brief, accurate text-grounded observations.\n"
        "  - 1 vs 2: Score 1 lists isolated or bare facts; Score 2 connects multiple setting elements (heat, terrain, ghost town, water shortage) to the cyclist's changing state.\n"
        "  - 2 vs 3: Score 2 stays literal/partial; Score 3 moves beyond literal summary to explain how the escalating harshness acts as a psychological/physical adversary."
    ),
    4: (
        "Adjacent-Band Tie-Breakers (Set 4, [0, 3]):\n"
        "  - 0 vs 1: Score 0 misreads or merely rewords the prompt; Score 1 states a minimal relevant idea (e.g., trying again) even if padded with long, weak claims.\n"
        "  - 1 vs 2: Score 2 anchors multiple claims in explicit text quotes/paraphrases (snow melting, geese returning, hibiscus, driver's test) without full thematic synthesis.\n"
        "  - 2 vs 3: Concise responses CAN earn 3 if they synthesize the full-circle symbolism (patience, gradual cultural adaptation, resilience) interwoven with accurate text details."
    ),
    5: (
        "Adjacent-Band Tie-Breakers (Set 5, [0, 4]):\n"
        "  - 1 vs 2: Score 1 names a plausible mood with minimal/vague reference; Score 2 gives partial accurate support linking family/neighborhood memories to the mood.\n"
        "  - 2 vs 3: Score 3 provides a mostly clear, complete explanation connecting multiple concrete memoir details (cooking duties, welcoming house, warmth/pride) to the author's mood.\n"
        "  - 3 vs 4: Score 4 integrates thorough, accurate textual evidence across the excerpt with zero misreading to fully explain how the author crafts the mood."
    ),
    6: (
        "Adjacent-Band Tie-Breakers (Set 6, [0, 4]):\n"
        "  - 1 vs 2: Score 1 identifies only a single vague/incomplete obstacle; Score 2 accurately describes partial obstacles from the text.\n"
        "  - 2 vs 3: Score 3 gives a mostly clear, complete, accurate account of several distinct engineering/weather/safety obstacles (wind currents, mast stress, steel frame, urban danger).\n"
        "  - 3 vs 4: Score 4 comprehensively and accurately covers the major obstacles using specific text evidence without factual distortion."
    ),
    7: (
        "Adjacent-Band Tie-Breakers (Set 7, [0, 24]):\n"
        "  - Genre Gate (0-6 vs higher): An expository list or sermon about patience WITHOUT telling a story drops Ideas to 0-1 (total <= 10) regardless of length!\n"
        "  - 8-11 vs 12-15: Lengthy off-topic rambling with minimal focus on patience scores ~8-11; a focused narrative with concrete sensory/action details scores 12-16 even if brief.\n"
        "  - 16-19 vs 20-24: Reserve 20-24 for narratives scoring 2.5-3 across BOTH raters on Ideas, Organization, Style, AND Conventions (vivid storytelling + clean mechanics)."
    ),
    8: (
        "Adjacent-Band Tie-Breakers (Set 8, [0, 60]):\n"
        "  - 20-29 vs 30-39: Score ~25-29 reflects simplistic/generic ideas and mechanical sentences; 30-39 shows a clear central narrative with functional support and pacing.\n"
        "  - 36-41 vs 42-48: Low-4 papers (around 38-40) tell just enough to be clear with limited development; 42-48 shows engaging voice, well-chosen details, and smooth sentence flow.\n"
        "  - 49-60: Reserved for rare papers with compelling voice, precise word choice, varied fluent sentences, and strong conventions (note Conventions carries high weight on Set 8)."
    ),
}


def build_l1_holistic_rubric(essay_set: int) -> str:
    """Concise holistic score-band summaries mapped cleanly onto verified [R_min, R_max]."""
    emd = _load_essay_meta()
    desc = emd.essay_set_descriptions[essay_set - 1]
    meta = SET_METADATA[essay_set]
    r_min, r_max = meta["r_min"], meta["r_max"]
    sr = desc["scoring_rubric"]

    if essay_set == 1:
        lines = [f"HOLISTIC SCORE-BAND SUMMARIES (Set 1 resolved sum on [{r_min}, {r_max}], sum of two 1-6 ratings):"]
        for lvl in range(1, 7):
            band = sr["Overall"][lvl]
            lines.append(f"  - Rater level {lvl} (~resolved {2 * lvl - 1}-{2 * lvl} or {2 * lvl}): {band['description']}")
        return "\n".join(lines)

    if essay_set == 2:
        lines = [f"HOLISTIC SCORE-BAND SUMMARIES (Set 2 resolved domain1 score on [{r_min}, {r_max}]):"]
        for lvl in range(1, 7):
            lines.append(f"  - Score {lvl}: {sr['Writing Applications'][lvl]['description']}")
        return "\n".join(lines)

    if essay_set in (3, 4, 5, 6):
        lines = [f"HOLISTIC SCORE-BAND SUMMARIES (Set {essay_set} resolved score on [{r_min}, {r_max}]):"]
        for lvl in range(r_min, r_max + 1):
            lines.append(f"  - Score {lvl}: {sr['Overall'][lvl]['description']}")
        return "\n".join(lines)

    if essay_set == 7:
        lines = [
            f"HOLISTIC SCORE-BAND SUMMARIES (Set 7 resolved score on [{r_min}, {r_max}], sum of 4 traits x 0-3 across 2 raters):",
            "  - 0-6 (weak/off-task): Ideas undeveloped or non-narrative; minimal organization, ineffective language, severe convention errors.",
            "  - 7-12 (minimally developed): Narrative minimally focused on patience with general details, weak transitions, and limited language/conventions.",
            "  - 13-18 (somewhat developed): Story somewhat focused on patience with a mix of general/specific details, logical sequence, and adequate conventions.",
            "  - 19-24 (well developed): Clearly focused, thoroughly developed story with logical pacing, compelling language, and consistent Standard English conventions.",
        ]
        return "\n".join(lines)

    if essay_set == 8:
        lines = [
            f"HOLISTIC SCORE-BAND SUMMARIES (Set 8 resolved score on [{r_min}, {r_max}], sum of 6 analytic traits x 1-6 across raters):",
            "  - 0-20 (deficient): Unclear central idea, haphazard organization, flat voice, monotonous/inaccurate words, choppy sentences, distracting errors.",
            "  - 21-32 (limited/simplistic): Understandable but overly broad idea, mechanical sequencing, inconsistent voice, generic vocabulary, noticeable errors.",
            "  - 33-44 (clear/functional): Clear focused narrative, coherent organization, present voice, functional word choice and flow, controlled conventions.",
            "  - 45-60 (strong/exceptional): Engaging, richly supported narrative with purposeful structure, authentic voice, precise word choice, fluent rhythm, and strong conventions.",
        ]
        return "\n".join(lines)

    raise ValueError(f"Unknown essay_set: {essay_set}")


def build_l2_analytic_rubric_and_anchor(essay_set: int) -> str:
    """Analytic trait rubrics (fine_grained_rubric / typical_elements) + 1 mid-scale anchor."""
    emd = _load_essay_meta()
    desc = emd.essay_set_descriptions[essay_set - 1]
    sr = desc["scoring_rubric"]
    lines = [f"ANALYTIC TRAIT RUBRICS (Set {essay_set}):"]

    for trait_name, levels in sr.items():
        lines.append(f"  [{trait_name}]")
        if "overall_description" in levels:
            lines.append(f"    Overview: {levels['overall_description']}")
        int_keys = sorted(k for k in levels.keys() if isinstance(k, int))
        for k in int_keys:
            obj = levels[k]
            te = obj.get("typical_elements") or []
            fg = (obj.get("fine_grained_rubric") or "").strip()
            detail = ""
            if fg:
                # Condense multi-line fine_grained_rubric cleanly
                detail = " ".join(fg.split())
                if len(detail) > 260:
                    detail = detail[:257] + "..."
            elif te:
                detail = " ".join(te)
            else:
                detail = obj.get("description", "")
            lines.append(f"    Level {k}: {detail}")

    lines.append("")
    lines.append(MID_ANCHOR_SUMMARIES[essay_set])
    return "\n".join(lines)


def render_tier_assets(
    rung: str,
    essay_item: Dict[str, Any],
) -> str:
    """Render strictly nested {tier_assets} block for a given rung and essay item."""
    essay_set = int(essay_item["essay_set"])
    base_rung = rung
    for prefix in ("asap_",):
        if base_rung.startswith(prefix):
            base_rung = base_rung[len(prefix):]

    if base_rung.startswith("L0_naive"):
        return ""

    parts: List[str] = [build_l1_holistic_rubric(essay_set)]

    if base_rung.startswith("L1_defs"):
        return "\n\n".join(parts)

    parts.append(build_l2_analytic_rubric_and_anchor(essay_set))

    if base_rung.startswith("L2_nodiag"):
        return "\n\n".join(parts)

    # L3 variants: L3_expert, L3_no_ling, L3_no_anchors
    include_anchors = "no_anchors" not in base_rung
    include_ling = "no_ling" not in base_rung

    if include_anchors:
        parts.append(ADJACENT_BOUNDARY_CONTRASTS[essay_set])

    if include_ling:
        ling_block = essay_item.get("ling_feature_block") or ""
        if ling_block:
            parts.append(ling_block)

    return "\n\n".join(parts)


def get_essay_prompt_text(essay_set: int) -> str:
    emd = _load_essay_meta()
    return str(emd.essay_set_descriptions[int(essay_set) - 1]["prompt"]).strip()


def format_asap_messages(
    prompt_cfg: Dict[str, Any],
    essay_item: Dict[str, Any],
    *,
    rung_override: Optional[str] = None,
) -> tuple[str, str]:
    """Render (system_prompt, user_prompt) for an ASAP essay item from a prompt JSON cfg."""
    essay_set = int(essay_item["essay_set"])
    meta = SET_METADATA[essay_set]
    version = rung_override or str(prompt_cfg.get("version") or "L0_naive")
    tier_assets = render_tier_assets(version, essay_item)

    system_prompt = "\n".join(prompt_cfg.get("system", []))
    user_tmpl = "\n".join(prompt_cfg.get("userTemplate", []))

    essay_prompt_text = get_essay_prompt_text(essay_set)
    r_min = int(essay_item.get("r_min", meta["r_min"]))
    r_max = int(essay_item.get("r_max", meta["r_max"]))

    rendered_user = (
        user_tmpl.replace("{essay_set}", str(essay_set))
        .replace("{genre}", str(meta["genre"]))
        .replace("{r_min}", str(r_min))
        .replace("{r_max}", str(r_max))
        .replace("{essay_prompt}", essay_prompt_text)
        .replace("{tier_assets}", tier_assets)
        .replace("{essay}", str(essay_item["essay"]))
    )
    # Collapse excess blank lines when tier_assets is empty (L0_naive)
    while "\n\n\n" in rendered_user:
        rendered_user = rendered_user.replace("\n\n\n", "\n\n")
    return system_prompt, rendered_user.strip()
