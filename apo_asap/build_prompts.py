#!/usr/bin/env python3
"""Generate strictly nested ASAP Specificity Ladder & R2R prompt JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from apo_asap.constants import PROMPTS_DIR

L0_SYSTEM: List[str] = [
    "You are an expert automated essay scorer for Grades 7-10 student writing across persuasive, source-dependent reading, and narrative prompts.",
    "Your task is to evaluate the student essay in response to the given prompt and assign a single resolved integer score strictly within the specified target range [R_min, R_max].",
    "Reason carefully before committing to a score, and return ONLY a valid JSON object matching the required output schema.",
]

L1_SYSTEM: List[str] = L0_SYSTEM + [
    "",
    "HOLISTIC BAND ALIGNMENT:",
    "- Ground your score in the holistic score-band descriptions provided below, matching the essay's overall quality to the appropriate integer level within [R_min, R_max].",
]

L2_SYSTEM: List[str] = L1_SYSTEM + [
    "",
    "RUBRIC-SCORING WORKFLOW (follow in order):",
    "1. Read the essay prompt (and source excerpt, if any) to identify all task demands and genre expectations.",
    "2. Extract concrete textual evidence from the student essay showing what the writer actually accomplished.",
    "3. Evaluate every analytic trait in the prompt's rubric against that evidence and compare with the mid-scale anchor summary.",
    "4. Synthesize the trait profile into a single resolved integer score within [R_min, R_max].",
]

L3_LING_RULE: List[str] = [
    "- Calibrated Linguistic-Feature Cross-Check: Consult the calibrated linguistic features (WORD_COUNT, SENTENCE_COUNT, LEMMA_COUNT, COMPLEX_WORDS_DC, HAPAX) contextualized against held-out dev quartiles as a calibration sanity check, never as a mechanical proxy for quality.",
]

L3_ANCHOR_RULE: List[str] = [
    "- Adjacent-Band Tie-Breaker Audit: Before finalizing your score, test the set-specific adjacent-band boundary contrasts to resolve borderline cases accurately.",
]

L3_SHARED_DIAG_RULES: List[str] = [
    "- Anti-Length-Gaming Rule: Lengthy, repetitive filler, formulaic multi-paragraph padding, or off-topic verbosity CANNOT compensate for weak textual evidence, shallow development, or genre mismatch. Conversely, concise essays with accurate, insightful synthesis deserve full credit.",
    "- ASAP @ENTITY Redaction Rule: Placeholders such as @CAPS1, @PERSON1, @ORGANIZATION1, @LOCATION1, @DATE1, @TIME1, @NUM1, @MONTH1, and @PERCENT1 are official ASAP dataset anonymizations. NEVER penalize them as spelling, capitalization, vocabulary, or conventions errors.",
]

LADDER_USER_TEMPLATE: List[str] = [
    "---",
    "TASK",
    "---",
    "Grade the student essay below for Essay Set {essay_set} ({genre}).",
    "Resolved Target Integer Score Range: [{r_min}, {r_max}] (output an integer between {r_min} and {r_max}, inclusive).",
    "",
    "---",
    "ESSAY PROMPT",
    "---",
    "{essay_prompt}",
    "",
    "{tier_assets}",
    "",
    "---",
    "STUDENT ESSAY",
    "---",
    "{essay}",
    "",
    "---",
    "OUTPUT FORMAT (STRICT)",
    "---",
    "Return ONLY the following JSON object. No markdown fences. No text outside the JSON.",
    "",
    "{",
    '  "reasoning": "<concise justification grounding your evaluation in the essay and prompt criteria>",',
    '  "score": <integer in [{r_min}, {r_max}]>',
    "}",
]

R2R_CRITIC_CFG: Dict[str, object] = {
    "version": "asap_r2r_critic",
    "system": [
        "You are a senior psychometric adjudication auditor reviewing a draft automated essay score WITHOUT access to any ground-truth label.",
        "Audit the draft response against the prompt, rubric, adjacent-band boundary contrasts, and ASAP scoring rules.",
        "Be conservative: only recommend REVISE when there is clear evidence of a range/format error, missing textual grounding, @ENTITY redaction mispenalization, length-gaming inflation/deflation, or a clear adjacent-band mismatch.",
        "Return ONLY valid JSON.",
    ],
    "userTemplate": [
        "---",
        "ESSAY PROMPT (Set {essay_set}, {genre}, Target Range [{r_min}, {r_max}])",
        "---",
        "{essay_prompt}",
        "",
        "{tier_assets}",
        "",
        "---",
        "STUDENT ESSAY",
        "---",
        "{essay}",
        "",
        "---",
        "DRAFT EVALUATION TO AUDIT",
        "---",
        "Draft Score: {draft_score}",
        "Draft Reasoning: {draft_reasoning}",
        "",
        "---",
        "AUDIT CHECKLIST (label-free)",
        "---",
        "1. Schema & Range: Is draft_score a strict integer inside [{r_min}, {r_max}]?",
        "2. Textual Evidence: Does draft_reasoning cite concrete evidence from the essay for the relevant rubric traits/task demands?",
        "3. Anti-Length-Gaming & @ENTITY Check: Did the draft inflate a repetitive/off-topic long essay, under-credit a concise high-insight essay, or wrongly penalize @CAPS/@PERSON/@NUM anonymization placeholders?",
        "4. Adjacent-Band Boundary Check: Does the draft score align with the set-specific adjacent-band boundary contrasts?",
        "",
        "Return ONLY this JSON object:",
        "{",
        '  "verdict": "PASS" or "REVISE",',
        '  "issues": ["<short specific issue strings, or empty list if PASS>"],',
        '  "suggested_adjustment": "NONE" or "HIGHER" or "LOWER",',
        '  "critique": "<concise actionable critique referencing rubric criteria and essay evidence>"',
        "}",
    ],
}

R2R_REFINER_CFG: Dict[str, object] = {
    "version": "asap_r2r_refiner",
    "system": L2_SYSTEM
    + ["", "EXPERT DIAGNOSTIC & CALIBRATION RULES:"]
    + L3_ANCHOR_RULE
    + L3_LING_RULE
    + L3_SHARED_DIAG_RULES
    + [
        "",
        "REVISION INSTRUCTION:",
        "- Carefully review your previous draft and the independent auditor's critique. Fix all valid issues while preserving accurate judgments, and return ONLY the revised JSON object.",
    ],
    "userTemplate": [
        "---",
        "TASK (REVISION)",
        "---",
        "Revise your draft score for Essay Set {essay_set} ({genre}) on target range [{r_min}, {r_max}] in light of the label-free audit critique below.",
        "",
        "---",
        "ESSAY PROMPT",
        "---",
        "{essay_prompt}",
        "",
        "{tier_assets}",
        "",
        "---",
        "STUDENT ESSAY",
        "---",
        "{essay}",
        "",
        "---",
        "PREVIOUS DRAFT",
        "---",
        "Draft Score: {draft_score}",
        "Draft Reasoning: {draft_reasoning}",
        "",
        "---",
        "AUDITOR CRITIQUE",
        "---",
        "{critic_feedback}",
        "",
        "---",
        "OUTPUT FORMAT (STRICT)",
        "---",
        "Return ONLY the following JSON object. No markdown fences. No text outside the JSON.",
        "",
        "{",
        '  "reasoning": "<revised justification addressing the audit points>",',
        '  "score": <integer in [{r_min}, {r_max}]>',
        "}",
    ],
}


def build_all_prompts(out_dir: Path = PROMPTS_DIR) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    configs: Dict[str, Dict[str, object]] = {
        "asap_L0_naive": {
            "version": "asap_L0_naive",
            "system": L0_SYSTEM,
            "userTemplate": LADDER_USER_TEMPLATE,
        },
        "asap_L1_defs": {
            "version": "asap_L1_defs",
            "system": L1_SYSTEM,
            "userTemplate": LADDER_USER_TEMPLATE,
        },
        "asap_L2_nodiag": {
            "version": "asap_L2_nodiag",
            "system": L2_SYSTEM,
            "userTemplate": LADDER_USER_TEMPLATE,
        },
        "asap_L3_expert": {
            "version": "asap_L3_expert",
            "system": L2_SYSTEM
            + ["", "EXPERT DIAGNOSTIC & CALIBRATION RULES:"]
            + L3_ANCHOR_RULE
            + L3_LING_RULE
            + L3_SHARED_DIAG_RULES,
            "userTemplate": LADDER_USER_TEMPLATE,
        },
        "asap_L3_no_ling": {
            "version": "asap_L3_no_ling",
            "system": L2_SYSTEM
            + ["", "EXPERT DIAGNOSTIC & CALIBRATION RULES:"]
            + L3_ANCHOR_RULE
            + L3_SHARED_DIAG_RULES,
            "userTemplate": LADDER_USER_TEMPLATE,
        },
        "asap_L3_no_anchors": {
            "version": "asap_L3_no_anchors",
            "system": L2_SYSTEM
            + ["", "EXPERT DIAGNOSTIC & CALIBRATION RULES:"]
            + L3_LING_RULE
            + L3_SHARED_DIAG_RULES,
            "userTemplate": LADDER_USER_TEMPLATE,
        },
        "asap_r2r_critic": R2R_CRITIC_CFG,
        "asap_r2r_refiner": R2R_REFINER_CFG,
    }

    written: List[Path] = []
    for name, cfg in configs.items():
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    paths = build_all_prompts()
    for p in paths:
        print(f"Wrote {p}")
