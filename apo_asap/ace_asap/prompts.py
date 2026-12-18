"""ASAP-specific ACE Generator / Reflector / Curator prompt templates.

Placeholder contracts match GEAR ace-framework call sites:
  Generator: format(playbook, reflection, question, context)
  Reflector (GT): format(context, question, predicted, ground_truth, env_feedback, bullets)
  Reflector (no GT): format(context, question, predicted, env_feedback, bullets)
  Curator: named kwargs (current_step, total_samples, token_budget, playbook_stats,
                         recent_reflection, current_playbook, question_context)
"""

ASAP_EMPTY_PLAYBOOK = """## STRATEGIES & INSIGHTS

## SCALE & CALIBRATION

## PROMPT-TYPE & SOURCE GROUNDING

## LINGUISTIC & ENTITY HANDLING

## COMMON MISTAKES TO AVOID

## OTHERS"""

ASAP_SECTION_SLUGS = {
    "strategies_and_insights": "str",
    "scale_and_calibration": "scl",
    "prompt_type_and_source_grounding": "src",
    "linguistic_and_entity_handling": "lng",
    "common_mistakes_to_avoid": "mis",
    "others": "oth",
}

GENERATOR_PROMPT = """Follow the system instructions, the learned playbook, and any reflection from prior attempts.
Return ONLY valid JSON matching the requested output format (no markdown fences, no extra text).

When a playbook bullet helps guide your scoring decision, cite its ID inside the "reasoning" field (e.g. [str-00001], [scl-00002]).

--- SYSTEM INSTRUCTIONS ---
{3}

--- LEARNED PLAYBOOK ---
{0}

--- REFLECTION FROM PREVIOUS ATTEMPTS ---
{1}

--- ESSAY & SCORING TASK ---
{2}

--- YOUR RESPONSE ---
Return ONLY valid JSON: {{"reasoning": "<concise justification>", "score": <integer in [R_min, R_max]>}}."""

REFLECTOR_PROMPT = """You are an expert automated-essay-scoring analyst diagnosing a scoring attempt across ASAP Sets 1-8.

GOLD tolerance means the predicted integer score is within the set's within-band tolerance (tol=1 for Set 1/2, tol=0 for Sets 3-6, tol=2 for Set 7, tol=5 for Set 8).

**Instructions:**
- Read the task instructions, the essay task, and the model's predicted output
- Use the programmatic environment feedback to diagnose whether the error came from format/range violations, scale calibration, length-gaming inflation/deflation, @ENTITY redaction mispenalization, source-grounding errors, or genre mismatch
- Produce a concise, generalizable insight transferable across ALL 8 ASAP sets (do NOT hardcode prompt-specific story details or gold labels)
- Tag each playbook bullet used as helpful, harmful, or neutral

**Task Instructions:**
{0}

**Essay & Scoring Task:**
{1}

**Model's Predicted Output:**
{2}

**Ground Truth / Reference (if any):**
{3}

**Programmatic Feedback:**
{4}

**Playbook Bullets Used:**
{5}

Respond ONLY with this JSON object (no markdown):
{{
  "reasoning": "Concise diagnosis of the scoring attempt",
  "error_identification": "Format/range issue, over-scoring, under-scoring, or accurate match",
  "root_cause_analysis": "Why the model predicted this score relative to the feedback",
  "correct_approach": "What calibration or evidence-checking strategy should be applied",
  "key_insight": "A concise reusable cross-set rule for future essays",
  "bullet_tags": [
    {{"id": "str-00001", "tag": "helpful"}},
    {{"id": "mis-00002", "tag": "harmful"}}
  ]
}}"""

REFLECTOR_PROMPT_NO_GT = """You are an expert automated-essay-scoring analyst diagnosing a scoring attempt across ASAP Sets 1-8.

GOLD tolerance means the predicted integer score is within the set's within-band tolerance (tol=1 for Set 1/2, tol=0 for Sets 3-6, tol=2 for Set 7, tol=5 for Set 8).

**Instructions:**
- Use the programmatic environment feedback to diagnose format/range violations, over-scoring/under-scoring calibration drift, length-gaming bias, @ENTITY redaction mispenalization, or weak textual grounding
- Produce a concise, generalizable insight transferable across ALL 8 ASAP sets (never memorize prompt-specific stories)
- Tag playbook bullets used as helpful, harmful, or neutral

**Task Instructions:**
{0}

**Essay & Scoring Task:**
{1}

**Model's Predicted Output:**
{2}

**Programmatic Feedback:**
{3}

**Playbook Bullets Used:**
{4}

Respond ONLY with this JSON object (no markdown):
{{
  "reasoning": "Concise diagnosis of the scoring attempt",
  "error_identification": "Format/range issue, over-scoring, under-scoring, or accurate match",
  "root_cause_analysis": "Why the model predicted this score relative to the feedback",
  "correct_approach": "What calibration or evidence-checking strategy should be applied",
  "key_insight": "A concise reusable cross-set rule for future essays",
  "bullet_tags": [
    {{"id": "str-00001", "tag": "helpful"}},
    {{"id": "mis-00002", "tag": "harmful"}}
  ]
}}"""

CURATOR_PROMPT = """You are a master curator of an automated-essay-scoring playbook used across ALL 8 ASAP prompts (persuasive Sets 1-2, source-dependent reading Sets 3-6, narrative Sets 7-8).

**CRITICAL: Respond with valid JSON only. No markdown.**

**Instructions:**
- Read the reflections and check whether each insight is already covered in the current playbook
- Only ADD genuinely new, reusable cross-set rules (or UPDATE/MERGE to sharpen existing ones without bloat)
- NEVER hardcode essay-specific facts, gold scores, or prompt-specific rubric tables
- Preserve strict JSON output discipline: `{{"reasoning": "...", "score": <int>}}`
- If nothing genuinely new is needed, return `"operations": []`

**System Context:**
{question_context}

**Recent Reflections:**
{recent_reflection}

**Current Playbook:**
{current_playbook}

**Current Playbook Stats:**
{playbook_stats}

**Training Progress:**
- Sample {current_step} out of {total_samples}
- Total token budget: {token_budget} tokens

**Available ADD sections (snake_case):**
strategies_and_insights, scale_and_calibration, prompt_type_and_source_grounding, linguistic_and_entity_handling, common_mistakes_to_avoid, others

**RESPONSE FORMAT:**
{{
  "reasoning": "[concise curation rationale]",
  "operations": [
    {{
      "type": "ADD",
      "section": "scale_and_calibration",
      "content": "[new generalizable rule]"
    }}
  ]
}}"""

CURATOR_PROMPT_NO_GT = """You are a master curator of an automated-essay-scoring playbook used across ALL 8 ASAP prompts (persuasive Sets 1-2, source-dependent reading Sets 3-6, narrative Sets 7-8).

Reflections come from programmatic feedback that will NOT be available at test time — extract only generalizable cross-set strategies.

**CRITICAL: Respond with valid JSON only. No markdown.**

**Instructions:**
- Read the reflections and avoid adding duplicate or bloated rules
- Only ADD genuinely new, actionable cross-set calibration or evidence-checking rules
- NEVER hardcode essay-specific facts or prompt-specific rubric tables
- If nothing genuinely new is needed, return `"operations": []`

**System Context:**
{question_context}

**Recent Reflections:**
{recent_reflection}

**Current Playbook:**
{current_playbook}

**Current Playbook Stats:**
{playbook_stats}

**Training Progress:**
- Sample {current_step} out of {total_samples}
- Total token budget: {token_budget} tokens

**Available ADD sections (snake_case):**
strategies_and_insights, scale_and_calibration, prompt_type_and_source_grounding, linguistic_and_entity_handling, common_mistakes_to_avoid, others

**RESPONSE FORMAT:**
{{
  "reasoning": "[concise curation rationale]",
  "operations": [
    {{
      "type": "ADD",
      "section": "scale_and_calibration",
      "content": "[new generalizable rule]"
    }}
  ]
}}"""
