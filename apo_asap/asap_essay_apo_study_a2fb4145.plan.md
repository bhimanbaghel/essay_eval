---
name: ASAP Essay APO Study
overview: "Replicate and stress-test the ACL Expert-Domain Prompt Optimization study (F1-F3: specificity ladder, GEPA vs ACE optimization failure modes, feedback crossover, and test-time compute vs APO Pareto frontier) on the 8-prompt ASAP automated essay scoring benchmark in /ix1/xli/bkb45/essay_eval using local vLLM Qwen models with zero LLM-judge circularity."
todos:
  - id: asap-data-and-splits
    content: Stage cluster ASAP 5-split data and precompute ling_features.py into essay_eval/apo_asap/data/ with Set 6 anchor deduplication, Split 4 calibration quantiles, and 4-fold stratified CV splits (48 train / 32 select / 64 test per fold)
    status: pending
  - id: asap-scorer-and-feedback
    content: Implement programmatic psychometric scorer (apo_asap/scorer.py) with verified [R_min, R_max] ranges (fixing Set 1 parity and Set 7 [0,24] scale), instance-level soft_qwk, full-denominator Macro/Per-Set QWK, and leak-free 3-mode feedback formatters
    status: pending
  - id: asap-specificity-ladder
    content: Author strictly nested 4-rung ASAP Prompt Specificity Ladder (L0_naive, L1_defs, L2_nodiag, L3_expert with anchor tie-breakers + calibrated ling_features + anti-length/@ENTITY rules) and R2R(L3) critic/refiner prompts
    status: pending
  - id: asap-gepa-ace-ttc-harnesses
    content: Build gepa_asap/, ace_asap/, and ttc_asap.py harnesses reusing Events local vLLM providers, LoggingReflectionLM, verbatim <think> capture, dynamic max_tokens shrink, and Pitt CRC 2-GPU SLURM scripts
    status: pending
  - id: asap-eval-audit-and-tests
    content: Add apo_paired_eval_asap.py, apo_reasoning_audit_asap.py (10k set-stratified bootstrap CIs, Pareto token accounting, D16 edit/bloat/<think> audit), and unit test suite covering all 8 legacy essay_eval bug fixes
    status: pending
  - id: asap-phase0-and-experiments
    content: Execute Phase-0 validation gates (Gate 1 L0-L3 QWK progression, Gate 2 R2R critic check, Gate 3 8-essay GEPA/ACE <think> smoke) followed by 4-fold Exp 1 grid and Folds 0-1 Exp 2A/2B ablations
    status: pending
isProject: false
---

# ASAP Automated Essay Scoring (`essay_eval`) APO Study Plan

## 1. Scientific Goal and Role in the Multi-Domain ACL Study

This plan extends *"Hand-Craft, Optimize, or Refine? Balancing Human Effort and Compute in Expert-Domain Prompt Optimization"* (`[/ix1/xli/bkb45/6b19ffc15641c41e466d2ebc/acl_latex.tex](/ix1/xli/bkb45/6b19ffc15641c41e466d2ebc/acl_latex.tex)`) and the companion SEFORA plan (`[/ihome/xli/bkb45/.cursor/plans/education_domain_apo_study_5acb53cf.plan.md](/ihome/xli/bkb45/.cursor/plans/education_domain_apo_study_5acb53cf.plan.md)`) to a second human-annotated education benchmark: **ASAP Automated Essay Scoring** in `[/ix1/xli/bkb45/essay_eval](/ix1/xli/bkb45/essay_eval)` (Hou et al., PMLR v273, 2025).

- **Eliminates `optimizer == judge` circularity**: Ground truth comes from human-resolved K-12 `domain1_score` ratings across 8 official ASAP writing prompts (Grades 7-10; Persuasive `Sets 1-2`, Source-Dependent Reading Responses `Sets 3-6`, Narrative `Sets 7-8`). Every train, selection, and held-out test metric is 100% programmatic.
- **Orthogonal output regime**: Together with `STRIVE` (psycholinguistic span extraction) and `SEFORA` (multi-label formative feedback classification), `ASAP` adds **multi-scale ordinal psychometric rubric scoring (`Quadratic Weighted Kappa`, `QWK`)**, testing whether `F1` (diminishing/negative APO returns on `L3_expert` and test-time compute Pareto dominance), `F2` (whole-prompt rewrite paraphrasing/breakage vs ACE playbook bloat and feedback-granularity crossover), and `F3` (single-shot `pass@1` execution ceiling vs `Agg@8` / `R2R`) generalize across three distinct task structures.
- **Zero-modification repository policy**: `[/ix1/xli/bkb45/Events](/ix1/xli/bkb45/Events)`, `[/ix1/xli/bkb45/6b19ffc15641c41e466d2ebc](/ix1/xli/bkb45/6b19ffc15641c41e466d2ebc)`, and all existing collaborator files inside `[/ix1/xli/bkb45/essay_eval](/ix1/xli/bkb45/essay_eval)` remain untouched. All new code lives in `[/ix1/xli/bkb45/essay_eval/apo_asap/](/ix1/xli/bkb45/essay_eval/apo_asap/)`.

## 2. Locked Design Choices (Aligned with `Events` + `SEFORA`)

- **Cross-Set Scope (`unified_8set_4fold`)**: Optimize **one unified cross-set meta-grading `system` prompt** per `(tier, fold)` across all 8 ASAP essay sets (`Sets 1-8`), while `userTemplate` injects each essay's prompt text, verified resolved integer score range `[R_min, R_max]`, and tier-matched rubric/anchor/feature assets. This matches `Events` and `SEFORA` compute budgets (`32` total Exp 1 optimization runs across `2 optimizers x 4 tiers x 4 folds`) and tests whether APO learns generalizable rubric-adjudication methodology rather than single-prompt memorization.
- **Tier-Neutral Output & `L3_expert` Design (`holistic_int_l3_ling_diag`)**: Every tier (`L0_naive..L3_expert`) outputs the exact same strict JSON object `{"reasoning": "<concise justification>", "score": <int>}` directly on the set's resolved `domain1_score` integer range `[R_min, R_max]`. `"reasoning"` is stripped before scoring and contains zero `L3` check names at `L0`/`L1`. `L3_expert` adds official human-anchor adjacent-band boundary diagnostics plus Hou et al. (2025) calibrated linguistic features (`WORD_COUNT`, `SENTENCE_COUNT`, `LEMMA_COUNT`, `COMPLEX_WORDS_DC`, `HAPAX`) and anti-length-gaming / `@ENTITY` redaction rules.
- **Model Pairing & Standalone Harnesses**: Identical to `Events` (`[/ix1/xli/bkb45/Events/inference/providers.py](/ix1/xli/bkb45/Events/inference/providers.py)`): `Qwen/Qwen3-30B-A3B-Instruct-2507` task predictor (`temperature=0.0` greedy, `0.7` for `k=8` sampling) on GPU 0 + `Qwen/Qwen3.8-27B` thinking optimizer/critic (`reasoning_effort` normalized `high -> medium`, `max_tokens=8192`) on GPU 1, using standalone `gepa-0.1.4` (`LoggingReflectionLM`) and `ACE` (`[/ix1/xli/bkb45/GEAR/ace-framework](/ix1/xli/bkb45/GEAR/ace-framework)`).

## 3. Audit of Legacy `essay_eval` Bugs Resolved in `apo_asap/`

Our inspection of `[/ix1/xli/bkb45/essay_eval](/ix1/xli/bkb45/essay_eval)` uncovered eight concrete bugs and protocol hazards that `apo_asap/` fixes cleanly without modifying legacy scripts:

- **Missing `./data/` directory vs cluster-resident dataset**: `./data/` is gitignored and absent in `[/ix1/xli/bkb45/essay_eval](/ix1/xli/bkb45/essay_eval)`, but the complete Taghipour & Ng 5-split ASAP dataset (`12,974` essays across `Sets 1-8`, columns `essay_id, essay_set, essay, score, split`) is world-readable on the cluster at `[/ihome/dvillarreal/alc307/projects/Multi-Scale-BERT-AES/ASAP/init/asap_5_splits.csv](/ihome/dvillarreal/alc307/projects/Multi-Scale-BERT-AES/ASAP/init/asap_5_splits.csv)`. `apo_asap/prepare_data.py` stages a read-only local copy and precomputes `[/ix1/xli/bkb45/essay_eval/ling_features.py](/ix1/xli/bkb45/essay_eval/ling_features.py)` features.
- **Hardcoded user credentials crash on import**: `[/ix1/xli/bkb45/essay_eval/eval.py](/ix1/xli/bkb45/essay_eval/eval.py)` (lines 57-64) hardcodes `home_dir = '/ihome/xli/joh227/'` and indexes `['personal']` / `['group']` API keys at module import time. Replaced by local vLLM endpoints.
- **Blank holistic rubric bug**: `[/ix1/xli/bkb45/essay_eval/eval.py](/ix1/xli/bkb45/essay_eval/eval.py)` (lines 438-440) comments out `# rubric = "\n- Here are some grading reference: " + rubric` and passes `rubric = ""` whenever `fine_grained == False`, leaving `"Grade the given essay using the following rubric: ."` blank in `asap_default`.
- **Missing `ASAP++` rubric key crash**: `[/ix1/xli/bkb45/essay_eval/eval.py](/ix1/xli/bkb45/essay_eval/eval.py)` (line 190) sets `fine_grained_rubric_key = "fine_grained_rubric_asap_pp"`, raising `KeyError` because `[/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py](/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py)` stores analytic trait rubrics under `"fine_grained_rubric"`.
- **Set 1 parity distortion & Set 7 scale mismatch**:
  - On `Set 1` (`domain1_score` in `[2, 12]`), `get_final_score1` in `[/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py](/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py)` (lines 4-5) doubles a single integer `1..6` prediction into `{2, 4, 6, 8, 10, 12}`, making odd human scores `{3, 5, 7, 9, 11}` unreachable.
  - On `Set 7`, `essay_set_7["score_ranges"]` in `[/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py](/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py)` (line 1656) declares `(0, 30)`, whereas raw Kaggle ASAP `domain1_score` in `asap_5_splits.csv` sums four `0..3` traits across two raters without `2x` weighting on `Ideas`, making the true scale **`[0, 24]`** (observed `[2, 24]`). `apo_asap/` uses verified `domain1_score` scales across all 8 sets: `Set 1: [2, 12]`, `Set 2: [1, 6]`, `Set 3: [0, 3]`, `Set 4: [0, 3]`, `Set 5: [0, 4]`, `Set 6: [0, 4]`, `Set 7: [0, 24]`, `Set 8: [0, 60]`.
- **Set 6 official guide example overlap**: Prefix deduplication against `asap_5_splits.csv` detected **1** essay in `examples_set_6` (`[/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py](/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py)`) present in the corpus. `apo_asap/prepare_data.py` removes any corpus essay matching `examples_set_1..8` before sampling splits.
- **Silent filtering of invalid outputs inflates `QWK`**: `[/ix1/xli/bkb45/essay_eval/src/eval_qwk.py](/ix1/xli/bkb45/essay_eval/src/eval_qwk.py)` (line 90) filters `dp['score_pred'] != -1` before `cohen_kappa_score`, rewarding prompts that fail to parse on hard essays. `apo_asap/scorer.py` never drops rows (`soft_qwk = 0.0` on invalid/out-of-range outputs; full-denominator `QWK` maps invalid outputs to deterministic set-prior integer midpoint so collapsed prompts yield `QWK = 0.0`, alongside explicit `invalid_json_rate`).
- **Fragile 2-pass LLM parser & single-digit regex**: `[/ix1/xli/bkb45/essay_eval/eval.py](/ix1/xli/bkb45/essay_eval/eval.py)` (lines 129, 267, 520) and `[/ix1/xli/bkb45/essay_eval/src/fine_grained_prompts.py](/ix1/xli/bkb45/essay_eval/src/fine_grained_prompts.py)` (line 106, malformed JSON example) run a second LLM call to parse outputs and use `\d` (failing on two-digit scores `10..60`). Replaced by single-pass `extract_json`.

## 4. Architecture and Data Flow

```mermaid
flowchart TD
    subgraph dataLayer [Leak-Free ASAP Data and Features]
        rawCSV["asap_5_splits.csv (12,974 essays, Sets 1-8)"] --> dedup["Exclude Set 6 Anchor Overlap + Split 4 Calibration Pool"]
        dedup --> calibPool["Split 4 Dev Pool (ling_features quantiles only)"]
        dedup --> cvSplits["4-Fold Stratified Splits (Splits 0-3: 48 train / 32 select / 64 test per fold)"]
    end

    subgraph ladderLayer [4-Rung ASAP Prompt Specificity Ladder]
        L0["L0_naive: Prompt + Essay + [R_min, R_max]"] --> L1["L1_defs: + Holistic Score-Band Summaries"]
        L1 --> L2["L2_nodiag: + Analytic Trait Rubric + Grading Workflow + 1 Mid Anchor"]
        L2 --> L3["L3_expert: + Adjacent-Band Tie-Breakers + Calibrated Ling Features + Anti-Length/Entity Rules"]
    end

    subgraph optLayer [2-GPU Local vLLM Optimization and Test-Time Compute]
        predGPU["GPU 0: Qwen3-30B-A3B Predictor"]
        optGPU["GPU 1: Qwen3.8-27B Thinking Optimizer and R2R Critic"]
        cvSplits --> gepaRun["gepa_asap (max_metric_calls=250, LoggingReflectionLM)"]
        cvSplits --> aceRun["ace_asap (5 epochs, Playbook Curate + Dynamic Shrink)"]
        L3 --> ttcRun["Test-Time Compute: R2R(L3) + Median@8 + Oracle@8"]
        gepaRun <--> predGPU
        gepaRun <--> optGPU
        aceRun <--> predGPU
        aceRun <--> optGPU
        ttcRun <--> predGPU
        ttcRun <--> optGPU
    end

    subgraph evalLayer [Programmatic Psychometric Evaluation and Audit]
        gepaRun --> pairedEval["apo_paired_eval_asap.py (Macro/Per-Set QWK, soft_qwk, Bootstrap CIs, Pareto Tokens)"]
        aceRun --> pairedEval
        ttcRun --> pairedEval
        pairedEval --> d16Audit["apo_reasoning_audit_asap.py (Edit Taxonomy, Bloat, Verbatim Think Traces)"]
    end
```

## 5. Splits, Psychometric Scorer, and Specificity Ladder

### 5.1 Leak-Free 4-Fold Stratified Splits (`apo_asap/prepare_data.py`)
- **Calibration/Dev Pool (`split == 4`, `~2,595` essays)**: Strictly excluded from all CV folds; used only to compute set-specific quartile reference bands (25th/50th/75th percentiles) and Spearman correlations for `ling_features.py` (`WORD_COUNT`, `SENTENCE_COUNT`, `LEMMA_COUNT`, `COMPLEX_WORDS_DC`, `HAPAX`) injected in `L3_expert`.
- **4-Fold CV (`splits 0..3`)**:
  - **`test` (`64` essays/fold = `256` strictly disjoint test essays across 4 folds, `32` per essay set)**: Fold `f` draws `8` score-quantile-stratified essays per set from `split == f`.
  - **`train` (`48` essays/fold, `6` score-stratified essays per set)** and **`select` (`32` essays/fold, `4` quartile-stratified essays per set guaranteeing positive gold variance in every set)**: Drawn disjointly from `{0, 1, 2, 3} \ {f}` with deterministic seed `42 + f`.

### 5.2 Programmatic Scorer (`apo_asap/scorer.py`)
- **Instance-level `QWK`-aligned soft score (`soft_qwk`)** for minibatch APO reflection:
  - `soft_qwk(y_pred, y_true, s) = 1.0 - ((y_pred - y_true) / (R_max(s) - R_min(s))) ** 2` in `[0.0, 1.0]` for valid integer `y_pred in [R_min(s), R_max(s)]`, and `0.0` for invalid JSON, missing `"score"`, booleans/floats/strings, or out-of-range integers. Note that `1 - soft_qwk` equals the exact normalized quadratic-error numerator of `QWK`.
- **Selection objective on `select` (`N=32`)**:
  - `select_score = 0.5 * macro_set_qwk + 0.5 * mean_soft_qwk`, preventing constant-midpoint variance collapse (`QWK = 0.0`) while retaining smooth tie-breaking across `32`-item checkpoints.
- **Binary `GOLD` pass criterion (`within_band_pass`)**:
  - Valid JSON with `|y_pred - y_true| <= tol(s)` matching single-rater adjacency (`tol = 0` for `Sets 3-6` `[0,3]`/`[0,4]`; `tol = 1` for `Set 2` `[1,6]` and `Set 1` `[2,12]`; `tol = 2` for `Set 7` `[0,24]`; `tol = 5` for `Set 8` `[0,60]`).
- **Held-out `test` metrics**:
  - Primary: **Macro-Averaged Per-Set `QWK`** across `Sets 1-8` (pooled `32` test essays/set across 4 folds and mean of fold-level macro-`QWK`, with 10,000 set-stratified bootstrap 95% CIs).
  - Secondary: Per-set `QWK` (`Sets 1..8`), `mean_soft_qwk`, `within_band_pass` rate, Exact-Match rate, Normalized MAE (`|y_pred - y_true| / (R_max - R_min)`), and `invalid_json_rate`.

### 5.3 Strictly Nested 4-Rung Prompt Specificity Ladder (`apo_asap/prompts/asap_L{0..3}_*.json`)
All four rungs use the `Events` JSON prompt format (`{"version", "system", "userTemplate"}`) and enforce identical output JSON `{"reasoning": "...", "score": <int>}`:
- **`L0_naive`**: Unified bare instruction (`system`) + essay prompt, student essay, and target integer range `[R_min, R_max]` (`userTemplate`). Zero rubric text, matching `holistic_scoring_prompt1` / `asap_default`.
- **`L1_defs`**: `L0_naive` + concise official holistic score-band descriptions from `scoring_rubric` in `[/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py](/ix1/xli/bkb45/essay_eval/src/essay_meta_data.py)` mapped cleanly onto `[R_min, R_max]`.
- **`L2_nodiag`**: `L1_defs` + multi-step rubric-scoring workflow in `system` (read prompt -> extract textual evidence -> evaluate analytic traits -> map to resolved scale) + full analytic trait rubrics (`fine_grained_rubric` in `src/essay_meta_data.py`) + 1 mid-scale official guide anchor summary per set. Zero boundary tie-breakers and zero linguistic features.
- **`L3_expert`**: `L2_nodiag` + **expert diagnostic & calibration rules**:
  - Adjacent-band boundary contrasts distilled from human adjudicator rationales in `examples_set_1..8` (`src/essay_meta_data.py`, e.g., generic 5-paragraph repetition vs concrete support in Persuasive `Sets 1-2`; literal paraphrase vs text-anchored inference in Source-Dependent `Sets 3-6`; narrative pacing/voice vs conventions weighting in `Sets 7-8`).
  - Precomputed Hou et al. (2025) linguistic features (`WORD_COUNT`, `SENTENCE_COUNT`, `LEMMA_COUNT`, `COMPLEX_WORDS_DC`, `HAPAX`) contextualized against `split == 4` set-specific quartile bands.
  - Explicit **anti-length-gaming rule** (long off-topic/repetitive prose cannot override trait deficits) and **ASAP `@ENTITY` redaction rule** (`@CAPS1`, `@PERSON1`, `@ORGANIZATION1`, `@NUM1` are official anonymization placeholders, never spelling/punctuation errors).

## 6. Leak-Free Feedback Modes, Optimizers, and Test-Time Compute

### 6.1 Three-Level Feedback Formatter (`apo_asap/feedback.py`, Zero Rubric Leakage into `L0`)
- **`binary_pass_fail`**: `"GOLD (score=0.96, within tolerance)"` or `"FAIL (score=0.44, outside tolerance)"` — zero gold score value or direction leaked.
- **`verdicts_directional`**: Adds scale-normalized directional magnitude only (`"Format: valid JSON; Range: [2, 12]; Direction: OVER-SCORED by +2 points (1.0 band above target)"` or `"UNDER-SCORED by -1 point"` or `"INVALID_JSON / OUT_OF_RANGE"`). Never quotes rubric text.
- **`full_rationale`**: Adds programmatic diagnostic comparison against the gold score band (`direction + magnitude + distance from set median + whether essay length / redaction tokens coincided with over/under-scoring`), without pasting `L2`/`L3` rubric strings when optimizing `L0_naive`.

### 6.2 `GEPA` (`apo_asap/gepa_asap/`) and `ACE` (`apo_asap/ace_asap/`) Parity
- **`gepa_asap/run_train.py`**: Wraps `gepa.optimize` (`gepa-0.1.4`) optimizing `system` only (`userTemplate` locked), `max_metric_calls=250`, `reflection_minibatch_size=4` (genre-balanced across Persuasive/Source/Narrative), and `LoggingReflectionLM` from `[/ix1/xli/bkb45/Events/gepa_strive/reflection_lm.py](/ix1/xli/bkb45/Events/gepa_strive/reflection_lm.py)` capturing verbatim `<think>` traces.
- **`ace_asap/run_train.py`**: Wraps `ACE` (`[/ix1/xli/bkb45/GEAR/ace-framework](/ix1/xli/bkb45/GEAR/ace-framework)`) with `_install_offline_tiktoken_fallback`, `patch_ace_timed_llm_call` (dynamic `max_tokens` shrink on vLLM HTTP 400 overflow + `<think>` trace logging), `num_epochs=5` (`240` rollout steps), `eval_steps=24` (`10` `select` checkpoints), and `playbook_inject.py`.

### 6.3 Test-Time Compute Levers (`apo_asap/ttc_asap.py`)
- **`R2R(L3)` (Label-Free Rubric Critique & Refine)**: `Qwen3.8-27B` critic audits `Qwen3-30B-A3B`'s draft `{"reasoning", "score"}` without gold labels for (1) valid integer inside `[R_min, R_max]`, (2) textual evidence cited for each analytic trait, (3) length-gaming or `@ENTITY` redaction mispenalization, and (4) adjacent-band tie-breaker alignment (`max_iterations=3`, `stop_on_pass=True`).
- **`Self-Consistency Agg@8` (`Median@8` & `RoundedMean@8`)**: `k=8` sampled rollouts (`temperature=0.7`) aggregated via rounded median (primary) and rounded mean across valid predictions, directly testing variance reduction on `QWK`.
- **`Oracle pass@8`**: Best single rollout among `k=8` by `soft_qwk` against gold (`F3` single-shot execution ceiling).

## 7. Staged Execution Matrix and Phase-0 Go/No-Go Gates

### Phase 0: Data Staging & Sequential Validation Gates (~25 min on 1 `rtx6k` 2-GPU node)
- **Gate 1 (Rubric Ladder Signal Gate on Fold 0 `select` + `test`)**: Evaluate `RB(L0_naive)`, `RB(L1_defs)`, `RB(L2_nodiag)`, and `RB(L3_expert)` with `Qwen3-30B-A3B`. Require `RB(L3_expert) > RB(L0_naive)` by at least `+0.08` Macro-`QWK` and `+0.03` `soft_qwk`, plus monotonic or near-monotonic progression (`L0 <= L1 <= L2 <= L3`) and `>= 98%` valid JSON rate before launching APO.
- **Gate 2 (Label-Free `R2R(L3)` Critic Gate on Fold 0 `select`)**: Verify `R2R(L3)` does not degrade `RB(L3_expert)` on `select` (`N=32`) and maintains `< 35%` false-positive score-flip rate on already-accurate drafts.
- **Gate 3 (`GEPA` + `ACE` 8-Essay Smoke & `<think>` Log Gate)**: Run 8-essay smoke optimization (`1` per set) confirming non-empty `reflection_calls.jsonl` / `ace_llm_calls.jsonl` `<think>` traces, zero `userTemplate` mutation, and checkpoint selection wiring.

### Phase 1: Experiment 1 — Full Symmetric 4-Fold Specificity Ladder (`F1`, `F2`, `F3`)
- **Static Baselines (`RB`)**: `4 tiers x 4 folds` (`256` pooled disjoint test essays, `32` per ASAP set).
- **`GEPA` & `ACE` Full Grid**: `2 optimizers x 4 tiers (L0..L3) x 4 folds = 32` optimization jobs under `verdicts_directional` feedback (`~35-45 min` per job on 2x `rtx6k`).
- **Test-Time Compute Suite on `L3_expert` (`4 folds`)**: `R2R(L3)`, `Median@8(L3)`, `RoundedMean@8(L3)`, and `Oracle@8(L3)` (`+ k=8` on `L1_defs` and best optimized `L3` prompt for the `F3` single-shot ceiling table).

### Phase 2: Experiment 2 — Controlled Mechanism Ablations (Folds 0-1)
- **Exp 2A (Feedback Granularity Crossover)**: `GEPA` and `ACE` on `{L0_naive, L1_defs, L3_expert} x {binary_pass_fail, verdicts_directional, full_rationale}` (`Folds 0-1`).
- **Exp 2B (`L3` Linguistic-Feature vs Anchor-Diagnostic Decomposition & Self-Reflection)**:
  - Ablate `RB(L3_no_ling)` vs `RB(L3_no_anchors)` vs full `RB(L3_expert)` to isolate the gain from Hou et al. (2025) linguistic features vs official anchor tie-breakers.
  - Optimizer ablation comparing `Qwen3.8-27B` thinking vs `Qwen3-30B-A3B` self-reflection on `{L1_defs, L3_expert}` (`Folds 0-1`).

### Phase 3: Paired Evaluation, Token-Compute Pareto Frontier, and D16 Audit
- `[/ix1/xli/bkb45/essay_eval/apo_asap/apo_paired_eval_asap.py](/ix1/xli/bkb45/essay_eval/apo_asap/apo_paired_eval_asap.py)`: Computes Macro-`QWK`, per-set `QWK` (`Sets 1-8`), `soft_qwk`, `within_band_pass`, Exact-Match, Normalized MAE, `invalid_json_rate`, 10,000 set-stratified bootstrap CIs, and cumulative prompt + completion + `<think>` token accounting.
- `[/ix1/xli/bkb45/essay_eval/apo_asap/apo_reasoning_audit_asap.py](/ix1/xli/bkb45/essay_eval/apo_asap/apo_reasoning_audit_asap.py)`: Runs the `Events` D16 edit-type classifier (`seed_paraphrase` TF-IDF cosine `>= 0.45`, `length_bias_rule`, `rubric_restatement`, `schema_constraint`), ACE playbook word-bloat tracker, and `<think>` reasoning trace auditor.