# `apo_asap` — ASAP Automated Essay Scoring APO Study

Replicates and stress-tests the ACL Expert-Domain Prompt Optimization study (`F1–F3`) on the 8-prompt ASAP automated essay scoring benchmark (`Sets 1–8`) with zero LLM-judge circularity (100% programmatic `QWK` / `soft_qwk` scoring). Full study design and protocol: [`asap_essay_apo_study_a2fb4145.plan.md`](asap_essay_apo_study_a2fb4145.plan.md).

## Quickstart (Swapping Generator / Evaluator Model)

All data splits, calibration quantiles, linguistic features, and prompts are included in this repo under `apo_asap/data/` and `apo_asap/prompts/`. You only need local OpenAI-compatible vLLM endpoints (or compatible APIs):

- `--gen-model` / `--gen-port`: Task scoring model (default: `Qwen3-30B-A3B-Instruct-2507`).
- `--rc-model` / `--rc-port` (ACE) or `--reflection-model` / `--reflection-port` (GEPA) or `--critic-model` / `--critic-port` (R2R): Optimizer/critic model (default: `Qwen3.8-27B`).

Example single run (one `(method, rung, fold)` cell):

```bash
# ACE
python apo_asap/ace_asap/run_train.py \
  --train-data apo_asap/data/folds/fold0_train.jsonl \
  --val-data apo_asap/data/folds/fold0_select.jsonl \
  --seed-prompt apo_asap/prompts/asap_L3_expert.json \
  --feedback-mode verdicts_directional \
  --gen-model YOUR_GEN_MODEL --gen-port 8000 \
  --rc-model YOUR_OPT_MODEL --rc-port 8001 --rc-reasoning high \
  --num-epochs 5 --curator-freq 3 --max-num-rounds 3 \
  --eval-steps 24 --save-steps 24 --test-workers 4 \
  --run-dir apo_asap/results/train/ACE_L3_expert/fold0

# GEPA
python apo_asap/gepa_asap/run_train.py \
  --train-data apo_asap/data/folds/fold0_train.jsonl \
  --val-data apo_asap/data/folds/fold0_select.jsonl \
  --seed-prompt apo_asap/prompts/asap_L3_expert.json \
  --feedback-mode verdicts_directional \
  --gen-model YOUR_GEN_MODEL --gen-port 8000 \
  --reflection-model YOUR_OPT_MODEL --reflection-port 8001 \
  --reflection-reasoning high --reflection-max-tokens 8192 \
  --max-metric-calls 250 --reflection-minibatch-size 4 --eval-workers 4 \
  --run-dir apo_asap/results/train/GEPA_L3_expert/fold0

# Held-out test rollout
python apo_asap/apo_paired_eval_asap.py rollout \
  --prompt apo_asap/results/train/ACE_L3_expert/fold0/best_prompt.json \
  --fold 0 --split-name test \
  --out-dir apo_asap/results/ACE_L3_expert/fold0 \
  --rung L3_expert --method ACE \
  --gen-model YOUR_GEN_MODEL --gen-port 8000 --workers 4

# Test-time compute (R2R & k=8 self-consistency)
python apo_asap/ttc_asap.py r2r \
  --data apo_asap/data/folds/fold0_test.jsonl \
  --out-dir apo_asap/results/R2R_L3/fold0 \
  --gen-model YOUR_GEN_MODEL --gen-port 8000 \
  --critic-model YOUR_OPT_MODEL --critic-port 8001 \
  --critic-reasoning medium --max-iterations 3 --workers 4

python apo_asap/ttc_asap.py k_sample \
  --data apo_asap/data/folds/fold0_test.jsonl \
  --prompt apo_asap/results/prompts_or_best_prompt.json \
  --out-dir apo_asap/results/KSample8_BestL3/fold0 \
  --gen-model YOUR_GEN_MODEL --gen-port 8000 \
  --k 8 --temperature 0.7 --workers 4
```

### Important Runtime Notes (ACE Playbook Growth)
- Unpruned 5-epoch ACE playbooks grow up to ~29k words (`gen_prompt_tokens` up to ~63k, `curator_prompt_tokens` up to ~71k). Serve both models with ample context length (e.g., `98304` on 141 GB GPUs; `98304`/`81920` on 96 GB GPUs; see `apo_asap/slurm_jobs/_vllm_dual.sh` for automatic VRAM sizing and CUDA-graph capture).
- Run `pytest apo_asap/tests` to verify all scorer, split, ladder, feedback, harness, and audit invariants.
- Run `python apo_asap/generate_study_report.py --allow-incomplete` (or without `--allow-incomplete` once all 49 cells complete) to regenerate `study_report.json` and `study_summary.md`.

## What Is Committed Under `apo_asap/results/`

- **Evaluation rollouts**: `predictions.jsonl`, `_summary.json`, `summary.json` for `RB_*`, `GEPA_*`, `ACE_*`, `R2R_L3/` (conservative critic policy), `R2R_L3_pre_conservative/` (archived prior policy), `KSample8_*`, `exp2a_*`, `exp2b_*`, and `gates/`.
- **Training artifacts**: `best_prompt.json`, `best_playbook.txt`, `final_playbook.txt`, `intermediate_playbooks/`, `eval_curve.json`, `train_summary.json`, `cli_args.json`, `ace_llm_calls.jsonl` / `reflection_calls.jsonl` (verbatim `<think>` traces and token counts), `bullet_usage_log.jsonl`, `curator_operations_diff.jsonl`, `curator_failures.txt`, `pre_train_post_train_results.json`, `val_results.json`, `reflection_llm_logs/`, and GEPA state/trees/candidates.
- **Excluded to keep repo size manageable**: `detailed_llm_logs/*.json` (~3.1 GB, 39k files; superseded for analysis by `ace_llm_calls.jsonl` + `curator_failures.txt`) and `.archived_*` / `.incomplete_*` / `.stale_*` directories (~1.45 GB).
- **Status at snapshot time (2026-12-22)**: **46/49** report cells complete (100% of Exp 1, Phase-0 Gates 1–3, Conservative `R2R_L3`, `KSample8_L1/L3/BestL3`, Exp 2B, and Exp 2A GEPA + L0). Three final Exp 2A `fold1` ACE runs (`exp2a_binary_pass_fail_ACE_L1_defs`, `exp2a_binary_pass_fail_ACE_L3_expert`, `exp2a_full_rationale_ACE_L3_expert`) are queued on the cluster and will be pushed in a follow-up commit once done.
