#!/bin/bash
# Experiment 2 — Mechanism Ablations (Folds 0 & 1):
#   TID 0..15 : Exp 2A Feedback Crossover ({binary_pass_fail, full_rationale} x {L1_defs, L3_expert} x {ACE, GEPA} x {fold0, fold1})
#               (verdicts_directional is reused from Exp 1)
#   TID 16..23: Exp 2B Self-Reflection Optimizer (Qwen3-30B-A3B, no <think>) on {L1_defs, L3_expert} x {ACE, GEPA} x {fold0, fold1}
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_exp2_ablate
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_exp2_%A_%a.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_exp2_%A_%a.err
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --cluster=gpu
#SBATCH --partition=rtx6k
#SBATCH --array=0-23

set -euo pipefail
module purge

APO_ASAP_DIR="${APO_ASAP_DIR:-/vast/xli/bkb45/essay_eval/apo_asap}"
SCRIPT_DIR="${APO_ASAP_DIR}/slurm_jobs"
source "${SCRIPT_DIR}/_cluster.sh"

TID="${SLURM_ARRAY_TASK_ID:?Set SLURM_ARRAY_TASK_ID 0..23}"
if [ "${TID}" -lt 16 ]; then
  FB_MODES=(binary_pass_fail full_rationale)
  RUNGS=(L1_defs L3_expert)
  METHODS=(ACE GEPA)
  FB_IDX=$((TID / 8))
  REM=$((TID % 8))
  RUNG_IDX=$((REM / 4))
  REM2=$((REM % 4))
  METHOD_IDX=$((REM2 / 2))
  FOLD=$((REM2 % 2))
  FEEDBACK_MODE="${FB_MODES[$FB_IDX]}"
  RUNG="${RUNGS[$RUNG_IDX]}"
  METHOD="${METHODS[$METHOD_IDX]}"
  OPT_MODEL="${OPT_MODEL:-Qwen3.8-27B}"
  OPT_REASONING="high"
  CELL_TAG="exp2a_${FEEDBACK_MODE}_${METHOD}_${RUNG}"
else
  REM=$((TID - 16))
  RUNGS=(L1_defs L3_expert)
  METHODS=(ACE GEPA)
  RUNG_IDX=$((REM / 4))
  REM2=$((REM % 4))
  METHOD_IDX=$((REM2 / 2))
  FOLD=$((REM2 % 2))
  RUNG="${RUNGS[$RUNG_IDX]}"
  METHOD="${METHODS[$METHOD_IDX]}"
  FEEDBACK_MODE="verdicts_directional"
  OPT_MODEL="Qwen3-30B-A3B-Instruct-2507"
  OPT_REASONING=""
  CELL_TAG="exp2b_selfrefl_${METHOD}_${RUNG}"
fi

RUN_DIR="${APO_ASAP_DIR}/results/train/${CELL_TAG}/fold${FOLD}"
EVAL_OUT="${APO_ASAP_DIR}/results/${CELL_TAG}/fold${FOLD}"

if [ -f "${EVAL_OUT}/_summary.json" ]; then
  echo "=== ASAP Exp 2 Task ${TID} (${CELL_TAG} | fold=${FOLD}) already complete; skipping ==="
  exit 0
fi

source "${SCRIPT_DIR}/_vllm_dual.sh"

SEED_PROMPT="${APO_ASAP_DIR}/prompts/asap_${RUNG}.json"
TRAIN_DATA="${APO_ASAP_DIR}/data/folds/fold${FOLD}_train.jsonl"
VAL_DATA="${APO_ASAP_DIR}/data/folds/fold${FOLD}_select.jsonl"

echo "=== ASAP Exp 2 Task ${TID}: ${CELL_TAG} | fold=${FOLD} | OPT=${OPT_MODEL} ==="

if [ "${METHOD}" = "ACE" ]; then
  python "${APO_ASAP_DIR}/ace_asap/run_train.py" \
    --train-data "${TRAIN_DATA}" --val-data "${VAL_DATA}" \
    --seed-prompt "${SEED_PROMPT}" \
    --feedback-mode "${FEEDBACK_MODE}" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --rc-model "${OPT_MODEL}" --rc-port "${OPT_PORT}" --rc-reasoning "${OPT_REASONING}" \
    --num-epochs 5 --curator-freq 3 --max-num-rounds 3 --eval-steps 24 --save-steps 24 \
    --test-workers "${ACE_TEST_WORKERS:-4}" \
    --run-dir "${RUN_DIR}" --task-name "${CELL_TAG}_f${FOLD}"
else
  python "${APO_ASAP_DIR}/gepa_asap/run_train.py" \
    --train-data "${TRAIN_DATA}" --val-data "${VAL_DATA}" \
    --seed-prompt "${SEED_PROMPT}" \
    --feedback-mode "${FEEDBACK_MODE}" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --reflection-model "${OPT_MODEL}" --reflection-port "${OPT_PORT}" \
    --reflection-reasoning "${OPT_REASONING}" --reflection-max-tokens 8192 \
    --max-metric-calls 250 --reflection-minibatch-size 4 --eval-workers 4 \
    --run-dir "${RUN_DIR}"
fi

python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" rollout \
  --prompt "${RUN_DIR}/best_prompt.json" \
  --fold "${FOLD}" --split-name test \
  --out-dir "${EVAL_OUT}" \
  --rung "${RUNG}" --method "${METHOD}" \
  --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" --workers 4
