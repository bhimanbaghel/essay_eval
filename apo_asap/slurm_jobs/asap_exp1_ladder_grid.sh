#!/bin/bash
# Experiment 1 — Full 32-task Grid: {ACE, GEPA} x {L0_naive, L1_defs, L2_nodiag, L3_expert} x {Fold 0..3}.
# Feedback mode: verdicts_directional (leak-free scale-normalized directional error).
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_exp1_grid
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_exp1_%A_%a.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_exp1_%A_%a.err
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --cluster=gpu
#SBATCH --partition=rtx6k
#SBATCH --array=0-31

set -euo pipefail
module purge

APO_ASAP_DIR="${APO_ASAP_DIR:-/vast/xli/bkb45/essay_eval/apo_asap}"
SCRIPT_DIR="${APO_ASAP_DIR}/slurm_jobs"
source "${SCRIPT_DIR}/_cluster.sh"

TID="${SLURM_ARRAY_TASK_ID:?Set SLURM_ARRAY_TASK_ID 0..31}"
METHODS=(ACE GEPA)
RUNGS=(L0_naive L1_defs L2_nodiag L3_expert)

METHOD_IDX=$((TID / 16))
REM=$((TID % 16))
RUNG_IDX=$((REM / 4))
FOLD=$((REM % 4))

METHOD="${METHODS[$METHOD_IDX]}"
RUNG="${RUNGS[$RUNG_IDX]}"

RUN_DIR="${APO_ASAP_DIR}/results/train/${METHOD}_${RUNG}/fold${FOLD}"
EVAL_OUT="${APO_ASAP_DIR}/results/${METHOD}_${RUNG}/fold${FOLD}"

if [ -f "${EVAL_OUT}/_summary.json" ]; then
  echo "=== ASAP Exp 1 Task ${TID} (${METHOD} | ${RUNG} | fold=${FOLD}) already complete; skipping ==="
  exit 0
fi

source "${SCRIPT_DIR}/_vllm_dual.sh"

SEED_PROMPT="${APO_ASAP_DIR}/prompts/asap_${RUNG}.json"
TRAIN_DATA="${APO_ASAP_DIR}/data/folds/fold${FOLD}_train.jsonl"
VAL_DATA="${APO_ASAP_DIR}/data/folds/fold${FOLD}_select.jsonl"

echo "=== ASAP Exp 1 Task ${TID}: ${METHOD} | ${RUNG} | fold=${FOLD} ==="

if [ "${METHOD}" = "ACE" ]; then
  python "${APO_ASAP_DIR}/ace_asap/run_train.py" \
    --train-data "${TRAIN_DATA}" --val-data "${VAL_DATA}" \
    --seed-prompt "${SEED_PROMPT}" \
    --feedback-mode verdicts_directional \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --rc-model "${OPT_MODEL}" --rc-port "${OPT_PORT}" --rc-reasoning high \
    --num-epochs 5 --curator-freq 3 --max-num-rounds 3 --eval-steps 24 --save-steps 24 \
    --test-workers "${ACE_TEST_WORKERS:-4}" \
    --run-dir "${RUN_DIR}" --task-name "asap_ace_${RUNG}_f${FOLD}"
else
  python "${APO_ASAP_DIR}/gepa_asap/run_train.py" \
    --train-data "${TRAIN_DATA}" --val-data "${VAL_DATA}" \
    --seed-prompt "${SEED_PROMPT}" \
    --feedback-mode verdicts_directional \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --reflection-model "${OPT_MODEL}" --reflection-port "${OPT_PORT}" \
    --reflection-reasoning high --reflection-max-tokens 8192 \
    --max-metric-calls 250 --reflection-minibatch-size 4 --eval-workers 4 \
    --run-dir "${RUN_DIR}"
fi

python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" rollout \
  --prompt "${RUN_DIR}/best_prompt.json" \
  --fold "${FOLD}" --split-name test \
  --out-dir "${EVAL_OUT}" \
  --rung "${RUNG}" --method "${METHOD}" \
  --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" --workers 4
