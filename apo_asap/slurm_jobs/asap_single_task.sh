#!/bin/bash
# Atomic single-task runner for ASAP APO experiments on fast /vast storage.
# Runs one (METHOD, RUNG, FOLD, FB_MODE) cell with optional FORCE_RERUN=1
# (archives any prior corrupted fold directory before training).
#
# Required env:
#   METHOD      ACE | GEPA
#   RUNG        L0_naive | L1_defs | L2_nodiag | L3_expert
#   FOLD        0 | 1 | 2 | 3
#   FB_MODE     binary_pass_fail | verdicts_directional | full_rationale
#   CELL_TAG    e.g. ACE_L0_naive | exp2a_binary_pass_fail_ACE_L3_expert
# Optional env:
#   OPT_MODEL       default Qwen3.8-27B
#   OPT_REASONING   default high (empty string disables thinking)
#   ACE_TEST_WORKERS default 4
#   FORCE_RERUN     0 (default) or 1
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_task
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_task_%A.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_task_%A.err
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --cluster=gpu
#SBATCH --partition=rtx6k

set -euo pipefail
module purge

APO_ASAP_DIR="${APO_ASAP_DIR:-/vast/xli/bkb45/essay_eval/apo_asap}"
SCRIPT_DIR="${APO_ASAP_DIR}/slurm_jobs"
source "${SCRIPT_DIR}/_cluster.sh"

METHOD="${METHOD:?Set METHOD=ACE|GEPA}"
RUNG="${RUNG:?Set RUNG=L0_naive|L1_defs|L2_nodiag|L3_expert}"
FOLD="${FOLD:?Set FOLD=0..3}"
FB_MODE="${FB_MODE:-verdicts_directional}"
CELL_TAG="${CELL_TAG:?Set CELL_TAG}"
OPT_MODEL="${OPT_MODEL:-Qwen3.8-27B}"
OPT_REASONING="${OPT_REASONING-high}"
FORCE_RERUN="${FORCE_RERUN:-0}"
ACE_TEST_WORKERS="${ACE_TEST_WORKERS:-4}"

RUN_DIR="${APO_ASAP_DIR}/results/train/${CELL_TAG}/fold${FOLD}"
EVAL_OUT="${APO_ASAP_DIR}/results/${CELL_TAG}/fold${FOLD}"
SEED_PROMPT="${APO_ASAP_DIR}/prompts/asap_${RUNG}.json"
TRAIN_DATA="${APO_ASAP_DIR}/data/folds/fold${FOLD}_train.jsonl"
VAL_DATA="${APO_ASAP_DIR}/data/folds/fold${FOLD}_select.jsonl"

if [ "${FORCE_RERUN}" != "1" ] && [ -f "${EVAL_OUT}/_summary.json" ]; then
  echo "=== SKIP complete: ${CELL_TAG} fold=${FOLD} ==="
  exit 0
fi

if [ "${FORCE_RERUN}" = "1" ]; then
  TS="$(date +%Y%m%d_%H%M%S)"
  if [ -d "${RUN_DIR}" ]; then
    ARCH_TRAIN="${APO_ASAP_DIR}/results/train/${CELL_TAG}/.archived_32k_${TS}_fold${FOLD}"
    echo "=== ARCHIVING prior train dir -> ${ARCH_TRAIN} ==="
    mv "${RUN_DIR}" "${ARCH_TRAIN}"
  fi
  if [ -d "${EVAL_OUT}" ]; then
    ARCH_EVAL="${APO_ASAP_DIR}/results/${CELL_TAG}/.archived_32k_${TS}_fold${FOLD}"
    echo "=== ARCHIVING prior eval dir -> ${ARCH_EVAL} ==="
    mv "${EVAL_OUT}" "${ARCH_EVAL}"
  fi
elif [ -d "${RUN_DIR}" ] && [ ! -f "${RUN_DIR}/best_prompt.json" ]; then
  # Archive incomplete previous attempt so logs/curator_failures reflect a clean run.
  TS="$(date +%Y%m%d_%H%M%S)"
  ARCH_TRAIN="${APO_ASAP_DIR}/results/train/${CELL_TAG}/.incomplete_${TS}_fold${FOLD}"
  echo "=== ARCHIVING incomplete train dir -> ${ARCH_TRAIN} ==="
  mv "${RUN_DIR}" "${ARCH_TRAIN}"
fi

source "${SCRIPT_DIR}/_vllm_dual.sh"

echo "=== START: ${CELL_TAG} | ${METHOD} | ${RUNG} | fb=${FB_MODE} | fold=${FOLD} | OPT=${OPT_MODEL} | EAGER=${OPT_USED_EAGER:-0} | DIR=${APO_ASAP_DIR} ==="
if [ "${METHOD}" = "ACE" ]; then
  python "${APO_ASAP_DIR}/ace_asap/run_train.py" \
    --train-data "${TRAIN_DATA}" --val-data "${VAL_DATA}" \
    --seed-prompt "${SEED_PROMPT}" \
    --feedback-mode "${FB_MODE}" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --rc-model "${OPT_MODEL}" --rc-port "${OPT_PORT}" --rc-reasoning "${OPT_REASONING}" \
    --num-epochs 5 --curator-freq 3 --max-num-rounds 3 --eval-steps 24 --save-steps 24 \
    --test-workers "${ACE_TEST_WORKERS}" \
    --run-dir "${RUN_DIR}" --task-name "${CELL_TAG}_f${FOLD}"
elif [ "${METHOD}" = "GEPA" ]; then
  python "${APO_ASAP_DIR}/gepa_asap/run_train.py" \
    --train-data "${TRAIN_DATA}" --val-data "${VAL_DATA}" \
    --seed-prompt "${SEED_PROMPT}" \
    --feedback-mode "${FB_MODE}" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --reflection-model "${OPT_MODEL}" --reflection-port "${OPT_PORT}" \
    --reflection-reasoning "${OPT_REASONING}" --reflection-max-tokens 8192 \
    --max-metric-calls 250 --reflection-minibatch-size 4 --eval-workers 4 \
    --run-dir "${RUN_DIR}"
else
  echo "Unknown METHOD=${METHOD}" >&2
  exit 1
fi

python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" rollout \
  --prompt "${RUN_DIR}/best_prompt.json" \
  --fold "${FOLD}" --split-name test \
  --out-dir "${EVAL_OUT}" \
  --rung "${RUNG}" --method "${METHOD}" \
  --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" --workers 4

echo "=== DONE: ${CELL_TAG} fold=${FOLD} ==="
