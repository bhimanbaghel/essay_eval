#!/bin/bash
# Experiment 1: RB(L0..L3), Exp 2B RB(L3_no_ling, L3_no_anchors), R2R(L3) Folds 0..3,
# and k=8 sampling (T=0.7, seeds 0..7) on L3_expert & L1_defs across Folds 0..3.
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_rb_ttc
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_rb_ttc_%A.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_rb_ttc_%A.err
#SBATCH --time=1-12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --cluster=gpu
#SBATCH --partition=rtx6k
#SBATCH --exclude=gpu-n74,gpu-n80

set -euo pipefail
module purge

APO_ASAP_DIR="${APO_ASAP_DIR:-/vast/xli/bkb45/essay_eval/apo_asap}"
SCRIPT_DIR="${APO_ASAP_DIR}/slurm_jobs"
source "${SCRIPT_DIR}/_cluster.sh"
source "${SCRIPT_DIR}/_vllm_dual.sh"

echo "=== [1/3] RB(L0..L3 + L3_no_ling + L3_no_anchors) across Folds 0..3 ==="
for RUNG in L0_naive L1_defs L2_nodiag L3_expert L3_no_ling L3_no_anchors; do
  for FOLD in 0 1 2 3; do
    OUT="${APO_ASAP_DIR}/results/RB_${RUNG}/fold${FOLD}"
    if [ ! -f "${OUT}/_summary.json" ]; then
      python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" rollout \
        --prompt "${APO_ASAP_DIR}/prompts/asap_${RUNG}.json" \
        --fold "${FOLD}" --split-name test \
        --out-dir "${OUT}" --rung "${RUNG}" --method RB \
        --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" --workers 4
    fi
  done
done

echo "=== [2/3] R2R(L3) across Folds 0..3 ==="
for FOLD in 0 1 2 3; do
  OUT="${APO_ASAP_DIR}/results/R2R_L3/fold${FOLD}"
  if [ ! -f "${OUT}/summary.json" ]; then
    python "${APO_ASAP_DIR}/ttc_asap.py" r2r \
      --data "${APO_ASAP_DIR}/data/folds/fold${FOLD}_test.jsonl" \
      --out-dir "${OUT}" \
      --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
      --critic-model "${OPT_MODEL}" --critic-port "${OPT_PORT}" \
      --critic-reasoning medium --max-iterations 3 --workers 4
  fi
done

echo "=== [3/3] k=8 Best-of-k / Median@8 / Oracle@8 on L3_expert & L1_defs (Folds 0..3) ==="
for RUNG in L3_expert L1_defs; do
  for FOLD in 0 1 2 3; do
    OUT="${APO_ASAP_DIR}/results/KSample8_${RUNG}/fold${FOLD}"
    if [ ! -f "${OUT}/summary.json" ]; then
      python "${APO_ASAP_DIR}/ttc_asap.py" k_sample \
        --data "${APO_ASAP_DIR}/data/folds/fold${FOLD}_test.jsonl" \
        --prompt "${APO_ASAP_DIR}/prompts/asap_${RUNG}.json" \
        --out-dir "${OUT}" \
        --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
        --k 8 --temperature 0.7 --workers 4
    fi
  done
done

echo "=== RB & TTC suite COMPLETE ==="
