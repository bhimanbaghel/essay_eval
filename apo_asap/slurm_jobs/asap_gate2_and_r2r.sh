#!/bin/bash
# Combined Gate 2 (fold0 select) + conservative 4-fold R2R(L3) rerun.
# Shares a single vLLM dual-model launch to avoid an extra queue wait and cold start.
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_gate2_r2r
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_gate2_r2r_%A.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_gate2_r2r_%A.err
#SBATCH --time=10:00:00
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
source "${SCRIPT_DIR}/_vllm_dual.sh"

echo "=== [1/2] Gate 2: R2R(L3) critic calibration check on Fold 0 select ==="
GATE2_OUT="${APO_ASAP_DIR}/results/gates/gate2_r2r_fold0_select"
python "${APO_ASAP_DIR}/ttc_asap.py" r2r \
  --data "${APO_ASAP_DIR}/data/folds/fold0_select.jsonl" \
  --out-dir "${GATE2_OUT}" \
  --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
  --critic-model "${OPT_MODEL}" --critic-port "${OPT_PORT}" \
  --critic-reasoning medium --max-iterations 3 --workers 4 --enforce-gate2

echo "=== [2/2] Conservative 4-fold R2R(L3) rerun ==="
R2R_ROOT="${APO_ASAP_DIR}/results/R2R_L3"
ARCHIVE_ROOT="${APO_ASAP_DIR}/results/R2R_L3_pre_conservative"
if [ -d "${R2R_ROOT}" ] && [ ! -d "${ARCHIVE_ROOT}" ]; then
  mv "${R2R_ROOT}" "${ARCHIVE_ROOT}"
fi

for FOLD in 0 1 2 3; do
  OUT="${R2R_ROOT}/fold${FOLD}"
  if [ ! -f "${OUT}/summary.json" ]; then
    python "${APO_ASAP_DIR}/ttc_asap.py" r2r \
      --data "${APO_ASAP_DIR}/data/folds/fold${FOLD}_test.jsonl" \
      --out-dir "${OUT}" \
      --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
      --critic-model "${OPT_MODEL}" --critic-port "${OPT_PORT}" \
      --critic-reasoning medium --max-iterations 3 --workers 4
  fi
done

echo "=== Gate 2 + R2R(L3) conservative rerun COMPLETE ==="
