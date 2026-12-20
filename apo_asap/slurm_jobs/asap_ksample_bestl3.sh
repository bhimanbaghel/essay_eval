#!/bin/bash
# k=8 sampling on the better Exp 1 L3 optimizer prompt (ACE_L3_expert or GEPA_L3_expert).
# Optional env: BEST_CELL=ACE_L3_expert|GEPA_L3_expert.
# If BEST_CELL is unset, the cell with the higher mean select-set score is used.
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_ks_bestl3
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_ks_bestl3_%A.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_ks_bestl3_%A.err
#SBATCH --time=8:00:00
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

SELECTION="${APO_ASAP_DIR}/results/KSample8_BestL3/selection.json"
if [ -z "${BEST_CELL:-}" ]; then
  python "${APO_ASAP_DIR}/select_best_l3.py" \
    --results-root "${APO_ASAP_DIR}/results" \
    --out-json "${SELECTION}"
  BEST_CELL="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_cell"])' "${SELECTION}")"
fi
case "${BEST_CELL}" in
  ACE_L3_expert|GEPA_L3_expert) ;;
  *)
    echo "BEST_CELL must be ACE_L3_expert or GEPA_L3_expert, got ${BEST_CELL}" >&2
    exit 1
    ;;
esac

mkdir -p "${APO_ASAP_DIR}/results/KSample8_BestL3"
if [ ! -f "${SELECTION}" ] || ! python -c 'import json,sys; d=json.load(open(sys.argv[1])); raise SystemExit(0 if d.get("best_cell")==sys.argv[2] and "mean_select_scores" in d else 1)' "${SELECTION}" "${BEST_CELL}"; then
  printf '{"best_cell": "%s"}\n' "${BEST_CELL}" > "${SELECTION}"
fi

source "${SCRIPT_DIR}/_vllm_dual.sh"

for FOLD in 0 1 2 3; do
  PROMPT="${APO_ASAP_DIR}/results/train/${BEST_CELL}/fold${FOLD}/best_prompt.json"
  OUT="${APO_ASAP_DIR}/results/KSample8_BestL3/fold${FOLD}"
  if [ ! -f "${PROMPT}" ]; then
    echo "Missing best prompt: ${PROMPT}" >&2
    exit 1
  fi
  if [ ! -f "${OUT}/summary.json" ]; then
    python "${APO_ASAP_DIR}/ttc_asap.py" k_sample \
      --data "${APO_ASAP_DIR}/data/folds/fold${FOLD}_test.jsonl" \
      --prompt "${PROMPT}" \
      --out-dir "${OUT}" \
      --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
      --k 8 --temperature 0.7 --workers 4
  fi
done

echo "=== KSample8_BestL3 COMPLETE using ${BEST_CELL} ==="
