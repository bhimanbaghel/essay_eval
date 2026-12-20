#!/bin/bash
# Phase-0 Gates:
#   Gate 3 (MODE=smoke or all): 8-essay smoke for ACE + GEPA verifying non-empty <think> & 0 truncations
#   Gate 1 (MODE=gates or all): RB(L0_naive) vs RB(L3_expert) across all 4 folds (256 essays)
#   Gate 2 (MODE=gates or all): R2R(L3) critic calibration check on Fold 0 select (32 essays)
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_p0_gates
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_p0_gates_%A.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_p0_gates_%A.err
#SBATCH --time=0-08:00:00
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

MODE="${MODE:-all}"

if [ "${MODE}" = "smoke" ] || [ "${MODE}" = "all" ]; then
  SMOKE_ROOT="${APO_ASAP_DIR}/results/phase0_smoke_${SLURM_JOB_ID:-local}"
  mkdir -p "${SMOKE_ROOT}"

  echo "=== [Gate 3.1] 8-essay RB(L3_expert) rollout smoke ==="
  python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" rollout \
    --prompt "${APO_ASAP_DIR}/prompts/asap_L3_expert.json" \
    --data "${APO_ASAP_DIR}/data/folds/smoke_select8.jsonl" \
    --out-dir "${SMOKE_ROOT}/rb_l3_smoke" \
    --rung L3_expert --method RB \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" --workers 4

  echo "=== [Gate 3.2] 8-essay ACE smoke (reasoning=high) ==="
  python "${APO_ASAP_DIR}/ace_asap/run_train.py" \
    --train-data "${APO_ASAP_DIR}/data/folds/smoke_train8.jsonl" \
    --val-data "${APO_ASAP_DIR}/data/folds/smoke_select8.jsonl" \
    --seed-prompt "${APO_ASAP_DIR}/prompts/asap_L0_naive.json" \
    --feedback-mode verdicts_directional \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --rc-model "${OPT_MODEL}" --rc-port "${OPT_PORT}" --rc-reasoning high \
    --num-epochs 1 --curator-freq 4 --max-num-rounds 1 --eval-steps 8 --save-steps 8 \
    --run-dir "${SMOKE_ROOT}/ace_smoke"

  echo "=== [Gate 3.3] 8-essay GEPA smoke (reasoning=high, max_metric_calls=24) ==="
  python "${APO_ASAP_DIR}/gepa_asap/run_train.py" \
    --train-data "${APO_ASAP_DIR}/data/folds/smoke_train8.jsonl" \
    --val-data "${APO_ASAP_DIR}/data/folds/smoke_select8.jsonl" \
    --seed-prompt "${APO_ASAP_DIR}/prompts/asap_L3_expert.json" \
    --feedback-mode verdicts_directional \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --reflection-model "${OPT_MODEL}" --reflection-port "${OPT_PORT}" \
    --reflection-reasoning high --reflection-max-tokens 8192 \
    --max-metric-calls 24 --reflection-minibatch-size 4 --eval-workers 4 \
    --run-dir "${SMOKE_ROOT}/gepa_smoke"

  echo "=== [Gate 3.4] Auditing reasoning traces (non-empty <think>, 0 truncations) ==="
  python "${APO_ASAP_DIR}/apo_reasoning_audit_asap.py" \
    --run-dirs "${SMOKE_ROOT}/ace_smoke" "${SMOKE_ROOT}/gepa_smoke" \
    --out-json "${SMOKE_ROOT}/gate3_smoke_audit.json"

  python - "${SMOKE_ROOT}/gate3_smoke_audit.json" <<'PY'
import json, sys
audits = json.load(open(sys.argv[1]))["audits"]
for a in audits:
    ra = a["reasoning_audit"]
    print(a["kind"], ra)
    assert ra["num_calls"] > 0, f"No optimizer calls in {a['run_dir']}"
    assert ra["non_empty_reasoning_count"] > 0, f"Empty reasoning_text in {a['run_dir']}"
    assert ra["truncated_count"] == 0, f"Truncated calls in {a['run_dir']}"
print("Gate 3 PASSED")
PY
fi

if [ "${MODE}" = "gates" ] || [ "${MODE}" = "all" ]; then
  echo "=== [Gate 1] RB(L0_naive) & RB(L3_expert) across Folds 0..3 ==="
  for RUNG in L0_naive L3_expert; do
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

  mkdir -p "${APO_ASAP_DIR}/results/gates"
  python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" check-gate1 \
    --l0-dirs "${APO_ASAP_DIR}/results/RB_L0_naive"/fold{0,1,2,3} \
    --l3-dirs "${APO_ASAP_DIR}/results/RB_L3_expert"/fold{0,1,2,3} \
    --out-json "${APO_ASAP_DIR}/results/gates/gate1_rb_l3_vs_l0.json"

  echo "=== [Gate 2] R2R(L3) critic calibration check on Fold 0 select ==="
  python "${APO_ASAP_DIR}/ttc_asap.py" r2r \
    --data "${APO_ASAP_DIR}/data/folds/fold0_select.jsonl" \
    --out-dir "${APO_ASAP_DIR}/results/gates/gate2_r2r_fold0_select" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --critic-model "${OPT_MODEL}" --critic-port "${OPT_PORT}" \
    --critic-reasoning medium --max-iterations 3 --workers 4 --enforce-gate2
fi

if [ "${MODE}" = "gate2" ]; then
  echo "=== [Gate 2] R2R(L3) critic calibration check on Fold 0 select ==="
  python "${APO_ASAP_DIR}/ttc_asap.py" r2r \
    --data "${APO_ASAP_DIR}/data/folds/fold0_select.jsonl" \
    --out-dir "${APO_ASAP_DIR}/results/gates/gate2_r2r_fold0_select" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
    --critic-model "${OPT_MODEL}" --critic-port "${OPT_PORT}" \
    --critic-reasoning medium --max-iterations 3 --workers 4 --enforce-gate2
fi

echo "=== Phase-0 Gates COMPLETE ==="
