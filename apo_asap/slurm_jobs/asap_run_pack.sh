#!/bin/bash
# Packed multi-task runner sharing a single vLLM server launch to minimize cold-start overhead
# and fit within preempt QOS submission limits while preserving idempotent per-task skip.
# Select pack via PACK={exp1_gepa,exp2a_gepa,exp2b_all,exp1_ace_chunk0,exp1_ace_chunk1,exp1_ace_chunk2,exp1_ace_chunk3,exp2a_ace}
#SBATCH --account=xli
#SBATCH --mail-user=bkb45@pitt.edu
#SBATCH --job-name=asap_pack
#SBATCH --output=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_pack_%A.out
#SBATCH --error=/vast/xli/bkb45/essay_eval/apo_asap/logs/asap_pack_%A.err
#SBATCH --time=1-12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --cluster=gpu
#SBATCH --partition=preempt

set -euo pipefail
module purge

APO_ASAP_DIR="${APO_ASAP_DIR:-/vast/xli/bkb45/essay_eval/apo_asap}"
SCRIPT_DIR="${APO_ASAP_DIR}/slurm_jobs"
source "${SCRIPT_DIR}/_cluster.sh"

PACK="${PACK:?Set PACK=exp1_gepa|exp2a_gepa|exp2b_all|exp1_ace_chunk0..3|exp2a_ace}"

if [ "${PACK}" = "exp2b_all" ]; then
  export OPT_MODEL="Qwen3-30B-A3B-Instruct-2507"
fi

source "${SCRIPT_DIR}/_vllm_dual.sh"

run_one_task() {
  local method="$1"
  local rung="$2"
  local fold="$3"
  local fb_mode="$4"
  local opt_model="$5"
  local opt_reasoning="$6"
  local cell_tag="$7"

  local seed_prompt="${APO_ASAP_DIR}/prompts/asap_${rung}.json"
  local train_data="${APO_ASAP_DIR}/data/folds/fold${fold}_train.jsonl"
  local val_data="${APO_ASAP_DIR}/data/folds/fold${fold}_select.jsonl"
  local run_dir="${APO_ASAP_DIR}/results/train/${cell_tag}/fold${fold}"
  local eval_out="${APO_ASAP_DIR}/results/${cell_tag}/fold${fold}"

  if [ -f "${eval_out}/_summary.json" ]; then
    echo "=== SKIP complete: ${cell_tag} fold=${fold} ==="
    return 0
  fi

  echo "=== START: ${cell_tag} | ${method} | ${rung} | fb=${fb_mode} | fold=${fold} | OPT=${opt_model} ==="
  if [ "${method}" = "ACE" ]; then
    python "${APO_ASAP_DIR}/ace_asap/run_train.py" \
      --train-data "${train_data}" --val-data "${val_data}" \
      --seed-prompt "${seed_prompt}" \
      --feedback-mode "${fb_mode}" \
      --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
      --rc-model "${opt_model}" --rc-port "${OPT_PORT}" --rc-reasoning "${opt_reasoning}" \
      --num-epochs 5 --curator-freq 3 --max-num-rounds 3 --eval-steps 24 --save-steps 24 \
      --test-workers "${ACE_TEST_WORKERS:-4}" \
      --run-dir "${run_dir}" --task-name "${cell_tag}_f${fold}"
  else
    python "${APO_ASAP_DIR}/gepa_asap/run_train.py" \
      --train-data "${train_data}" --val-data "${val_data}" \
      --seed-prompt "${seed_prompt}" \
      --feedback-mode "${fb_mode}" \
      --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
      --reflection-model "${opt_model}" --reflection-port "${OPT_PORT}" \
      --reflection-reasoning "${opt_reasoning}" --reflection-max-tokens 8192 \
      --max-metric-calls 250 --reflection-minibatch-size 4 --eval-workers 4 \
      --run-dir "${run_dir}"
  fi

  python "${APO_ASAP_DIR}/apo_paired_eval_asap.py" rollout \
    --prompt "${run_dir}/best_prompt.json" \
    --fold "${fold}" --split-name test \
    --out-dir "${eval_out}" \
    --rung "${rung}" --method "${method}" \
    --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" --workers 4
  echo "=== DONE: ${cell_tag} fold=${fold} ==="
}

case "${PACK}" in
  exp1_gepa)
    for RUNG in L0_naive L1_defs L2_nodiag L3_expert; do
      for FOLD in 0 1 2 3; do
        run_one_task "GEPA" "${RUNG}" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "GEPA_${RUNG}"
      done
    done
    ;;
  exp2a_gepa)
    for FB in binary_pass_fail full_rationale; do
      for RUNG in L1_defs L3_expert; do
        for FOLD in 0 1; do
          run_one_task "GEPA" "${RUNG}" "${FOLD}" "${FB}" "${OPT_MODEL}" "high" "exp2a_${FB}_GEPA_${RUNG}"
        done
      done
    done
    ;;
  exp2b_all)
    for RUNG in L1_defs L3_expert; do
      for METHOD in GEPA ACE; do
        for FOLD in 0 1; do
          run_one_task "${METHOD}" "${RUNG}" "${FOLD}" "verdicts_directional" "Qwen3-30B-A3B-Instruct-2507" "" "exp2b_selfrefl_${METHOD}_${RUNG}"
        done
      done
    done
    ;;
  exp1_ace_low)
    for RUNG in L0_naive L1_defs; do
      for FOLD in 0 1 2 3; do
        run_one_task "ACE" "${RUNG}" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "ACE_${RUNG}"
      done
    done
    ;;
  exp1_ace_high)
    for RUNG in L2_nodiag L3_expert; do
      for FOLD in 0 1 2 3; do
        run_one_task "ACE" "${RUNG}" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "ACE_${RUNG}"
      done
    done
    ;;
  exp1_ace_chunk0)
    for FOLD in 0 1 2 3; do
      run_one_task "ACE" "L0_naive" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "ACE_L0_naive"
    done
    ;;
  exp1_ace_chunk1)
    for FOLD in 0 1 2 3; do
      run_one_task "ACE" "L1_defs" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "ACE_L1_defs"
    done
    ;;
  exp1_ace_chunk2)
    for FOLD in 0 1 2 3; do
      run_one_task "ACE" "L2_nodiag" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "ACE_L2_nodiag"
    done
    ;;
  exp1_ace_chunk3)
    for FOLD in 0 1 2 3; do
      run_one_task "ACE" "L3_expert" "${FOLD}" "verdicts_directional" "${OPT_MODEL}" "high" "ACE_L3_expert"
    done
    ;;
  exp2a_ace)
    for FB in binary_pass_fail full_rationale; do
      for RUNG in L1_defs L3_expert; do
        for FOLD in 0 1; do
          run_one_task "ACE" "${RUNG}" "${FOLD}" "${FB}" "${OPT_MODEL}" "high" "exp2a_${FB}_ACE_${RUNG}"
        done
      done
    done
    ;;
  r2r_fold1_and_exp2a_ace_bpf)
    if [ ! -f "${APO_ASAP_DIR}/results/R2R_L3/fold1/summary.json" ]; then
      python "${APO_ASAP_DIR}/ttc_asap.py" r2r \
        --data "${APO_ASAP_DIR}/data/folds/fold1_test.jsonl" \
        --out-dir "${APO_ASAP_DIR}/results/R2R_L3/fold1" \
        --gen-model "${GEN_MODEL}" --gen-port "${GEN_PORT}" \
        --critic-model "${OPT_MODEL}" --critic-port "${OPT_PORT}" \
        --critic-reasoning medium --max-iterations 3 --workers 4
    fi
    for RUNG in L1_defs L3_expert; do
      for FOLD in 0 1; do
        run_one_task "ACE" "${RUNG}" "${FOLD}" "binary_pass_fail" "${OPT_MODEL}" "high" "exp2a_binary_pass_fail_ACE_${RUNG}"
      done
    done
    ;;
  exp2a_ace_full)
    for RUNG in L1_defs L3_expert; do
      for FOLD in 0 1; do
        run_one_task "ACE" "${RUNG}" "${FOLD}" "full_rationale" "${OPT_MODEL}" "high" "exp2a_full_rationale_ACE_${RUNG}"
      done
    done
    ;;
  exp2a_gepa_l0)
    for FB in binary_pass_fail full_rationale; do
      for FOLD in 0 1; do
        run_one_task "GEPA" "L0_naive" "${FOLD}" "${FB}" "${OPT_MODEL}" "high" "exp2a_${FB}_GEPA_L0_naive"
      done
    done
    ;;
  exp2a_ace_l0)
    for FB in binary_pass_fail full_rationale; do
      for FOLD in 0 1; do
        run_one_task "ACE" "L0_naive" "${FOLD}" "${FB}" "${OPT_MODEL}" "high" "exp2a_${FB}_ACE_L0_naive"
      done
    done
    ;;
  *)
    echo "Unknown PACK=${PACK}" >&2
    exit 1
    ;;
esac

echo "=== PACK ${PACK} COMPLETE ==="
