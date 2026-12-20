# shellcheck shell=bash
# Launch local vLLM server(s) on Pitt CRC 2-GPU nodes (GPU 0: GEN_MODEL, GPU 1: OPT_MODEL).
# If OPT_MODEL == GEN_MODEL, serves one instance on GPU 0 and aliases OPT_PORT=GEN_PORT.

GEN_MODEL="${GEN_MODEL:-Qwen3-30B-A3B-Instruct-2507}"
OPT_MODEL="${OPT_MODEL:-Qwen3.8-27B}"
# Auto-size max-model-len by GPU VRAM so growing ACE playbooks (up to ~30k words by
# Epoch 5) never overflow GEN (32k) or OPT (65k) while fitting safely on 80G/96G/141G GPUs.
# Both Qwen3-30B-A3B-Instruct-2507 and Qwen3.8-27B natively support 262144 context tokens.
_gpu_vram_mb() {
  local idx="$1"
  nvidia-smi -i "${idx}" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true
}
if [ -z "${GEN_MAX_MODEL_LEN:-}" ]; then
  _g0_mb="$(_gpu_vram_mb 0)"
  if [[ "${_g0_mb}" =~ ^[0-9]+$ ]] && [ "${_g0_mb}" -ge 90000 ]; then
    GEN_MAX_MODEL_LEN=98304
  else
    GEN_MAX_MODEL_LEN=81920
  fi
  echo "GPU 0 VRAM=${_g0_mb:-unknown} MiB: GEN_MAX_MODEL_LEN=${GEN_MAX_MODEL_LEN}" >&2
fi
# Enable CUDA graphs for OPT_MODEL on >=90 GiB GPUs (H200/RTX6k) for much higher
# single-stream decode throughput; fall back to --enforce-eager on 80 GiB A100 or if
# CUDA graph capture fails during startup.
OPT_ENFORCE_EAGER="${OPT_ENFORCE_EAGER:-auto}"
if [ -z "${OPT_MAX_MODEL_LEN:-}" ]; then
  _g1_mb="$(_gpu_vram_mb 1)"
  if [[ "${_g1_mb}" =~ ^[0-9]+$ ]] && [ "${_g1_mb}" -ge 120000 ]; then
    OPT_MAX_MODEL_LEN=98304
  elif [[ "${_g1_mb}" =~ ^[0-9]+$ ]] && [ "${_g1_mb}" -ge 90000 ]; then
    OPT_MAX_MODEL_LEN=81920
  else
    OPT_MAX_MODEL_LEN=65536
  fi
  echo "GPU 1 VRAM=${_g1_mb:-unknown} MiB: OPT_MAX_MODEL_LEN=${OPT_MAX_MODEL_LEN}" >&2
fi
GEN_PORT="${GEN_PORT:-$((18000 + ((SLURM_JOB_ID % 5000) * 2)))}"
OPT_PORT="${OPT_PORT:-$((GEN_PORT + 1))}"

GEN_PATH="${MODEL_DIR}/${GEN_MODEL}"
OPT_PATH="${MODEL_DIR}/${OPT_MODEL}"

[ -f "${GEN_PATH}/config.json" ] || { echo "Missing GEN weights: ${GEN_PATH}" >&2; exit 1; }
[ -f "${OPT_PATH}/config.json" ] || { echo "Missing OPT weights: ${OPT_PATH}" >&2; exit 1; }

export VLLM_CACHE_ROOT="/scratch/slurm-${SLURM_JOB_ID:-local}/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="/scratch/slurm-${SLURM_JOB_ID:-local}/torchinductor"
export TRITON_CACHE_DIR="/scratch/slurm-${SLURM_JOB_ID:-local}/triton"
mkdir -p "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
mkdir -p "${APO_ASAP_DIR}/logs"

cd "${MODEL_DIR}"
# shellcheck source=/dev/null
source "${MODEL_DIR}/.venv/bin/activate"
export LD_LIBRARY_PATH="$(python -c 'import nvidia.nvjitlink; print(nvidia.nvjitlink.__path__[0])')/lib:${LD_LIBRARY_PATH:-}"

_should_use_eager_opt() {
  case "${OPT_ENFORCE_EAGER}" in
    1|true|yes) return 0 ;;
    0|false|no) return 1 ;;
    auto)
      local vram_mb
      vram_mb="$(nvidia-smi -i 1 --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || true)"
      if [[ "${vram_mb}" =~ ^[0-9]+$ ]] && [ "${vram_mb}" -ge 90000 ]; then
        echo "GPU 1 VRAM=${vram_mb} MiB >= 90000 MiB: launching OPT_MODEL with CUDA graphs" >&2
        return 1
      fi
      echo "GPU 1 VRAM=${vram_mb:-unknown} MiB: launching OPT_MODEL with --enforce-eager" >&2
      return 0
      ;;
    *)
      echo "Unknown OPT_ENFORCE_EAGER=${OPT_ENFORCE_EAGER}; defaulting to auto-eager" >&2
      return 0
      ;;
  esac
}

_start_opt_vllm() {
  local eager_flag="$1"
  local -a extra_args=()
  if [ "${eager_flag}" = "1" ]; then
    extra_args+=(--enforce-eager)
  fi
  (
    export CUDA_VISIBLE_DEVICES=1
    vllm serve "${OPT_PATH}" \
      --served-model-name "${OPT_MODEL}" \
      --dtype bfloat16 \
      --max-model-len "${OPT_MAX_MODEL_LEN}" \
      --max-num-seqs 8 \
      --tensor-parallel-size 1 \
      --gpu-memory-utilization 0.90 \
      "${extra_args[@]}" \
      --reasoning-parser qwen3 \
      --enable-prefix-caching \
      --port "${OPT_PORT}"
  ) &
  OPT_PID=$!
}

(
  export CUDA_VISIBLE_DEVICES=0
  vllm serve "${GEN_PATH}" \
    --served-model-name "${GEN_MODEL}" \
    --dtype auto \
    --max-model-len "${GEN_MAX_MODEL_LEN}" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --generation-config vllm \
    --port "${GEN_PORT}"
) &
GEN_PID=$!

OPT_PID=""
OPT_USED_EAGER=0
if [ "${OPT_MODEL}" = "${GEN_MODEL}" ]; then
  OPT_PORT="${GEN_PORT}"
else
  if _should_use_eager_opt; then
    OPT_USED_EAGER=1
  fi
  _start_opt_vllm "${OPT_USED_EAGER}"
fi

cleanup_vllm() {
  kill "${GEN_PID}" 2>/dev/null || true
  if [ -n "${OPT_PID}" ]; then
    kill "${OPT_PID}" 2>/dev/null || true
  fi
}
trap cleanup_vllm EXIT

wait_ready() {
  local port="$1" name="$2" pid="$3"
  for _ in $(seq 1 180); do
    if curl -fsS "http://localhost:${port}/v1/models" 2>/dev/null | \
        "${APO_VENV}/bin/python" -c 'import json,sys; ids=[x.get("id") for x in json.load(sys.stdin).get("data",[])]; sys.exit(0 if sys.argv[1] in ids else 1)' "${name}" 2>/dev/null; then
      echo "Ready: ${name} on :${port}"
      return 0
    fi
    kill -0 "${pid}" 2>/dev/null || { echo "vLLM died for ${name}" >&2; return 1; }
    sleep 5
  done
  echo "Timeout waiting for ${name}" >&2
  return 1
}

wait_ready "${GEN_PORT}" "${GEN_MODEL}" "${GEN_PID}"
if [ -n "${OPT_PID}" ]; then
  if ! wait_ready "${OPT_PORT}" "${OPT_MODEL}" "${OPT_PID}"; then
    if [ "${OPT_USED_EAGER}" = "0" ] && [ "${OPT_ENFORCE_EAGER}" = "auto" ]; then
      echo "OPT_MODEL failed to start with CUDA graphs; retrying once with --enforce-eager" >&2
      kill "${OPT_PID}" 2>/dev/null || true
      wait "${OPT_PID}" 2>/dev/null || true
      OPT_USED_EAGER=1
      _start_opt_vllm 1
      wait_ready "${OPT_PORT}" "${OPT_MODEL}" "${OPT_PID}"
    else
      exit 1
    fi
  fi
fi

deactivate 2>/dev/null || true
cd "${APO_ASAP_DIR}"
# shellcheck source=/dev/null
source "${APO_VENV}/bin/activate"
