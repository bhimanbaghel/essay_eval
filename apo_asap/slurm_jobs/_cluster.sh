# shellcheck shell=bash
# Cluster paths and SLURM defaults for apo_asap on Pitt CRC.
_SLURM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APO_ASAP_DIR="${APO_ASAP_DIR:-$(cd "${_SLURM_DIR}/.." && pwd)}"
ESSAY_EVAL_DIR="${ESSAY_EVAL_DIR:-$(cd "${APO_ASAP_DIR}/.." && pwd)}"
MODEL_DIR="${MODEL_DIR:-/vast/xli/bkb45/models}"
APO_VENV="${APO_VENV:-/ihome/xli/bkb45/.venvs/apo_asap}"
_DEFAULT_ACE_FW="/ix1/xli/bkb45/GEAR/ace-framework"
if [ -d "/vast/xli/bkb45/ace-framework" ]; then
  _DEFAULT_ACE_FW="/vast/xli/bkb45/ace-framework"
fi
ACE_FRAMEWORK="${ACE_FRAMEWORK:-${_DEFAULT_ACE_FW}}"
NLTK_DATA="${NLTK_DATA:-/ihome/xli/bkb45/nltk_data}"

SLURM_ACCOUNT="${SLURM_ACCOUNT:-xli}"
SLURM_MAIL_USER="${SLURM_MAIL_USER:-bkb45@pitt.edu}"

export APO_ASAP_DIR ESSAY_EVAL_DIR MODEL_DIR APO_VENV ACE_FRAMEWORK NLTK_DATA
export SLURM_ACCOUNT SLURM_MAIL_USER
export PYTHONPATH="${ESSAY_EVAL_DIR}:${PYTHONPATH:-}"
export VLLM_COMPAT=1
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export PYTHONUNBUFFERED=1
