#!/usr/bin/env bash

# shellcheck shell=bash

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Error: run this script with 'source slurm/set_environment.sh' so the environment stays active." >&2
  exit 1
fi

log() {
  echo "[env] $*"
}

fail() {
  log "Error: $*"
  return 1
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    fail "Required command '$1' not found."
    return 1
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TM_PROJECT_ROOT="${TM_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
export TM_PROJECT_ROOT

ENV_NAME="${TM_ENV_NAME:-tm-retrieval}"

CONDA_PROFILE_PATH="${TM_CONDA_PROFILE:-/home/gplsi/rst29/anaconda3/etc/profile.d/conda.sh}"

if ! command -v conda >/dev/null 2>&1; then
  if [[ -f "${CONDA_PROFILE_PATH}" ]]; then
    log "Sourcing Conda profile script: ${CONDA_PROFILE_PATH}"
    # shellcheck source=/dev/null
    source "${CONDA_PROFILE_PATH}"
  fi
fi

require_cmd conda || return 1

if ! eval "$(conda shell.bash hook 2>/dev/null)"; then
  if [[ -f "${CONDA_PROFILE_PATH}" ]]; then
    log "Falling back to sourcing ${CONDA_PROFILE_PATH}."
    # shellcheck source=/dev/null
    source "${CONDA_PROFILE_PATH}" || {
      fail "Unable to source '${CONDA_PROFILE_PATH}'."
      return 1
    }
  else
    fail "Unable to initialize Conda shell integration."
    return 1
  fi
fi

log "Activating Conda environment '${ENV_NAME}'."
if ! conda activate "${ENV_NAME}"; then
  fail "Failed to activate Conda environment '${ENV_NAME}'."
  return 1
fi

export PYTHONPATH="${TM_PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
log "Environment ready. Python: $(which python)"
log "Active Conda env: ${CONDA_DEFAULT_ENV:-unknown}"
log "Telemetry collectors require NVIDIA/NVML access plus CodeCarbon metadata. Configure overrides via the CLI (--telemetry-*) or export CODECARBON_HOME/CODECARBON_API_URL as needed for this cluster."

# Pensieve/Okapi prerequisites.
if [[ -z "${OKAPI_HOME:-}" ]]; then
  export OKAPI_HOME="${TM_PROJECT_ROOT}/okapi"
fi
if [[ -z "${JAVA_HOME:-}" ]]; then
  export JAVA_HOME="${JAVA_HOME_OVERRIDE:-/usr/lib/jvm/java-17-openjdk}"
fi
export PENSIEVE_TM_DIR="${PENSIEVE_TM_DIR:-${TM_PROJECT_ROOT}/outputs/pensieve/sample_tm.pentm}"
log "Pensieve variables -> OKAPI_HOME=${OKAPI_HOME}, JAVA_HOME=${JAVA_HOME}, PENSIEVE_TM_DIR=${PENSIEVE_TM_DIR}"
