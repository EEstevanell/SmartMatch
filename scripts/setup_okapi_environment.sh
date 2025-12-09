#!/usr/bin/env bash
# Helper to configure environment variables for Okapi/Pensieve workflows.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Error: source this script (e.g., 'source scripts/setup_okapi_environment.sh --okapi-home /path/to/okapi')." >&2
  exit 1
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OKAPI_HOME_ARG="${OKAPI_HOME:-}"
JAVA_HOME_ARG="${JAVA_HOME:-}"
TM_DIR_ARG="${PENSIEVE_TM_DIR:-${REPO_ROOT}/outputs/pensieve/sample_tm.pentm}"
EXTRA_PATH=()

print_usage() {
  cat <<'USAGE'
Usage: source scripts/setup_okapi_environment.sh [options]

Options:
  --okapi-home PATH   Path to the okapi-apps bundle (required if OKAPI_HOME not already set).
  --java-home PATH    Path to the JDK used for Tikal/Pensieve (defaults to existing JAVA_HOME).
  --tm-dir PATH       Default Pensieve TM cache (default: outputs/pensieve/sample_tm.pentm).
  --add-to-path PATH  Append an additional directory to PATH (repeatable).
  -h, --help          Show this message.

This script should be sourced so the exported variables remain active in your shell.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --okapi-home)
      OKAPI_HOME_ARG="$2"
      shift 2
      ;;
    --java-home)
      JAVA_HOME_ARG="$2"
      shift 2
      ;;
    --tm-dir)
      TM_DIR_ARG="$2"
      shift 2
      ;;
    --add-to-path)
      EXTRA_PATH+=("$2")
      shift 2
      ;;
    -h|--help)
      print_usage
      return 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      print_usage
      return 1
      ;;
  esac
done

if [[ -z "${OKAPI_HOME_ARG}" ]]; then
  echo "Error: --okapi-home is required (or set OKAPI_HOME beforehand)." >&2
  return 1
fi

OKAPI_HOME_RESOLVED="$(cd "${OKAPI_HOME_ARG}" && pwd)"
if [[ ! -d "${OKAPI_HOME_RESOLVED}" ]]; then
  echo "Error: OKAPI_HOME directory not found at ${OKAPI_HOME_RESOLVED}." >&2
  return 1
fi

if [[ -n "${JAVA_HOME_ARG}" ]]; then
  JAVA_HOME_RESOLVED="$(cd "${JAVA_HOME_ARG}" && pwd)"
else
  JAVA_HOME_RESOLVED="${JAVA_HOME:-}"
fi

if [[ -z "${JAVA_HOME_RESOLVED}" ]]; then
  echo "Warning: JAVA_HOME not provided; JVM-dependent commands may fail." >&2
else
  if [[ ! -d "${JAVA_HOME_RESOLVED}" ]]; then
    echo "Error: JAVA_HOME directory not found at ${JAVA_HOME_RESOLVED}." >&2
    return 1
  fi
  export JAVA_HOME="${JAVA_HOME_RESOLVED}"
fi

TM_DIR_RESOLVED="$(cd "$(dirname "${TM_DIR_ARG}")" && pwd)/$(basename "${TM_DIR_ARG}")"

export OKAPI_HOME="${OKAPI_HOME_RESOLVED}"
export PENSIEVE_TM_DIR="${TM_DIR_RESOLVED}"

PATH_UPDATE=("${OKAPI_HOME}/tikal" "${OKAPI_HOME}/bin")
PATH_UNIQUE=()

for entry in "${PATH_UPDATE[@]}" "${EXTRA_PATH[@]}"; do
  if [[ -d "${entry}" ]]; then
    PATH_UNIQUE+=("${entry}")
  fi
done

for entry in "${PATH_UNIQUE[@]}"; do
  if [[ ":$PATH:" != *":${entry}:"* ]]; then
    export PATH="${entry}:${PATH}"
  fi
done

if [[ ! -f "${OKAPI_HOME}/tikal.sh" && ! -f "${OKAPI_HOME}/tikal" ]]; then
  echo "Warning: Tikal binary not found under ${OKAPI_HOME}; ensure okapi-apps is installed." >&2
fi

echo "[okapi env] OKAPI_HOME=${OKAPI_HOME}"
echo "[okapi env] JAVA_HOME=${JAVA_HOME:-unset}"
echo "[okapi env] PENSIEVE_TM_DIR=${PENSIEVE_TM_DIR}"
echo "[okapi env] PATH entries added: ${PATH_UNIQUE[*]:-none}"
echo "Environment ready. Use scripts/run_okapi_experiment.sh to build and execute Pensieve runs."
