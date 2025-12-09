#!/usr/bin/env bash
# Automates Pensieve TM builds and experiment execution.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ ! -f "${REPO_ROOT}/pyproject.toml" ]]; then
  echo "Error: run this script from the repository root (found ${REPO_ROOT})." >&2
  exit 1
fi

if [[ -z "${OKAPI_HOME:-}" ]]; then
  echo "Error: OKAPI_HOME is not set. Export it to the okapi-apps directory." >&2
  exit 1
fi

if [[ "${CONDA_DEFAULT_ENV:-}" != "tm-retrieval" ]]; then
  echo "Error: activate the 'tm-retrieval' Conda environment before running this script." >&2
  exit 1
fi

CONFIG_PATH="configs/okapi_fuzzy.yaml"
EXPERIMENT_NAME=""
SOURCE_FIELD="source"
TARGET_FIELD="target"
FORCE_BUILD=0
TM_ONLY=0
OVERWRITE=0
EXTRA_ARGS=()

print_usage() {
  cat <<'USAGE'
Usage: scripts/run_okapi_experiment.sh [options] [-- tm-retrieval-flags]

Options:
  -c, --config PATH        Experiment YAML (default: configs/okapi_fuzzy.yaml)
  -e, --experiment NAME    Experiment name within the YAML (default: first entry)
      --source-field NAME  Source column name when building from CSV/JSONL (default: source)
      --target-field NAME  Target column name when building from CSV/JSONL (default: target)
      --force-build        Rebuild the Pensieve TM even if it already exists
      --tm-only            Build the TM and exit without running tm-retrieval
      --overwrite          Allow tm-retrieval to overwrite prior predictions (default: keep existing)
  -h, --help               Show this help message

Additional flags after "--" are forwarded to `tm-retrieval experiments run`.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -c|--config)
      CONFIG_PATH="$2"
      shift 2
      ;;
    -e|--experiment)
      EXPERIMENT_NAME="$2"
      shift 2
      ;;
    --source-field)
      SOURCE_FIELD="$2"
      shift 2
      ;;
    --target-field)
      TARGET_FIELD="$2"
      shift 2
      ;;
    --force-build)
      FORCE_BUILD=1
      shift
      ;;
    --tm-only)
      TM_ONLY=1
      shift
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      print_usage
      exit 1
      ;;
  esac
done

CONFIG_PATH="${CONFIG_PATH/#\~/"$HOME"}"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  if [[ -f "${REPO_ROOT}/${CONFIG_PATH}" ]]; then
    CONFIG_PATH="${REPO_ROOT}/${CONFIG_PATH}"
  else
    echo "Error: config file not found at ${CONFIG_PATH}" >&2
    exit 1
  fi
fi

CFG_METADATA_FILE="$(mktemp)"
python - "${CONFIG_PATH}" "${EXPERIMENT_NAME}" <<'PY' > "${CFG_METADATA_FILE}"
import sys
from pathlib import Path

import yaml

config_path = Path(sys.argv[1])
experiment_name = sys.argv[2] if len(sys.argv) > 2 else ""
with config_path.open("r", encoding="utf-8") as handle:
    payload = yaml.safe_load(handle) or {}
experiments = payload.get("experiments") or []
if not experiments:
    raise SystemExit("Experiment config is empty.")

selected = None
if experiment_name:
    for entry in experiments:
        if str(entry.get("name")) == experiment_name:
            selected = entry
            break
    if selected is None:
        raise SystemExit(f"Experiment '{experiment_name}' not found in {config_path}.")
else:
    selected = experiments[0]

data = selected.get("data") or {}
pensieve = selected.get("pensieve") or {}
dataset = data.get("translation_memories_path")
if not dataset:
    raise SystemExit("translation_memories_path missing in experiment data.")
test_data = data.get("test_data_path")
if not test_data:
    raise SystemExit("test_data_path missing in experiment data.")
source_lang = pensieve.get("source_language") or data.get("source_language") or ""
target_lang = pensieve.get("target_language") or data.get("target_language") or ""
if not source_lang or not target_lang:
    raise SystemExit("Source/target languages must be defined (data.* or pensieve.*).")
tm_directory = pensieve.get("tm_directory")
if not tm_directory:
    raise SystemExit("pensieve.tm_directory is required.")

print(dataset)
print(source_lang)
print(target_lang)
print(tm_directory)
print(selected.get("name", ""))
print(test_data)
PY

CFG_METADATA=()
while IFS= read -r line || [[ -n "${line}" ]]; do
  CFG_METADATA+=("${line}")
done < "${CFG_METADATA_FILE}"
rm -f "${CFG_METADATA_FILE}"

if [[ "${#CFG_METADATA[@]}" -lt 6 ]]; then
  echo "Error: unable to parse experiment metadata from ${CONFIG_PATH}" >&2
  exit 1
fi

DATASET_PATH="${CFG_METADATA[0]}"
SOURCE_LANG="${CFG_METADATA[1]}"
TARGET_LANG="${CFG_METADATA[2]}"
TM_DIRECTORY="${CFG_METADATA[3]}"
EFFECTIVE_EXPERIMENT="${CFG_METADATA[4]}"
TEST_DATA_PATH="${CFG_METADATA[5]}"

resolve_path() {
  local path_value="$1"
  if [[ "${path_value}" = /* ]]; then
    printf '%s' "${path_value}"
  else
    printf '%s' "${REPO_ROOT}/${path_value}"
  fi
}

DATASET_PATH="$(resolve_path "${DATASET_PATH}")"
TM_DIRECTORY="$(resolve_path "${TM_DIRECTORY}")"
TEST_DATA_PATH="$(resolve_path "${TEST_DATA_PATH}")"

if [[ ! -e "${DATASET_PATH}" ]]; then
  echo "Error: dataset path ${DATASET_PATH} does not exist." >&2
  exit 1
fi
if [[ ! -e "${TEST_DATA_PATH}" ]]; then
  echo "Warning: test data path ${TEST_DATA_PATH} does not exist; tm-retrieval may fail." >&2
fi

echo "[okapi] Conda env: ${CONDA_DEFAULT_ENV}"
echo "[okapi] Translation memories (train): ${DATASET_PATH}"
echo "[okapi] Test segments: ${TEST_DATA_PATH}"
echo "[okapi] Language pair: ${SOURCE_LANG} -> ${TARGET_LANG}"
echo "[okapi] Pensieve TM cache: ${TM_DIRECTORY}"

BUILD_ARGS=(
  --dataset "${DATASET_PATH}"
  --source-field "${SOURCE_FIELD}"
  --target-field "${TARGET_FIELD}"
  --source-language "${SOURCE_LANG}"
  --target-language "${TARGET_LANG}"
  --tm-directory "${TM_DIRECTORY}"
)
if [[ ${FORCE_BUILD} -eq 1 ]]; then
  BUILD_ARGS+=(--force)
fi

if [[ ! -d "${TM_DIRECTORY}" || ${FORCE_BUILD} -eq 1 ]]; then
  echo "[okapi] Building Pensieve TM at ${TM_DIRECTORY} from ${DATASET_PATH}"
  python "${SCRIPT_DIR}/build_pensieve_tm.py" "${BUILD_ARGS[@]}"
else
  echo "[okapi] Reusing existing Pensieve TM at ${TM_DIRECTORY}"
fi

if [[ ${TM_ONLY} -eq 1 ]]; then
  echo "[okapi] TM build complete; skipping experiment run."
  exit 0
fi

CMD=(tm-retrieval experiments run "${CONFIG_PATH}")
if [[ ${OVERWRITE} -eq 0 ]]; then
  CMD+=(--no-overwrite)
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[okapi] Running experiment '${EFFECTIVE_EXPERIMENT}' via ${CMD[*]}"
"${CMD[@]}"
