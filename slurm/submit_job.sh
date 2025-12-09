#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SLURM_SCRIPT="${SCRIPT_DIR}/p.slurm"
SLURM_CONFIG_FILE="${SCRIPT_DIR}/slurm_config.env"

declare -a CONFIG_ARGS=()
declare -a RESOLVED_CONFIGS=()

CONFIG_DIR_OVERRIDE=""
CONFIG_EXCLUDE_PATTERN="${CONFIG_EXCLUDE_PATTERN:-}"
WANDB_API_KEY="${WANDB_API_KEY:-}"
HUGGINGFACE_API_KEY="${HUGGINGFACE_API_KEY:-}"
GPU_COUNT=""
MEMORY=""
TIME_LIMIT=""
PARTITION=""
JOB_NAME=""
CPUS_PER_TASK=""
NODES=""
NTASKS_PER_NODE=""
NODELIST=""
OUTPUT_FILE_PATTERN=""
ERROR_FILE_PATTERN=""
DRY_RUN=false

# Load defaults from slurm_config.env when available
if [[ -f "${SLURM_CONFIG_FILE}" ]]; then
    # shellcheck source=/dev/null
    source "${SLURM_CONFIG_FILE}"
fi

# Apply fallback defaults when still unset
GPU_COUNT="${GPU_COUNT:-1}"
MEMORY="${MEMORY:-32G}"
TIME_LIMIT="${TIME_LIMIT:-24:00:00}"
PARTITION="${PARTITION:-gpu}"
JOB_NAME="${JOB_NAME:-tm-retrieval}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
NODES="${NODES:-1}"
NTASKS_PER_NODE="${NTASKS_PER_NODE:-1}"
OUTPUT_FILE_PATTERN="${OUTPUT_FILE_PATTERN:-%j_tm-retrieval.out}"
ERROR_FILE_PATTERN="${ERROR_FILE_PATTERN:-%j_tm-retrieval.err}"
CONFIG_SERIES_DIR="${CONFIG_SERIES_DIR:-configs}"

usage() {
    cat <<EOF
Usage: $0 -c CONFIG [ -c CONFIG ... ] [OPTIONS]

Schedule tm-retrieval experiments on Slurm. You can provide multiple -c flags.
Use '-c all' to run every configuration in the target directory (default: configs/).
Options:
  -c, --config PATH       Experiment config file or directory. Repeat to queue multiple files.
                          Special value 'all' runs every YAML file within CONFIG_SERIES_DIR (see --config-dir).
      --config-dir DIR    Directory used when '-c all' is specified (default: ${CONFIG_SERIES_DIR}).
      --exclude PATTERN   Shell glob to skip configs when using '-c all' or directories (e.g. '*sample*').
  -k, --wandb-key KEY     Weights & Biases API key (optional).
      --hf-key KEY        Hugging Face API token (optional).
  -g, --gpus N            GPUs per job (default: ${GPU_COUNT}).
  -m, --memory MEM        Memory per node (default: ${MEMORY}).
  -t, --time LIMIT        Time limit (default: ${TIME_LIMIT}).
  -p, --partition NAME    Partition/queue (default: ${PARTITION}).
  -j, --job-name NAME     Job name (default: ${JOB_NAME}).
      --cpus N            CPUs per task (default: ${CPUS_PER_TASK}).
      --nodes N           Nodes to request (default: ${NODES}).
      --ntasks-per-node N Tasks per node (default: ${NTASKS_PER_NODE}).
      --nodelist LIST     Specific node list.
  -o, --stdout PATTERN    sbatch stdout pattern (default: ${OUTPUT_FILE_PATTERN}).
  -e, --stderr PATTERN    sbatch stderr pattern (default: ${ERROR_FILE_PATTERN}).
  -d, --dry-run           Show the sbatch command without executing it.
  -h, --help              Show this help message.

Examples:
  $0 -c configs/experiment_suite.yaml
  $0 -c configs/bm25.yaml -c configs/e5_multilingual.yaml -g 2 -m 64G
  $0 -c all --exclude '*sample*' --config-dir configs

EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--config)
            [[ $# -lt 2 ]] && { echo "Error: missing argument for $1"; usage; exit 1; }
            CONFIG_ARGS+=("$2")
            shift 2
            ;;
        --config-dir)
            [[ $# -lt 2 ]] && { echo "Error: missing argument for $1"; usage; exit 1; }
            CONFIG_DIR_OVERRIDE="$2"
            shift 2
            ;;
        --exclude)
            [[ $# -lt 2 ]] && { echo "Error: missing argument for $1"; usage; exit 1; }
            CONFIG_EXCLUDE_PATTERN="$2"
            shift 2
            ;;
        -k|--wandb-key)
            [[ $# -lt 2 ]] && { echo "Error: missing argument for $1"; usage; exit 1; }
            WANDB_API_KEY="$2"
            shift 2
            ;;
        --hf-key)
            [[ $# -lt 2 ]] && { echo "Error: missing argument for $1"; usage; exit 1; }
            HUGGINGFACE_API_KEY="$2"
            shift 2
            ;;
        -g|--gpus)
            GPU_COUNT="$2"; shift 2 ;;
        -m|--memory)
            MEMORY="$2"; shift 2 ;;
        -t|--time)
            TIME_LIMIT="$2"; shift 2 ;;
        -p|--partition)
            PARTITION="$2"; shift 2 ;;
        -j|--job-name)
            JOB_NAME="$2"; shift 2 ;;
        --cpus)
            CPUS_PER_TASK="$2"; shift 2 ;;
        --nodes)
            NODES="$2"; shift 2 ;;
        --ntasks-per-node)
            NTASKS_PER_NODE="$2"; shift 2 ;;
        --nodelist)
            NODELIST="$2"; shift 2 ;;
        -o|--stdout)
            OUTPUT_FILE_PATTERN="$2"; shift 2 ;;
        -e|--stderr)
            ERROR_FILE_PATTERN="$2"; shift 2 ;;
        -d|--dry-run)
            DRY_RUN=true; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ ${#CONFIG_ARGS[@]} -eq 0 ]]; then
    echo "Error: at least one -c/--config must be provided." >&2
    usage
    exit 1
fi

lower_first="${CONFIG_ARGS[0],,}"
if [[ "${lower_first}" == "all" ]]; then
    if [[ ${#CONFIG_ARGS[@]} -gt 1 ]]; then
        echo "Error: '-c all' cannot be combined with other config paths." >&2
        exit 1
    fi
    CONFIG_LIST_EXPORT="ALL"
else
    CONFIG_DIR_OVERRIDE="${CONFIG_DIR_OVERRIDE:-}"
    CONFIG_LIST_EXPORT=""
    for item in "${CONFIG_ARGS[@]}"; do
        if [[ "$item" = /* ]]; then
            path="$item"
        else
            path="${PROJECT_ROOT}/${item}"
        fi

        if [[ -d "$path" ]]; then
            while IFS= read -r f; do
                [[ -z "$f" ]] && continue
                RESOLVED_CONFIGS+=("$f")
            done < <(find "$path" -maxdepth 1 -type f \( -name "*.yaml" -o -name "*.yml" \) | sort)
        else
            if [[ ! -f "$path" ]]; then
                echo "Error: configuration not found: $path" >&2
                exit 1
            fi
            RESOLVED_CONFIGS+=("$path")
        fi
    done

    if [[ ${#RESOLVED_CONFIGS[@]} -eq 0 ]]; then
        echo "Error: no configuration files matched the provided arguments." >&2
        exit 1
    fi

    # Remove duplicates and convert to project-relative paths
    declare -A seen_configs
    declare -a relative_configs=()
    for cfg in "${RESOLVED_CONFIGS[@]}"; do
        rel="${cfg#$PROJECT_ROOT/}"
        if [[ -n "${seen_configs[$rel]:-}" ]]; then
            continue
        fi
        seen_configs["$rel"]=1
        relative_configs+=("$rel")
    done

    CONFIG_LIST_EXPORT="$(IFS='|'; echo "${relative_configs[*]}")"
    if [[ -z "$CONFIG_LIST_EXPORT" ]]; then
        echo "Error: unable to construct CONFIG_LIST." >&2
        exit 1
    fi
fi

CONFIG_SERIES_DIR="${CONFIG_DIR_OVERRIDE:-$CONFIG_SERIES_DIR}"

# Compose export variables for sbatch
EXPORT_VARS="HOST_PROJECT_ROOT=${PROJECT_ROOT},CONFIG_LIST=${CONFIG_LIST_EXPORT},CONFIG_SERIES_DIR=${CONFIG_SERIES_DIR}"

if [[ -n "$CONFIG_EXCLUDE_PATTERN" ]]; then
    EXPORT_VARS="${EXPORT_VARS},CONFIG_EXCLUDE_PATTERN=${CONFIG_EXCLUDE_PATTERN}"
fi

if [[ -n "$WANDB_API_KEY" ]]; then
    EXPORT_VARS="${EXPORT_VARS},WANDB_API_KEY=${WANDB_API_KEY}"
fi
if [[ -n "$HUGGINGFACE_API_KEY" ]]; then
    EXPORT_VARS="${EXPORT_VARS},HUGGINGFACE_API_KEY=${HUGGINGFACE_API_KEY}"
fi

# Build sbatch command
SBATCH_CMD=(sbatch
    "--job-name=${JOB_NAME}"
    "--partition=${PARTITION}"
    "--gres=gpu:${GPU_COUNT}"
    "--mem=${MEMORY}"
    "--time=${TIME_LIMIT}"
    "--cpus-per-task=${CPUS_PER_TASK}"
    "--nodes=${NODES}"
    "--ntasks-per-node=${NTASKS_PER_NODE}"
    "--output=${OUTPUT_FILE_PATTERN}"
    "--error=${ERROR_FILE_PATTERN}"
    "--export=${EXPORT_VARS}"
)

if [[ -n "$NODELIST" ]]; then
    SBATCH_CMD+=("--nodelist=${NODELIST}")
fi

SBATCH_CMD+=("${SLURM_SCRIPT}")

echo "===== tm-retrieval Slurm Submission ====="
echo "Project root: ${PROJECT_ROOT}"
echo "Slurm script: ${SLURM_SCRIPT}"
if [[ "${CONFIG_LIST_EXPORT}" == "ALL" ]]; then
    echo "Configs: ALL (directory: ${CONFIG_SERIES_DIR}, exclude: ${CONFIG_EXCLUDE_PATTERN:-<none>})"
else
    echo "Configs:"
    IFS='|' read -r -a preview <<< "${CONFIG_LIST_EXPORT}"
    for cfg in "${preview[@]}"; do
        echo "  - ${cfg}"
    done
fi
echo "GPU count: ${GPU_COUNT}"
echo "Memory: ${MEMORY}"
echo "Time limit: ${TIME_LIMIT}"
echo "Partition: ${PARTITION}"
echo "CPUs per task: ${CPUS_PER_TASK}"
echo "Nodes: ${NODES}"
if [[ -n "$NODELIST" ]]; then
    echo "Node list: ${NODELIST}"
fi
if [[ -n "$WANDB_API_KEY" ]]; then
    echo "W&B API key: provided"
else
    echo "W&B API key: not provided"
fi
if [[ -n "$HUGGINGFACE_API_KEY" ]]; then
    echo "HF API key: provided"
else
    echo "HF API key: not provided"
fi
echo "========================================="

if [[ "${DRY_RUN}" == true ]]; then
    echo "Dry run enabled. Command:"
    printf '%q ' "${SBATCH_CMD[@]}"
    echo
    exit 0
fi

echo "Submitting job..."
if "${SBATCH_CMD[@]}"; then
    echo "Job submitted. Monitor with: squeue -u \$(whoami)"
else
    echo "Failed to submit job." >&2
    exit 1
fi
