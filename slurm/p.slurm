#!/bin/bash

set -euo pipefail

log() {
    echo "[slurm] $*"
}

fail() {
    log "Error: $*"
    exit 1
}

require_cmd() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        fail "Required command '$cmd' not found on PATH."
    fi
}

require_cmd realpath

HOST_PROJECT_ROOT="${HOST_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG_LIST="${CONFIG_LIST:-}"
CONFIG_SERIES_DIR="${CONFIG_SERIES_DIR:-configs}"
CONFIG_EXCLUDE_PATTERN="${CONFIG_EXCLUDE_PATTERN:-}"
ENV_SCRIPT_PATH="${ENV_SCRIPT_PATH:-$HOST_PROJECT_ROOT/slurm/set_environment.sh}"
PYTHON_COMMAND="${PYTHON_COMMAND:-python}"
REQUIRE_WEAVIATE="${TM_REQUIRE_WEAVIATE:-1}"
WEAVIATE_CONTAINER_NAME="${TM_WEAVIATE_CONTAINER:-weaviate}"
WEAVIATE_IMAGE="${TM_WEAVIATE_IMAGE:-cr.weaviate.io/semitechnologies/weaviate:1.34.0}"
WEAVIATE_VOLUME="${TM_WEAVIATE_VOLUME:-weaviate_data}"
WEAVIATE_CLUSTER_HOSTNAME="${TM_WEAVIATE_CLUSTER_HOSTNAME:-node1}"

if [[ -z "$CONFIG_LIST" ]]; then
    fail "CONFIG_LIST is empty. Use submit_job.sh -c <config> (or -c all)."
fi

log "===== TM Retrieval Job Started ====="
log "Job ID: ${SLURM_JOB_ID:-unknown}"
log "Node: $(hostname)"
log "Started at: $(date)"
log "User: $(whoami)"
log "Project root: ${HOST_PROJECT_ROOT}"
log "===================================="

declare -a CONFIG_PATHS=()

collect_configs_from_dir() {
    local search_dir="$1"
    if [[ ! -d "$search_dir" ]]; then
        fail "Config directory not found: $search_dir"
    fi
    find "$search_dir" -maxdepth 1 -type f \( -name "*.yaml" -o -name "*.yml" \) | sort
}

if [[ "$CONFIG_LIST" == "ALL" ]]; then
    while IFS= read -r path; do
        CONFIG_PATHS+=("$path")
    done < <(collect_configs_from_dir "$HOST_PROJECT_ROOT/$CONFIG_SERIES_DIR")
else
    IFS='|' read -r -a supplied_configs <<< "$CONFIG_LIST"
    for item in "${supplied_configs[@]}"; do
        if [[ "$item" = /* ]]; then
            CONFIG_PATHS+=("$item")
        else
            CONFIG_PATHS+=("$HOST_PROJECT_ROOT/$item")
        fi
    done
fi

if [[ ${#CONFIG_PATHS[@]} -eq 0 ]]; then
    fail "No configuration paths resolved."
fi

if [[ -n "$CONFIG_EXCLUDE_PATTERN" ]]; then
    tmp_paths=()
    for cfg in "${CONFIG_PATHS[@]}"; do
        if [[ $(basename "$cfg") == $CONFIG_EXCLUDE_PATTERN ]]; then
            log "Skipping ${cfg} (matches exclude pattern)."
            continue
        fi
        tmp_paths+=("$cfg")
    done
    CONFIG_PATHS=("${tmp_paths[@]}")
fi

declare -A seen
validated=()
for cfg in "${CONFIG_PATHS[@]}"; do
    if [[ ! -f "$cfg" ]]; then
        fail "Configuration file not found: $cfg"
    fi
    resolved="$(realpath "$cfg")"
    if [[ -n "${seen[$resolved]:-}" ]]; then
        continue
    fi
    seen["$resolved"]=1
    validated+=("$resolved")
done
CONFIG_PATHS=("${validated[@]}")

if [[ ${#CONFIG_PATHS[@]} -eq 0 ]]; then
    fail "No usable configuration files after validation."
fi

log "Configurations to run:"
for cfg in "${CONFIG_PATHS[@]}"; do
    rel="$(realpath --relative-to="$HOST_PROJECT_ROOT" "$cfg")"
    log "  - $rel"
done

if [[ ! -f "$ENV_SCRIPT_PATH" ]]; then
    fail "Environment script not found: $ENV_SCRIPT_PATH"
fi

log "Sourcing environment: $ENV_SCRIPT_PATH"
# shellcheck source=/dev/null
source "$ENV_SCRIPT_PATH"

if resolved_python="$(command -v "$PYTHON_COMMAND" 2>/dev/null)"; then
    PYTHON_COMMAND="$resolved_python"
else
    if resolved_python="$(command -v python 2>/dev/null)"; then
        PYTHON_COMMAND="$resolved_python"
    elif resolved_python="$(command -v python3 2>/dev/null)"; then
        PYTHON_COMMAND="$resolved_python"
    else
        fail "Python executable '${PYTHON_COMMAND}' not found after environment setup."
    fi
fi
export PYTHON_COMMAND

log "Python executable: ${PYTHON_COMMAND}"
log "Active Conda environment: ${CONDA_DEFAULT_ENV:-unknown}"
log "===================================="

normalize_hf_token() {
    local token=""
    if [[ -n "${HUGGINGFACE_API_KEY:-}" ]]; then
        token="${HUGGINGFACE_API_KEY}"
    elif [[ -n "${HUGGINGFACEHUB_API_TOKEN:-}" ]]; then
        token="${HUGGINGFACEHUB_API_TOKEN}"
    elif [[ -n "${HF_TOKEN:-}" ]]; then
        token="${HF_TOKEN}"
    fi

    if [[ -z "$token" ]]; then
        return 1
    fi

    export HUGGINGFACE_API_KEY="$token"
    export HUGGINGFACEHUB_API_TOKEN="$token"
    export HF_TOKEN="$token"
    return 0
}

huggingface_logged_in() {
    if command -v hf >/dev/null 2>&1; then
        if hf api whoami >/dev/null 2>&1; then
            return 0
        fi
    fi
    if command -v huggingface-cli >/dev/null 2>&1; then
        if huggingface-cli whoami >/dev/null 2>&1; then
            return 0
        fi
    fi
    return 1
}

huggingface_login() {
    if ! normalize_hf_token; then
        log "Hugging Face token not provided; skipping CLI login."
        return 0
    fi

    if huggingface_logged_in; then
        log "Hugging Face CLI already authenticated; skipping login."
        return 0
    fi

    local token="$HF_TOKEN"

    if command -v hf >/dev/null 2>&1; then
        log "Authenticating with Hugging Face via 'hf auth login --token ***'."
        if hf auth login --token "$token" >/dev/null 2>&1; then
            log "Hugging Face login succeeded (hf)."
            return 0
        fi
        log "Hugging Face login via 'hf' CLI failed."
    fi

    if command -v huggingface-cli >/dev/null 2>&1; then
        log "Authenticating with Hugging Face via 'huggingface-cli login --token ***'."
        if huggingface-cli login --token "$token" >/dev/null 2>&1; then
            log "Hugging Face login succeeded (huggingface-cli)."
            return 0
        fi
        if printf '%s\n' "$token" | huggingface-cli login >/dev/null 2>&1; then
            log "Hugging Face login succeeded using stdin (huggingface-cli)."
            return 0
        fi
        log "Hugging Face login via 'huggingface-cli' failed."
    fi

    log "Hugging Face CLI not available; unable to authenticate automatically."
    return 1
}

if ! huggingface_login; then
    log "Continuing without confirmed Hugging Face authentication."
fi

start_weaviate_with_docker() {
    local docker_bin="$1"
    local status

    status="$("$docker_bin" inspect -f '{{.State.Status}}' "$WEAVIATE_CONTAINER_NAME" 2>/dev/null || true)"
    if [[ "$status" == "running" ]]; then
        log "Weaviate already running (container: $WEAVIATE_CONTAINER_NAME)."
        return 0
    elif [[ -n "$status" ]]; then
        log "Starting existing Weaviate container '$WEAVIATE_CONTAINER_NAME'."
        if "$docker_bin" start "$WEAVIATE_CONTAINER_NAME" >/dev/null 2>&1; then
            return 0
        fi
        log "Existing Weaviate container failed to start; removing for clean launch."
        "$docker_bin" rm -f "$WEAVIATE_CONTAINER_NAME" >/dev/null 2>&1 || true
    fi

    log "Pulling Weaviate image '${WEAVIATE_IMAGE}' (skip if cached)."
    if ! "$docker_bin" pull "$WEAVIATE_IMAGE" >/dev/null 2>&1; then
        log "Warning: Unable to pull ${WEAVIATE_IMAGE}; using local image if present."
    fi

    if ! "$docker_bin" volume inspect "$WEAVIATE_VOLUME" >/dev/null 2>&1; then
        log "Creating Docker volume ${WEAVIATE_VOLUME}."
        if ! "$docker_bin" volume create "$WEAVIATE_VOLUME" >/dev/null 2>&1; then
            log "Failed to create Docker volume ${WEAVIATE_VOLUME}."
            return 1
        fi
    fi

    log "Launching Weaviate container via 'docker run'."
    if "$docker_bin" run -d \
        --name "$WEAVIATE_CONTAINER_NAME" \
        --restart on-failure \
        -p 8080:8080 \
        -p 50051:50051 \
        -v "${WEAVIATE_VOLUME}:/var/lib/weaviate" \
        -e QUERY_DEFAULTS_LIMIT=25 \
        -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
        -e PERSISTENCE_DATA_PATH=/var/lib/weaviate \
        -e CLUSTER_HOSTNAME="$WEAVIATE_CLUSTER_HOSTNAME" \
        -e DEFAULT_VECTORIZER_MODULE=none \
        -e ENABLE_MODULES=none \
        "$WEAVIATE_IMAGE" \
        --host 0.0.0.0 \
        --port 8080 \
        --scheme http >/dev/null 2>&1; then
        return 0
    fi

    log "Failed to launch Weaviate container via docker run."
    return 1
}

ensure_weaviate() {
    local compose_file="$HOST_PROJECT_ROOT/docker-compose.yaml"
    if [[ ! -f "$compose_file" ]]; then
        log "docker-compose.yaml missing; skipping Weaviate bootstrap."
        return 0
    fi

    local compose_cmd=()
    local docker_bin=""
    if command -v docker >/dev/null 2>&1; then
        docker_bin="$(command -v docker)"
    fi
    if [[ -n "$docker_bin" ]] && "$docker_bin" compose version >/dev/null 2>&1; then
        compose_cmd=("$docker_bin" compose -f "$compose_file")
    elif command -v docker-compose >/dev/null 2>&1; then
        compose_cmd=(docker-compose -f "$compose_file")
    fi

    if [[ ${#compose_cmd[@]} -eq 0 && -z "$docker_bin" ]]; then
        log "No Docker binary available; cannot start Weaviate."
        return 1
    fi

    if [[ ${#compose_cmd[@]} -gt 0 ]]; then
        if "${compose_cmd[@]}" ps --status running --services 2>/dev/null | grep -Fxq "weaviate"; then
            log "Weaviate already running."
            return 0
        fi

        log "Starting Weaviate container via docker compose."
        if ! "${compose_cmd[@]}" up -d weaviate; then
            log "Failed to start Weaviate with docker compose."
            if [[ -z "$docker_bin" ]]; then
                return 1
            fi
            log "Retrying Weaviate startup with 'docker run'."
            if ! start_weaviate_with_docker "$docker_bin"; then
                return 1
            fi
        fi
    else
        log "Docker Compose unavailable; falling back to 'docker run' strategy."
        if ! start_weaviate_with_docker "$docker_bin"; then
            return 1
        fi
    fi

    local attempts=0
    local max_attempts=30
    while (( attempts < max_attempts )); do
        if curl -sf "http://localhost:8080/v1/.well-known/ready" >/dev/null 2>&1; then
            log "Weaviate is ready."
            return 0
        fi
        sleep 2
        ((attempts++))
    done

    log "Weaviate readiness timed out."
    return 1
}

if ! ensure_weaviate; then
    if [[ "$REQUIRE_WEAVIATE" == "1" ]]; then
        fail "Weaviate requirement not satisfied."
    else
        log "Continuing without confirmed Weaviate."
    fi
fi

cd "$HOST_PROJECT_ROOT"

RUNNER_SCRIPT="$HOST_PROJECT_ROOT/scripts/run_slurm_experiments.py"
if [[ ! -f "$RUNNER_SCRIPT" ]]; then
    fail "Runner script not found: $RUNNER_SCRIPT"
fi

cmd=("$PYTHON_COMMAND" "$RUNNER_SCRIPT" "--overwrite")
cmd+=("${CONFIG_PATHS[@]}")

log "Executing orchestrator: ${cmd[*]}"
if command -v srun >/dev/null 2>&1; then
    srun --ntasks=1 "${cmd[@]}"
else
    "${cmd[@]}"
fi

log "===== Job Completed Successfully ====="
log "Finished at: $(date)"
