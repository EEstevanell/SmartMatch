#!/usr/bin/env bash
set -euo pipefail

# Resolve project root even when Slurm copies the script into /var/spool/slurm.
PROJECT_ROOT="${TM_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_ROOT}"

if [[ ! -f "slurm/set_environment.sh" ]]; then
  echo "Missing slurm/set_environment.sh in ${PROJECT_ROOT}" >&2
  exit 1
fi

source slurm/set_environment.sh

WEAVIATE_NAME="weaviate-batch"
WEAVIATE_IMAGE="cr.weaviate.io/semitechnologies/weaviate:1.34.0"

cleanup() {
  docker stop "${WEAVIATE_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker run -d --rm \
  --name "${WEAVIATE_NAME}" \
  -p 8080:8080 \
  -p 50051:50051 \
  "${WEAVIATE_IMAGE}"

echo "[batch] Waiting for Weaviate to become ready..."
until curl -sf "http://localhost:8080/v1/.well-known/ready" >/dev/null; do
  sleep 5
done
echo "[batch] Weaviate is ready."

python scripts/run_all_experiments.py
