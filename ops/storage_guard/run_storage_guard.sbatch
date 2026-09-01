#!/bin/bash
#SBATCH --job-name=jia84-storage-guard
#SBATCH --output=/work/jq81/cogan_lab_box/CoganLab/JIA-84-storage-guard_%j.out
#SBATCH --error=/work/jq81/cogan_lab_box/CoganLab/JIA-84-storage-guard_%j.err
#SBATCH --time=3-00:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --partition=common
#SBATCH --chdir=/hpc/home/jq81/repos/LexicalNoDelayPipeline

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/hpc/home/jq81/repos/LexicalNoDelayPipeline}"
CONFIG="${STORAGE_GUARD_CONFIG:-${REPO_ROOT}/ops/storage_guard/storage_guard.toml}"
PYTHON_BIN="${PYTHON_BIN:-/hpc/home/jq81/cogan_lab/jq81/miniconda3/bin/python}"
EXECUTE="${EXECUTE:-0}"

if [[ "${EXECUTE}" != "0" && "${EXECUTE}" != "1" ]]; then
    echo "Error: EXECUTE must be 0 or 1." >&2
    exit 2
fi
if [[ ! -f "${CONFIG}" ]]; then
    echo "Error: storage-guard config not found: ${CONFIG}" >&2
    exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Error: Python interpreter is not executable: ${PYTHON_BIN}" >&2
    exit 2
fi

cd "${REPO_ROOT}"

args=(
    -m ops.storage_guard
    --config "${CONFIG}"
    backup
    --all
)
if [[ "${EXECUTE}" == "1" ]]; then
    args+=(--execute)
fi
echo "[$(date --iso-8601=seconds)] starting storage guard (execute=${EXECUTE})"
"${PYTHON_BIN}" "${args[@]}"

if [[ "${EXECUTE}" == "1" ]]; then
    "${PYTHON_BIN}" -m ops.storage_guard \
        --config "${CONFIG}" \
        audit --all --latest
fi

echo "[$(date --iso-8601=seconds)] storage guard completed"

# This wrapper deliberately does not touch existing backup files, refresh their
# timestamps, install a recurring schedule, or delete any destination path.
