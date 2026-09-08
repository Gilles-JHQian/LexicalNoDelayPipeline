#!/bin/bash
# Executed from a frozen release directory; sbatch/scrontab supply resources.
set -euo pipefail
umask 077
TASK_RELEASE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$TASK_RELEASE"
if [[ -f RELEASE.sha256 ]]; then
    sha256sum --check --status RELEASE.sha256
fi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
if [[ -f RELEASE_COMMIT ]]; then
    export BACKUP_RELEASE_COMMIT
    BACKUP_RELEASE_COMMIT=$(cat RELEASE_COMMIT)
fi
TASK_LOG_ROOT="${BACKUP_LOG_ROOT:-/hpc/home/jq81/repos/.jia84-backup-state/logs}"
mkdir -p "$TASK_LOG_ROOT"
# scrontab reuses one Slurm job ID across months; retain separate run logs too.
TASK_RUN_LOG="$TASK_LOG_ROOT/${SLURM_JOB_ID:-manual}_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
echo "[$(date -Is)] JIA-84 backup; log=$TASK_RUN_LOG; release=$TASK_RELEASE"
trap 'TASK_EXIT=$?; echo "[$(date -Is)] exit=$TASK_EXIT; log=$TASK_RUN_LOG"; exit "$TASK_EXIT"' EXIT
"${BACKUP_PYTHON:-/hpc/home/jq81/cogan_lab/jq81/miniconda3/bin/python3}" \
    -m ops.storage_guard.monthly --config "$TASK_RELEASE/ops/storage_guard/monthly.json" --execute \
    > "$TASK_RUN_LOG" 2>&1
