#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PYTHON_EXEC="${PYTHON_EXEC:-python}"
GPU_IDS="${GPU_IDS:-}"
DRY_RUN="${DRY_RUN:-0}"

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 <config.yaml> <analysis_name> [analysis args...]" >&2
  echo "Example: $0 /path/to/config.yaml r_subset_stability --dataset dreamt --task sleep_stage --gpu-id 0" >&2
  exit 2
fi

CONFIG="$1"
ANALYSIS_NAME="$2"
shift 2

args=(run "${ANALYSIS_NAME}" --config "${CONFIG}")
if [[ -n "${GPU_IDS}" ]]; then
  args+=(--gpu-id "${GPU_IDS}")
fi
if [[ "${DRY_RUN}" == "1" ]]; then
  args+=(--dry-run)
fi

"${PYTHON_EXEC}" biosynergy/task/analysis/run.py "${args[@]}" "$@"
