#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_EXEC="${PYTHON_EXEC:-python}"
TORCHRUN_EXEC="${TORCHRUN_EXEC:-torchrun}"
DRY_RUN="${DRY_RUN:-0}"
NCCL_TIMEOUT="${NCCL_TIMEOUT:-10800}"
PORT_BASE="${PORT_BASE:-48400}"

GPU_IDS_ENV_SET=0
GPU_IDS_ENV_VALUE=""
if [[ ${GPU_IDS+x} ]]; then
  GPU_IDS_ENV_SET=1
  GPU_IDS_ENV_VALUE="${GPU_IDS}"
fi
NPROC_ENV_SET=0
NPROC_ENV_VALUE=""
if [[ ${NPROC_PER_NODE+x} ]]; then
  NPROC_ENV_SET=1
  NPROC_ENV_VALUE="${NPROC_PER_NODE}"
fi

if [[ "$#" -lt 1 ]]; then
  echo "Usage: $0 <config.yaml>" >&2
  echo "Example: $0 /path/to/config.yaml" >&2
  exit 2
fi

CONFIG="$1"
shift 1

if ! RUNTIME_OUTPUT="$("${PYTHON_EXEC}" - "${CONFIG}" "${GPU_IDS_ENV_SET}" "${GPU_IDS_ENV_VALUE}" "${NPROC_ENV_SET}" "${NPROC_ENV_VALUE}" <<'PY'
import sys

import yaml


def gpu_ids(raw):
    if isinstance(raw, str):
        values = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        values = [raw]
    try:
        parsed = [int(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gpu_ids must be integers, got {raw!r}") from exc
    if not parsed or any(value < 0 for value in parsed):
        raise ValueError(f"gpu_ids must contain at least one non-negative id, got {raw!r}")
    return parsed


config_path, gpu_env_set, gpu_env, nproc_env_set, nproc_env = sys.argv[1:]
with open(config_path, encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle) or {}
runtime = cfg.get("runtime", {})
if not isinstance(runtime, dict):
    raise TypeError("runtime must be a mapping")

env_controls_gpus = gpu_env_set == "1"
resolved_gpus = gpu_ids(gpu_env if env_controls_gpus else runtime.get("gpu_ids", [0]))
if nproc_env_set == "1":
    nproc = int(nproc_env)
elif env_controls_gpus:
    nproc = len(resolved_gpus)
else:
    nproc = int(runtime.get("nproc_per_node", len(resolved_gpus)))
if nproc <= 0:
    raise ValueError(f"nproc_per_node must be positive, got {nproc}")
if nproc > len(resolved_gpus):
    raise ValueError(
        f"nproc_per_node={nproc} exceeds the {len(resolved_gpus)} configured GPU ids"
    )

print(",".join(str(value) for value in resolved_gpus))
print(nproc)
PY
)"; then
  echo "Failed to resolve runtime.gpu_ids/nproc_per_node from ${CONFIG}." >&2
  exit 1
fi
mapfile -t RUNTIME_VALUES <<< "${RUNTIME_OUTPUT}"
GPU_IDS="${RUNTIME_VALUES[0]}"
NPROC_PER_NODE="${RUNTIME_VALUES[1]}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-7200}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

if ! DATASET_OUTPUT="$("${PYTHON_EXEC}" - "${CONFIG}" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])) or {}
for x in cfg.get("datasets", []):
    print(x)
PY
)"; then
  echo "Failed to read datasets from ${CONFIG}." >&2
  exit 1
fi
mapfile -t DATASETS <<< "${DATASET_OUTPUT}"
if [[ "${#DATASETS[@]}" -eq 0 || -z "${DATASETS[0]}" ]]; then
  echo "No datasets configured in ${CONFIG}." >&2
  exit 2
fi

for dataset in "${DATASETS[@]}"; do
  port=$((PORT_BASE))
  echo "[DATASET] ${dataset}"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[DRY_RUN] ${TORCHRUN_EXEC} --nproc_per_node=${NPROC_PER_NODE} --master_port=${port} biosynergy/runs/pretrain.py --config ${CONFIG} --dataset ${dataset} --gpu-id ${GPU_IDS} --ddp"
  else
    "${TORCHRUN_EXEC}" --nproc_per_node="${NPROC_PER_NODE}" --master_addr=127.0.0.1 --master_port="${port}" \
      biosynergy/runs/pretrain.py --config "${CONFIG}" --dataset "${dataset}" --gpu-id "${GPU_IDS}" --ddp --nccl-timeout "${NCCL_TIMEOUT}"
  fi

  if ! JOB_OUTPUT="$("${PYTHON_EXEC}" - "${CONFIG}" "${dataset}" <<'PY'
import sys, yaml
from biosynergy.data.registry import TASKS
cfg = yaml.safe_load(open(sys.argv[1])) or {}
dataset = sys.argv[2]
for seed in cfg.get("runtime", {}).get("seeds", [2026, 2027, 2028]):
    for mode in cfg.get("downstream_modes", ["linear_probing", "fine_tune"]):
        for task in TASKS[dataset]:
            print(f"{seed}\t{mode}\t{task['specific_task']}")
PY
)"; then
    echo "Failed to generate downstream jobs for ${dataset}." >&2
    exit 1
  fi
  mapfile -t JOBS <<< "${JOB_OUTPUT}"
  if [[ "${#JOBS[@]}" -eq 0 || -z "${JOBS[0]}" ]]; then
    echo "No downstream jobs configured for ${dataset}." >&2
    exit 2
  fi
  for job in "${JOBS[@]}"; do
    IFS=$'\t' read -r seed mode task <<< "${job}"
    echo "[DOWNSTREAM] dataset=${dataset} task=${task} mode=${mode} seed=${seed}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[DRY_RUN] ${TORCHRUN_EXEC} --nproc_per_node=${NPROC_PER_NODE} --master_port=$((port + 100)) biosynergy/runs/downstream.py --config ${CONFIG} --dataset ${dataset} --task ${task} --mode ${mode} --seed ${seed} --gpu-id ${GPU_IDS} --ddp"
    else
      "${TORCHRUN_EXEC}" --nproc_per_node="${NPROC_PER_NODE}" --master_addr=127.0.0.1 --master_port="$((port + 100))" \
        biosynergy/runs/downstream.py --config "${CONFIG}" --dataset "${dataset}" --task "${task}" --mode "${mode}" --seed "${seed}" --gpu-id "${GPU_IDS}" --ddp --nccl-timeout "${NCCL_TIMEOUT}"
    fi
  done
done
