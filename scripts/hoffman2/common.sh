#!/usr/bin/env bash
# Shared Hoffman2 GPU job utilities for YLM fair re-runs and profiling.
set -euo pipefail

REPO="${REPO:-$HOME/YLM}"
YLM_ENV="${YLM_ENV:-ylm}"
SCRATCH_RUNS="${SCRATCH_RUNS:-/u/scratch/y/$USER/autolab_gpu/ylm_runs}"

mkdir -p "$REPO/logs" "$SCRATCH_RUNS"
cd "$REPO"

# Activate conda/mamba environment if available on Hoffman2.
if command -v module >/dev/null 2>&1; then
  module load cuda 2>/dev/null || true
  module load anaconda3 2>/dev/null || module load mamba 2>/dev/null || true
fi
if [ -n "${CONDA_PREFIX:-}" ] || command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate "$YLM_ENV" 2>/dev/null || true
fi

PYTHON="${PYTHON:-python}"

require_cuda() {
  "$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU required'; print('CUDA:', torch.cuda.get_device_name(0))"
}

NVSMI_PID=""
stop_gpu_monitor() {
  if [ -n "${NVSMI_PID:-}" ] && kill -0 "$NVSMI_PID" 2>/dev/null; then
    kill "$NVSMI_PID" 2>/dev/null || true
    wait "$NVSMI_PID" 2>/dev/null || true
  fi
}

start_gpu_monitor() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
      --format=csv -l 5 > "$out_dir/nvsmi.csv" 2>&1 &
    NVSMI_PID=$!
    trap stop_gpu_monitor EXIT
  fi
}

gpu_baseline() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  local peak_flag=()
  if [ -n "${PEAK_TFLOPS:-}" ]; then
    peak_flag=(--peak-tflops "$PEAK_TFLOPS")
  fi
  "$PYTHON" scripts/profile_gpu.py --steps 20 "${peak_flag[@]}" --out "$out_dir/gpu_baseline.jsonl" || true
}

job_meta() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  "$PYTHON" - "$out_dir/job_meta.json" <<'PY'
import json, os, socket, subprocess, sys, time
out_path = sys.argv[1]
def _run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None
meta = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": socket.gethostname(),
    "git_commit": _run(["git", "rev-parse", "HEAD"]),
    "gpu_list": _run(["nvidia-smi", "-L"]),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
PY
}
