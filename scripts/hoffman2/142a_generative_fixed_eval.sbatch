#!/usr/bin/env bash
#SBATCH --job-name=ylm_142a_fixed_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x_%A_%a.out

# Issue #142a: Re-evaluate existing Qwen2.5-0.5B xattnA and optC_sup checkpoints on frozen eval_ids.json.
source "${REPO:-$HOME/YLM}/scripts/hoffman2/common.sh"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$TASK_ID" -lt 3 ]; then
  ARM="xattnA_4800"
  SUMMARY_PATH="results/generative_qwen05b_v0/summary.json"
  SEED="$TASK_ID"
else
  ARM="optC_sup_12k"
  SUMMARY_PATH="results/generative_qwen05b_optC_sup/summary.json"
  SEED="$((TASK_ID - 3))"
fi

OUT_DIR="results/generative_fixed_eval/${ARM}/s${SEED}"
PROF_DIR="$OUT_DIR/profile"

require_cuda
job_meta "$PROF_DIR"
start_gpu_monitor "$PROF_DIR"

read -r CKPT_DIR EXPECTED_SHA < <("$PYTHON" - "$SUMMARY_PATH" "$SEED" <<'PY'
import json, pathlib, sys
summary = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
seed = int(sys.argv[2])
runs = summary.get("runs") or summary.get("per_seed") or []
entry = None
if isinstance(runs, list):
    for r in runs:
        if int(r.get("seed", -1)) == seed:
            entry = r
            break
elif isinstance(runs, dict):
    entry = runs.get(str(seed)) or runs.get(f"s{seed}")
if not entry or not entry.get("checkpoint"):
    raise SystemExit(f"Could not find checkpoint for seed {seed} in {sys.argv[1]}")
print(entry["checkpoint"], entry.get("checkpoint_sha256", ""))
PY
)

if [ ! -f "$CKPT_DIR/model.pt" ] || [ ! -f "$CKPT_DIR/config.json" ]; then
  echo "ERROR: Missing checkpoint files in $CKPT_DIR (scratch may have been purged)." >&2
  exit 1
fi
if [ -n "$EXPECTED_SHA" ]; then
  ACTUAL_SHA="$(sha256sum "$CKPT_DIR/model.pt" | awk '{print $1}')"
  if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "ERROR: SHA-256 mismatch for $CKPT_DIR/model.pt: expected $EXPECTED_SHA, got $ACTUAL_SHA" >&2
    exit 1
  fi
fi

"$PYTHON" scripts/65_train_generative_ylm.py \
  --labels data/qm9_xtb.pkl \
  --questions data/tensorqa_v0.json \
  --eval-only \
  --ckpt-path "$CKPT_DIR" \
  --eval-ids-path checkpoints/generative_v0/eval_ids.json \
  --device cuda \
  --out-dir "$OUT_DIR"
