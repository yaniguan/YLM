#!/usr/bin/env bash
#SBATCH --job-name=ylm_140_matched_sup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out

# Issue #140: Fair 2x2 matched pointer supervision runs on TensorQA-v0 (3 arms x 3 seeds, 25 epochs).
source "${REPO:-$HOME/YLM}/scripts/hoffman2/common.sh"

ARMS=(
  equillm_minilm_attn0p1
  equillm_matscibert_attn0p1
  ylm_optC_cw_minilm
)
SEEDS=(0 1 2)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
ARM="${ARMS[$((TASK_ID / 3))]}"
SEED="${SEEDS[$((TASK_ID % 3))]}"
OUT_DIR="${OUT_DIR:-results/v0_equivariant_comparison}"
PROF_DIR="$OUT_DIR/${ARM}_s${SEED}/profile"

require_cuda
job_meta "$PROF_DIR"
start_gpu_monitor "$PROF_DIR"
gpu_baseline "$PROF_DIR"

"$PYTHON" scripts/68_v0_equivariant_comparison.py \
  --arms "$ARM" \
  --seeds "$SEED" \
  --epochs 25 \
  --eval-rotations 32 \
  --device cuda \
  --out-dir "$OUT_DIR" \
  --profile-dir on \
  --profile-trace-steps 20

"$PYTHON" - "$OUT_DIR" <<'PY'
import json, pathlib, sys
sys.path.insert(0, ".")
import importlib.util
spec = importlib.util.spec_from_file_location("s68", "scripts/68_v0_equivariant_comparison.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
summary = mod.summarize_directory(pathlib.Path(sys.argv[1]))
print("Matched pairs:", json.dumps(summary["matched_pairs"], indent=2))
if summary["unmatched_pairs"]:
    print("UNMATCHED PAIRS:", json.dumps(summary["unmatched_pairs"], indent=2), file=sys.stderr)
    sys.exit(1)
PY
