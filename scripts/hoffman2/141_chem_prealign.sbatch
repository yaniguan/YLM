#!/usr/bin/env bash
#SBATCH --job-name=ylm_141_chem_prealign
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

# Issue #141: ChemSemanticQA contrastive pre-alignment including disjoint_strict and role-overlap audits.
source "${REPO:-$HOME/YLM}/scripts/hoffman2/common.sh"

TEXT_ENCODER="${TEXT_ENCODER:-matscibert}"
OUT_ROOT="results/chem_prealign/${TEXT_ENCODER}"
PROF_DIR="$OUT_ROOT/profile"

require_cuda
job_meta "$PROF_DIR"
start_gpu_monitor "$PROF_DIR"
gpu_baseline "$PROF_DIR"

"$PYTHON" scripts/73_chem_prealign.py \
  --labels data/qm9_xtb.pkl \
  --v0-ckpt checkpoints/v0/ylm_matscibert_s0.pt \
  --text-encoder "$TEXT_ENCODER" \
  --arms none disjoint disjoint_strict task_roles \
  --data-seeds 0 1 2 \
  --seeds 0 1 2 \
  --prealign-epochs 10 \
  --epochs 28 \
  --eval-rotations 32 \
  --device cuda \
  --out "$OUT_ROOT/results.json" \
  --md-out "$OUT_ROOT/README.md" \
  --profile-dir on \
  --profile-trace-steps 20
