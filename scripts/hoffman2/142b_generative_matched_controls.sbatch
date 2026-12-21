#!/usr/bin/env bash
#SBATCH --job-name=ylm_142b_matched_ctrl
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x_%A_%a.out

# Issue #142b: Data- and step-matched Qwen2.5-0.5B controls (12,000 train questions, 7 epochs, frozen eval_ids.json).
source "${REPO:-$HOME/YLM}/scripts/hoffman2/common.sh"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
ARM_IDX="$((TASK_ID / 3))"
SEED="$((TASK_ID % 3))"

case "$ARM_IDX" in
  0)
    ARM="xattnA"
    MODE="xattnA"
    CTP="fully_connected"
    ATTN_SUP="0.0"
    ;;
  1)
    ARM="xattnC_attn0"
    MODE="xattnC"
    CTP="channelwise"
    ATTN_SUP="0.0"
    ;;
  2)
    ARM="xattnC_attn0p5"
    MODE="xattnC"
    CTP="channelwise"
    ATTN_SUP="0.5"
    ;;
  *)
    echo "Unexpected ARM_IDX=$ARM_IDX" >&2
    exit 1
    ;;
esac

OUT_DIR="results/generative_matched_12k7ep/${ARM}/s${SEED}"
PROF_DIR="$OUT_DIR/profile"
CKPT_DIR="$SCRATCH_RUNS/qwen05b_${ARM}_12k7ep_s${SEED}"

require_cuda
job_meta "$PROF_DIR"
start_gpu_monitor "$PROF_DIR"
gpu_baseline "$PROF_DIR"

"$PYTHON" scripts/65_train_generative_ylm.py \
  --labels data/qm9_xtb.pkl \
  --questions data/tensorqa_v0.json \
  --v0-ckpt checkpoints/v0/ylm_matscibert_s0.pt \
  --lm hf:Qwen/Qwen2.5-0.5B \
  --mode "$MODE" \
  --c-tp-mode "$CTP" \
  --attn-sup "$ATTN_SUP" \
  --vec-loss-weight 2.5 \
  --freeze-lm-below 20 \
  --train-size 12000 \
  --val-size 200 \
  --test-size 200 \
  --epochs 7 \
  --batch-size 32 \
  --lr 2e-3 \
  --seed "$SEED" \
  --bf16 \
  --device cuda \
  --eval-ids-path checkpoints/generative_v0/eval_ids.json \
  --scratch-ckpt-dir "$CKPT_DIR" \
  --out-dir "$OUT_DIR" \
  --profile-dir on \
  --profile-trace-steps 20
