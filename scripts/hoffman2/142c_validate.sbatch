#!/usr/bin/env bash
#SBATCH --job-name=ylm_142c_validate
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out

# Issue #142c: Validate matched training budget, seed parity, and frozen eval_ids_sha256 across all 142b arms.
source "${REPO:-$HOME/YLM}/scripts/hoffman2/common.sh"

"$PYTHON" scripts/65_train_generative_ylm.py \
  --validate-comparison \
  "xattnA=results/generative_matched_12k7ep/xattnA/s*/results.json" \
  "xattnC_attn0=results/generative_matched_12k7ep/xattnC_attn0/s*/results.json" \
  "xattnC_attn0p5=results/generative_matched_12k7ep/xattnC_attn0p5/s*/results.json"
