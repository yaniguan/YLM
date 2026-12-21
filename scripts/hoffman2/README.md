# Hoffman2 GPU Re-run Scripts (Issues #140, #141, #142)

All scripts source `scripts/hoffman2/common.sh`, verify CUDA availability before starting, and save full profiling artifacts alongside run outputs:

- `profile/summary.json`: wall-clock throughput (`samples_per_second`, `tokens_per_second`), synchronized step-time breakdown (`data`, `forward`, `backward`, `optimizer`), peak CUDA allocated/reserved memory, and mean GPU/memory utilization.
- `profile/trace.json` & `profile/key_averages.txt`: bounded `torch.profiler` CPU+CUDA Chrome trace and operator summary.
- `profile/gpu_utilization.jsonl` & `profile/nvsmi.csv`: periodic `nvidia-smi` utilization, memory, and power telemetry.
- `profile/gpu_baseline.jsonl` & `profile/job_meta.json`: hardware baseline from `scripts/profile_gpu.py` and run provenance.

## Submission Commands

Pass your allocation's partition/account flags (e.g. `-p gpu -A <account>`) to `sbatch`:

```bash
# Issue #140: 2x2 matched pointer supervision on TensorQA-v0 (25 epochs, 3 seeds)
sbatch scripts/hoffman2/140_v0_matched_supervision.sbatch

# Issue #141: ChemSemanticQA contrastive pre-alignment with disjoint_strict
sbatch scripts/hoffman2/141_chem_prealign.sbatch

# Issue #142a: Re-evaluate existing Qwen2.5-0.5B checkpoints on frozen eval_ids.json
sbatch scripts/hoffman2/142a_generative_fixed_eval.sbatch

# Issue #142b + #142c: Data/step-matched 12k/7ep controls + automated budget/eval-ID validation
JOB_142B=$(sbatch --parsable scripts/hoffman2/142b_generative_matched_controls.sbatch)
sbatch --dependency=afterok:$JOB_142B scripts/hoffman2/142c_validate.sbatch
```

If submitting on a Hoffman2 UGE (`qsub`) queue instead of Slurm, keep the script body unchanged and replace the `#SBATCH` directives with the corresponding `#$ -l gpu,...` resource requests.
