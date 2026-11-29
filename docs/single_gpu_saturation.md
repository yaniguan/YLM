# Single-GPU saturation (one H200 or B200)

Status: measured on single GPUs (`NVIDIA L40S` 48 GB on UCLA Hoffman2 `g19` and `NVIDIA A100-SXM4-40GB` on `g15`, `2026-11-28`–`2026-11-29`) for colocated GRPO (`#69`), sequence packing + Liger fused kernels (`#70`), and the 6-arm × 3-seed all-protocols padding vs protocol-boundary sequence packing training study ([`lab/results/protocol_packing_vs_padding.md`](../lab/results/protocol_packing_vs_padding.md)). H200/B200 columns remain design targets.

Related: [lab_scale_plan.md](lab_scale_plan.md) (what we train), [lab_cost_setup.md](lab_cost_setup.md) (what it costs).

## Goal

Keep ONE big GPU busy all the time during post-training (SFT -> DPO -> GRPO) and science workloads. An idle rented GPU is wasted money.

| GPU | memory | HBM BW | BF16 dense | FP8 dense | FP4 dense | TDP | source |
|---|---|---|---|---|---|---|---|
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | 989-990 TFLOPS | 1,979 TFLOPS | n/a (no FP4 tensor cores on Hopper) | up to 700 W | nvidia.com/en-us/data-center/h200, lenovopress.lenovo.com/lp1944 |
| B200 (HGX, SXM6) | 180 GB HBM3e usable | 7.7 TB/s | 2,250 TFLOPS | 4,500 TFLOPS | 9,000 TFLOPS | up to 1,000 W | NVIDIA Blackwell datasheet, lenovopress.lenovo.com/lp2226 |

- Dense = no sparsity. NVIDIA often lists sparse numbers; dense is half.
- B200: early marketing cites 192 GB physical. HGX B200 exposes 180 GB. We size for 180 GB.
- Rent (Nov 2026, estimates): H200 $3.59/hr (RunPod Community), $5.29 (RunPod Secure); B200 $5.98 (RunPod Community), $7.69-7.99 (Lambda / RunPod Secure). Sources: runpod.io/pricing, joulemath.com/gpu, gpuwerk.com/blog/h100-h200-b200-rental-prices.

## 1. Software and science architecture

Idea: put every stage on the same GPU and keep it in a loop, so the GPU never waits for another machine.

**GRPO, colocated mode**
- Rollouts run in an inference engine (vLLM or SGLang) on the same GPU as the trainer.
- No second model copy kept live: the engine sleeps (frees weights + KV cache) while the trainer runs, then wakes.
- After each optimizer step, sync new weights into the engine (in-GPU copy, no disk).
- With LoRA, the reference model is the base with the adapter turned off (no extra copy).
- Then train on the same GPU. Recipe stays SFT -> DPO -> GRPO.
- GRPO code and protocol envs: [labbench-posttrain](https://github.com/yaniguan/labbench-posttrain) (`posttrain/grpo.py`, `posttrain/rewards.py`, `bioenvs/`). Reuse, do not copy.

**Science calls as batched rewards / verifiers (same loop)**

| reward / verifier | runs on | batching rule |
|---|---|---|
| [WignerFlow](https://github.com/yaniguan/WignerFlow) surrogate rollouts (argon only today) | GPU | many short rollouts in one batch per GRPO group |
| [ouroboros-ocsr](https://github.com/yaniguan/ouroboros-ocsr) inference (image -> SMILES) | GPU | one batched call for all images in the step |
| RDKit checks (valid SMILES, stereo, formula) | CPU worker pool | run on finished rollout chunks while GPU decodes |
| labbench-posttrain protocol rewards (QA, ordering, error fix) | CPU | same as RDKit |

**Feeding the GPU**
- Sequence packing: pack short samples into full-length rows; no padding waste.
- Largest micro-batch that fits; then grad accumulation to reach the global batch.
- Async data loading: `pin_memory=True`, `num_workers > 0`, prefetch the next batch.
- Tokenize and pack on CPU ahead of time, not inside the step.

**One GRPO step (ASCII timeline, time ->)**

```
GPU main  |wake+sync W|== rollout decode (CUDA graphs) ==|== sci rewards: WF + OCSR ==|sleep|== policy fwd/bwd (packed) ==|opt|
CPU pool  |           |   [RDKit + protocol checks on finished chunks ......]          |     [tokenize + pack batch k+1 ......]
H2D side  |           |                                                                |     [copy batch k+1, non_blocking ]
```

- Overlap 1: CPU rewards start on finished rollout chunks; the GPU keeps decoding.
- Overlap 2: next batch is packed and copied on a side stream during fwd/bwd.
- Gaps to kill: wake/sleep, weight sync, waiting for the slowest rollout (cap length; chunk the group).

## Memory sizing (rough estimates, not measured)

Rules of thumb (bytes per parameter, before activations):

| method | what is stored | bytes / param |
|---|---|---|
| Full FT, AdamW, mixed precision | BF16 weights 2 + BF16 grads 2 + FP32 master 4 + 2 Adam states 8 | ~16 |
| LoRA | frozen BF16 weights 2 + small adapter (~1% params x 16) | ~2.2 |
| QLoRA (4-bit base) | 4-bit weights 0.5-0.6 + small adapter | ~0.7 |

Reserve: we keep ~40 GB free for activations (training phase) or rollout KV cache (rollout phase). With sleep mode, the two phases do not hold memory at the same time. 40 GB is an assumption.

| method | 141 GB (H200) | 180 GB (B200) |
|---|---|---|
| Full FT | (141 - 40) / 16 = ~6B | (180 - 40) / 16 = ~8-9B |
| LoRA | (141 - 40) / 2.2 = ~45B | (180 - 40) / 2.2 = ~63B |
| QLoRA | (141 - 40) / 0.7 = ~140B | (180 - 40) / 0.7 = ~200B |

- These are upper bounds. Long context, big micro-batch or big groups need more reserve.
- Bigger models need activation checkpointing to fit the 40 GB reserve.
- LoRA/QLoRA + GRPO: the rollout engine still needs the base weights at inference precision when awake.
- QLoRA rollouts are slow; use QLoRA mainly for SFT/DPO of big models.
- Our planned 1-8B student (see [lab_scale_plan.md](lab_scale_plan.md)) fits full FT on one B200; on one H200 the top of that range likely needs LoRA or more checkpointing.
- Check real peaks with `scripts/profile_gpu.py` before planning a run.

## 2. GPU hardware optimization

**Precision**
- BF16 is the default for training and rollouts.
- FP8 via Transformer Engine on Hopper and Blackwell (training matmuls; check loss curves vs BF16).
- FP4 (NVFP4) on Blackwell only. Use it for inference/rollouts first, training later if at all.
- Report MFU against the peak of the precision you actually run.

**Kernels**
- FlashAttention-3 on Hopper; use the Blackwell FlashAttention build where supported.
- Liger kernel: fused RMSNorm, RoPE, SwiGLU, fused linear cross-entropy (no full logits tensor in memory).
- CUDA graphs for decode and other small fixed-shape steps (cuts launch overhead).
- Activation checkpointing: saves memory, costs about one extra forward pass. Turn on only if it buys a bigger batch.

**Data movement**
- Pinned host memory + `non_blocking=True` copies.
- Copies on a separate CUDA stream so H2D overlaps compute.
- Keep data on the GPU between stages (rollout -> reward -> train); avoid `.cpu()` in the loop.

**Equivariant GNN / flow parts (YLM irreps attention, WignerFlow)**
- Fused tensor-product kernels instead of many small e3nn ops.
- Bigger graph batches: pack many small molecules per batch; pad-free scatter by graph index.
- Precompute spherical harmonics and Clebsch-Gordan coefficients when geometry is fixed (YLM computes SH each forward in [src/encoder.py](../src/encoder.py)).
- Keep e3nn paths in FP32 where accuracy needs it (equivariance error, forces); BF16 elsewhere.

**Measure, do not guess**
- NVTX ranges around stages (rollout, reward, fwd/bwd, opt, sync).
- Nsight Systems (`nsys`) for the timeline and idle gaps.
- Nsight Compute (`ncu`) for single hot kernels.
- `torch.profiler` for op-level tables (this repo already parses them: [scripts/analyze_profiling.py](../scripts/analyze_profiling.py)).
- MFU (dense transformer training) = 6 x N_params x tokens/s / peak dense FLOPS.
- HBM bandwidth utilization = bytes moved / s / peak HBM BW. Decode is usually bandwidth-bound, so watch this, not MFU.
- NVML "GPU util" only says a kernel was running. 100% util can still be low MFU. Track both.

## 3. Target vs measured metrics

Measured on UCLA Hoffman2 node `g19` (`1x NVIDIA L40S`, `47.67 GB` GDDR6, `0.864 TB/s` peak memory bandwidth, `362.05 TFLOPS` dense BF16 Tensor Core peak, `PyTorch 2.11.0+cu128`, `2026-11-28`, base git hash `63ecd71`) using `scripts/profile_gpu.py --workload lab.profile_colocated_grpo:make_workload --nvtx --peak-tflops 362.05` on `Qwen/Qwen3-1.7B` (`LoRA r=16`, Liger `RMSNorm`/`RoPE`/`SwiGLU`, `4` prompts x `group_size=4` = `16` rollouts/step, `max_new_tokens=64`, live `labbench-posttrain/bioenvs` `PQA+ORD` checkers; summary in [`lab/results/m4_69_colocated_grpo_profile.json`](../lab/results/m4_69_colocated_grpo_profile.json)):

| metric | how measured | TARGET (H200 / B200) | Measured (`NVIDIA L40S` 48 GB, `Qwen3-1.7B` colocated GRPO, `2026-11-28`, `63ecd71`) |
|---|---|---|---|
| GPU util (NVML), steady state | `profile_gpu.py` / `nvidia-smi dmon` | > 90% | **100.0% mean / 100% max** (`81.6%` NVML mem controller util) |
| MFU, LLM training (BF16) | 6·N·tokens/s / dense BF16 peak TFLOPS | 35-50% | **4.69% end-to-end step** (`16.97 / 362.05 TFLOPS`; `11.20%` on packed `DPO`, `8.83%` on packed `GRPO` train-only; end-to-end step is `68.4%` HF decode) |
| MFU, equivariant GNN / flow | same idea, FLOPs counted per model | TBD after first profile | tracked separately in `scripts/66_scaling_benchmark.py` / `WignerFlow` |
| Peak memory | `torch.cuda.max_memory_allocated` / HBM | 80-90% of HBM | **32.92 GB / 47.67 GB (69.1%)** (`sleep()` frees KV reservation before `fwd/bwd`) |
| HBM BW util, rollout decode | bytes moved / s / peak HBM BW | > 60% | **9.05%** (`0.078 / 0.864 TB/s` under eager HF `model.generate` at `batch=16`; motivates vLLM/SGLang CUDA graphs) |
| Rollout tokens/s | engine logs | TBD baseline; then >= 2x the untuned baseline | **359.9 decode tok/s** (`976.6` total step tok/s across `4.161 s/step`) |
| Idle / host gaps between stages | gap time / step time (`CUDA Event` / `nsys`) | < 5% | **0.03%** (`1.11 ms` unattributed host gap out of `4,161.25 ms`; `nsys` CUPTI counter attach returned `rc=1` on unprivileged Slurm node) |
| Wake + weight sync per GRPO step | NVTX range (`wake` + `weight sync`) | < 10% of step time | **0.24%** (`4.28 ms` wake + `5.58 ms` in-GPU `69.7 MB` LoRA sync = `9.87 ms / 4,161.25 ms`) |

### NVTX per-stage breakdown (`#69`, `Qwen/Qwen3-1.7B` colocated GRPO on `NVIDIA L40S`)

| NVTX stage | Mean CUDA time (ms) | Share of GRPO step | Notes |
|---|---:|---:|---|
| `wake` | 4.28 | 0.10% | Allocate contiguous paged/batched rollout KV workspace & switch policy to `eval()` |
| `rollout` | 2,845.46 | 68.40% | Left-padded `16`-sequence (`4x4`) KV-cached rollout generation (`359.9` decode tok/s; dominant bottleneck) |
| `rewards` | 0.75 | 0.02% | Live `labbench-posttrain` `bioenvs` (`PQA` + `ORD`) scoring + `sleep()` KV-cache release |
| `fwd/bwd` | 1,297.24 | 31.19% | Sequence-packed + Liger-fused policy forward, LoRA-toggled reference KL (`k3`), clipped GRPO backward |
| `optimizer` | 6.07 | 0.15% | Gradient norm clip + `AdamW.step()` |
| `weight sync` | 5.58 | 0.13% | Non-blocking in-GPU LoRA delta `copy_` (`69.73 MB`, zero disk I/O) |

### Sequence packing + Liger fused kernels before/after (`#70`, `Qwen/Qwen3-0.6B` BF16 on `NVIDIA L40S`)

Implemented in [`src/tasks/packing.py`](../src/tasks/packing.py) (first-fit-decreasing concatenation, per-segment reset `position_ids`, 4D block-diagonal causal mask with zero cross-sample leakage verified in `tests/test_packing_liger_and_colocated_grpo.py`) and [`src/tasks/liger_kernels.py`](../src/tasks/liger_kernels.py) (`RMSNorm`, `RoPE`, `SwiGLU`, and `LigerFusedLinearCrossEntropyLoss`, with clean pure-PyTorch CPU fallback). Over a 20-step BF16 training check from identical initial weights ([`lab/results/m4_70_packing_liger_profile.json`](../lab/results/m4_70_packing_liger_profile.json)), packing cuts allocated tokens by **49.8%** (`3,896 -> 1,956` for `1,217` active tokens) and the fused + packed loss trajectory matches unfused BF16 to **`0.00080` mean `|Δloss|`** (`0.00129` at step 0; `4.0719 -> 6.57e-5` unfused vs `4.0706 -> 6.40e-5` packed+Liger):

| Stage (`Qwen/Qwen3-0.6B`, full-param BF16, `L40S`) | Unpacked + unfused `tokens/s` | Packed + Liger `tokens/s` | Throughput speedup | Unpacked peak VRAM | Packed + Liger peak VRAM | VRAM saved |
|---|---:|---:|---:|---:|---:|---:|
| `SFT` (`n=8`, `max_len=512`, fused linear CE) | 4,891.8 | 3,530.6 | 0.72x (chunked CE) | 19.11 GB | **6.76 GB** | **-12.34 GB (-64.6%)** |
| `DPO` (`4` pairs = `8` seqs, `max_len=512`) | 5,140.2 | **8,501.5** | **1.65x** | 20.30 GB | **10.75 GB** | **-9.55 GB (-47.0%)** |
| `GRPO` (`8` rollouts, policy + ref scoring) | 3,928.4 | **6,706.0** | **1.71x** | 25.03 GB | **9.98 GB** | **-15.05 GB (-60.1%)** |

Note on `SFT`: at constant small micro-batch (`8` samples), `LigerFusedLinearCrossEntropyLoss` recomputes `lm_head` projections in chunks during backward (`0.72x` single-batch step speed) so the `151,936`-vocab FP32 logits tensor is never materialized — cutting peak VRAM by **64.6%** (`19.11 -> 6.76 GB`) and enabling `2x` larger micro-batches (`n=16, max_len=1024`) where unpacked `SFT` fails with `CUDA out of memory` (`> 44.4 GiB`) on `L40S`.

### All-protocols 6-arm naive padding vs sequence packing 3-seed GPU study (`lab/protocol_packing_study.py`)

While `#70` above profiled 20 steps on 5 synthetic prompts, [`lab/protocol_packing_study.py`](../lab/protocol_packing_study.py) runs a **90-run (`5` experiment blocks × `6` arms × `3` seeds `[0, 1, 2]`)** training performance comparison on UCLA Hoffman2 (`PyTorch 2.11.0+cu128`, `BF16` + LoRA `r=16`, `max_seq_len=1024`, `pack_seq_len=2048`) across all four YLM protocol suites (`seq_arm` 5 DNA/RNA families, `wetlab_protocols` = `commercial_protocols_v1` + decontaminated `BioProBench` `PQA/ORD/ERR` + strictly `eval_only` zero-shot `LAB-Bench`, `protocol_factors` `calisol` + `items_own`, and the `1,066`-item `pooled_all_protocols` multi-task curriculum; full JSON + Markdown report in [`lab/results/protocol_packing_vs_padding.json`](../lab/results/protocol_packing_vs_padding.json) and [`lab/results/protocol_packing_vs_padding.md`](../lab/results/protocol_packing_vs_padding.md)).

#### Pooled All-YLM-Protocols (`n_train=1,066`, `89..1,024` tok, `NVIDIA L40S`, 3 seeds `mean +- std`)

| Model / Arm (`NVIDIA L40S` 48 GB) | Pad waste | Real `tok/s` | Peak VRAM | Useful MFU | Iso-Epoch `seq_arm` / `BioPro ORD` $\tau$ / `CALiSol` / `LAB-Bench` | Iso-Wall Epochs | Iso-Wall `seq_arm` / `BioPro PQA` / `ORD` $\tau$ / `LAB-Bench` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3-0.6B`** `naive_global_pad` | 71.5% | 3,361 +- 7 | 37.55 GB | 3.32% | 58.9% / 0.409 / 55.9% / 26.0% | 1.22 +- 0.03 | 55.6% / 43.0% / 0.347 / 23.8% |
| **`Qwen3-0.6B`** `naive_dynamic_pad` | 46.7% | 7,622 +- 38 | 37.55 GB | 7.53% | 58.3% / 0.406 / 54.2% / 25.2% | 2.79 +- 0.05 | 58.9% / 46.0% / 0.386 / 25.1% |
| **`Qwen3-0.6B`** `length_bucketed_pad` | 1.0% | 14,246 +- 11 | 37.53 GB | 14.07% | 60.0% / 0.389 / 53.7% / 25.9% | 5.20 +- 0.16 | 61.1% / 46.3% / 0.378 / 26.2% |
| **`Qwen3-0.6B`** `naive_concat_unmasked` | 3.8% | 11,417 +- 57 | 19.67 GB | 11.28% | 58.9% (`0.061` NLL) / 0.379 / 53.2% / 27.0% | 4.18 +- 0.14 | 63.9% / 44.0% / 0.390 / 25.2% |
| **`Qwen3-0.6B`** `protocol_pack_tok_norm` | **0.7%** | **10,150 +- 46** | **12.33 GB** | **10.03%** | **60.6%** / 0.397 / 55.1% / 25.8% | 3.70 +- 0.10 | 59.4% / **48.3%** / **0.399** / **26.6%** |
| **`Qwen3-0.6B`** `protocol_pack_seq_norm` | **0.7%** | 8,244 +- 253 | **12.33 GB** | 8.14% | **60.6%** / 0.370 / **56.7%** / 24.2% | 3.00 +- 0.00 | 60.6% / 45.3% / 0.370 / 24.2% |
| **`Qwen3-1.7B`** `naive_global_pad` (`mb=4`) | 71.5% | 2,299 +- 9 | 33.87 GB | 6.56% | 52.8% / 0.522 / 54.3% / 25.7% | 0.83 +- 0.03 | 51.1% / 38.0% / 0.437 / 23.7% |
| **`Qwen3-1.7B`** `naive_dynamic_pad` (`mb=4`) | 35.2% | 5,735 +- 44 | 30.22 GB | 16.35% | 53.9% / 0.490 / 54.7% / 26.0% | 2.05 +- 0.07 | 57.8% / 44.0% / 0.505 / 25.3% |
| **`Qwen3-1.7B`** `length_bucketed_pad` (`mb=4`) | 0.4% | 8,096 +- 43 | 28.39 GB | 23.08% | 58.3% / 0.520 / 52.2% / 29.8% | 2.91 +- 0.10 | 58.3% / 48.0% / 0.531 / 28.7% |
| **`Qwen3-1.7B`** `naive_concat_unmasked` | 3.7% | 7,017 +- 49 | 28.56 GB | 20.01% | **47.2%** (`0.072` NLL) / 0.514 / 53.8% / 26.7% | 2.50 +- 0.07 | 51.1% / 42.3% / 0.535 / 27.5% |
| **`Qwen3-1.7B`** `protocol_pack_tok_norm` | **0.7%** | **6,498 +- 33** | **21.36 GB** | **18.53%** | 55.6% / **0.535** / **54.7%** / 26.2% | 2.33 +- 0.08 | 57.8% / 44.3% / **0.541** / 25.9% |
| **`Qwen3-1.7B`** `protocol_pack_seq_norm` | **0.7%** | 5,599 +- 202 | **21.36 GB** | 15.97% | **56.1%** / 0.531 / 54.6% / **27.6%** | 2.00 +- 0.00 | 56.1% / 42.0% / 0.531 / **27.6%** |

What the 90-run study establishes:
1. **Throughput, MFU, and VRAM**: OBFD whole-protocol packing (`pack_seq_len=2048`) + Liger fused kernels cuts padding waste from `65.4%–83.6%` (`naive_global_pad`) to **`0.0%–1.7%`**, raises real non-pad `tok/s` by **`2.45x–3.02x`** (`3,361 -> 10,150 tok/s` on `0.6B`; `2,299 -> 6,498 tok/s` and `6.56% -> 18.53%` useful MFU on `1.7B`), and cuts peak VRAM by **`67.2%` on `0.6B` (`37.55 -> 12.33 GB`)** and **`36.9%` on `1.7B` (`33.87 -> 21.36 GB`, fitting a `24 GB` GPU)** — whereas `length_bucketed_pad` still requires `37.53 GB` (`0.6B`, `mb=8`) / `28.39 GB` (`1.7B`, `mb=4`) because unfused `151,936`-vocab FP32 logits spike HBM on long buckets.
2. **Iso-Wall-Clock GPU Time advantage**: Given identical GPU seconds (`113 s` on `0.6B`, `111 s` on `1.7B`), `naive_global_pad` finishes only `1.22` (`0.6B`) / `0.83` (`1.7B`) epochs, trailing `protocol_pack_tok_norm` by **`-5.3 pp`–`-6.3 pp` on `BioProBench PQA`** and **`-0.052`–`-0.104` on `ORD` Kendall $\tau$** (`0.437 -> 0.541` on `1.7B`).
3. **Cross-protocol leakage (`naive_concat_unmasked`)**: Concatenating protocols into `2048`-token rows without 4D block-diagonal masks or `position_ids` resets causes severe cross-protocol leakage — dropping `Qwen3-1.7B` `seq_arm` accuracy by **`-8.9 pp`** (`56.1% -> 47.2%`, `pam` `77.8% -> 52.8%`), `BioProBench PQA` to `41.7%`, and `wetlab_protocols` `Commercial` `order` Kendall $\tau$ to `0.056` (vs `0.222–0.500` with boundary masks).
4. **Token-mean vs per-protocol equal-weight CE (`protocol_pack_tok_norm` vs `protocol_pack_seq_norm`)**: Equal-weight per-protocol reduction (`protocol_pack_seq_norm`) prevents long `ERR` repairs (`78` target tokens) from drowning `12`-token binary/MCQ completions — achieving the highest Iso-Epoch `CALiSol` accuracy (`56.7%` pooled, `57.1%` on `protocol_factors`), `Commercial` `order` Kendall $\tau$ (`0.500` on `0.6B`), `wetlab_protocols` `Commercial` accuracy (`38.9%`) and `BioProBench PQA` (`46.0%`), and higher `1.7B` `seq_arm` (`56.1%`) & zero-shot `LAB-Bench` (`27.6%` vs `26.2%`), while `protocol_pack_tok_norm` preserves stronger token-dense `ERR` step repair (`0.045–0.059` vs `0.000`) and `14–19%` higher `tok/s` (because `LigerFusedLinearCrossEntropyLoss(reduction='mean')` computes gradients in-forward without `reduction='none'` backward chunk recomputation).

## How to measure

```bash
# CI / laptop: plan only, or a tiny real run on CPU (MFU and NVML are null on CPU)
python scripts/profile_gpu.py --dry-run
python scripts/profile_gpu.py --device cpu --steps 3 --tokens 256 --d-model 128

# On the rented GPU: built-in toy step, BF16 peak, JSONL out (runs/ is git-ignored)
python scripts/profile_gpu.py --steps 50 --nvtx --out runs/profile_toy.jsonl

# Your own workload: factory(torch, device, dtype) -> {step, items_per_step, flops_per_step?, bytes_per_step?}
python scripts/profile_gpu.py --workload mypkg.grpo_step:make --precision fp8 --out runs/grpo.jsonl

# Timeline with NVTX ranges
nsys profile -t cuda,nvtx -o runs/grpo_step python scripts/profile_gpu.py --nvtx --steps 10
```

- Logs per step: seconds, items/s, achieved TFLOPS, MFU, HBM BW util, peak memory, NVML GPU/memory util.
- Peak table: H200 and B200 only (from the spec table above). Other GPUs: `--peak-tflops`.
- `pip install nvidia-ml-py` for NVML fields; otherwise the log says "nvml unavailable".
- Do not commit profile outputs.
- Tests: `python -m pytest -q tests/test_profile_gpu.py`.
