# lab/ — protocol brain evaluation, distillation & profiling

Implements the protocol-brain evaluation, molecule/physics prompt wiring, `SFT -> DPO -> GRPO` distillation, 4-bit edge quantization, and single-GPU saturation profiling described in [docs/lab_scale_plan.md](../docs/lab_scale_plan.md) and [docs/single_gpu_saturation.md](../docs/single_gpu_saturation.md).

| file | what it does |
|---|---|
| `protocol_qa.py` | Score JSONL predictions (MCQ, exact match, step order). Build prompts with molecule + WignerFlow `[physics]` lines. |
| `molecule_context.py` | Read `ouroboros.molecule_context/v1` JSONL (or raw `predictions.csv`) into a molecule block for the prompt (`status=ok` only). |
| `distill.py` | Validate a distillation config and print the plan (`--dry-run`). Enforces `SFT -> DPO -> GRPO` and SPDX commercial license gates. |
| `hf_runner.py` | Batched HuggingFace causal LM generation + `labbench-posttrain` (`labeval/`, `bioenvs/`) <-> `lab/protocol_qa.py` JSONL bridge. |
| `run_m1_baselines.py` | `M1` (`#64`): Evaluate open teachers (`Qwen3-8B`, `Qwen2.5-7B-Instruct`, `Qwen3-4B`) and `1-8B` students (`Qwen3-1.7B`, `Qwen2.5-1.5B-Instruct`, `Qwen3-0.6B`) on `LAB-Bench` & `BioProBench` `test`. |
| `run_m2_molecule_context.py` | `M2` (`#65`): Paired greedy evaluation WITH vs WITHOUT OCSR `molecule_context/v1` + WignerFlow `[physics]` (argon-only) context, with paired bootstrap 95% CIs and exact McNemar p-values. |
| `run_m3_distill.py` | `M3` (`#66`): Decontaminate `BioProBench` `train` (`check_overlap.py`), checker-filter teacher completions, and train `Qwen3-1.7B` through `SFT -> DPO -> GRPO` (with sequence packing + Liger kernels). |
| `run_m4_quantize.py` | `M4` (`#67`): Quantize the `M3` student to 4-bit `NF4` double-quant (`bitsandbytes`) and benchmark accuracy, latency, and peak VRAM under a `<= 24 GB` ceiling. |
| `profile_colocated_grpo.py` | `#69`: Colocated single-GPU GRPO step workload factory (`wake`, `rollout`, `rewards`, `fwd/bwd`, `optimizer`, `weight sync` NVTX ranges) for `scripts/profile_gpu.py`. |
| `profile_packing_liger.py` | `#70`: Before/after `scripts/profile_gpu.py` factories + 20-step BF16 loss-curve parity check for sequence packing + Liger fused kernels. |
| `configs/m1_baselines.json` | Committed `M1` teacher/student roster, seeds, and benchmark settings. |
| `configs/distill_protocol.json` | Research distillation config (`Qwen/Qwen3-8B` -> `Qwen/Qwen3-1.7B`, `SFT -> DPO -> GRPO -> 4-bit NF4`). |
| `configs/distill_commercial.json` | Commercial-clean distillation config using SPDX-allowlisted data. |
| `data/commercial_protocols_v1.jsonl` | Clean-room `CC0-1.0` protocol QA items checked against LabLean rules. |
| `results/` | Committed Hoffman2 GPU results JSONs and Markdown summaries for `M1` (`m1_baselines.md`), `M2` (`m2_paired_context.md`), `M3` (`m3_distill_report.md`), `M4` (`m4_edge_4bit.md`), `#69`, and `#70`. |
| `fixtures/` | Hand-written offline toy items for fast CPU unit tests. |

```bash
python -m lab.protocol_qa --items lab/fixtures/protocol_qa_tiny.jsonl --print-prompts
python -m lab.distill --dry-run
python -m pytest -q tests/test_lab_scaffold.py tests/test_m1_m4_pipeline_cpu.py tests/test_packing_liger_and_colocated_grpo.py
```

Benchmark loaders and RL environments: [labbench-posttrain](https://github.com/yaniguan/labbench-posttrain).
