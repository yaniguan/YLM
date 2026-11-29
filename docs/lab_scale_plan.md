# YLM lab-scale plan

Status: **M1–M4 executed on UCLA Hoffman2 GPUs (`2026-11-28`, base commit `63ecd71`)**; all committed metrics and per-run artifacts live under [`lab/results/`](../lab/results/). Commercial-safe replacement dataset (`#5` in Next steps) remains future work.

## Role in the lab agent

YLM is the "brain". It reads a protocol, knows which molecules each step touches, and answers: is this step right, why did it fail, what should come next. It works with two other parts: [ouroboros-ocsr](https://github.com/yaniguan/ouroboros-ocsr) (the "eyes": images to SMILES) and [WignerFlow](https://github.com/yaniguan/WignerFlow) (the "physics sense": a fast MD surrogate). The eval harness and RL environments come from [labbench-posttrain](https://github.com/yaniguan/labbench-posttrain). The big model is distilled into a small one that runs next to the robot.

Analogy: today's lab robot is an athlete who only drills dunks; YLM adds the physics and nutrition science so new plays can emerge.

How the parts connect (one prompt per protocol step):

| from | what | to | code |
|---|---|---|---|
| ouroboros-ocsr | context JSONL (`ouroboros.molecule_context/v1`); only `status=ok` rows | molecule block | [lab/molecule_context.py](../lab/molecule_context.py) `read_context_jsonl` |
| WignerFlow | `[physics]` lines from a JSON query (argon only today; else "unsupported") | physics block | [lab/protocol_qa.py](../lab/protocol_qa.py) `build_prompt(..., physics_lines)` |
| YLM | answer, step fix, or new plan | robot / human | TBD |

New plans: GRPO rewards any plan that passes the checkers, not only plans that copy a human one. Whether this finds useful new plans is untested.

## What exists today

| fact | file |
|---|---|
| Text attends to rotation-equivariant 3D features (Irreps-to-Text, Options A/B/C) | [src/irreps_to_text.py](../src/irreps_to_text.py), [src/model.py](../src/model.py) |
| TensorQA-v0 force cosine 0.960 ± 0.004 (MatSciBERT, 5 seeds); 0.113 ± 0.004 with task ID only | [results.md](../results.md) |
| Mean rotation error ~2e-6 (float32) | [checkpoints/v0/results.json](../checkpoints/v0/results.json) |
| Small LM + IrrepsAdapter with a `<vec>` vector head | [src/ylm_lm.py](../src/ylm_lm.py) |
| SFT and DPO post-training for `<vec>` answers (`ylm posttrain`) | [src/toolkit/posttrain.py](../src/toolkit/posttrain.py), [src/tasks/sft.py](../src/tasks/sft.py) |
| Bridge from ouroboros-ocsr output to 3D frames (keeps R/S and cis/trans) | [src/toolkit/ouroboros_bridge.py](../src/toolkit/ouroboros_bridge.py) |
| New: protocol-QA scorer, OCSR context reader, `[physics]` prompt lines, distill dry run | [lab/](../lab/README.md) |

Limits today (from [README.md](../README.md)):
- Labels are GFN2-xTB, not DFT. Questions come from templates.
- A rule parser + equivariant force model matches or beats YLM on v0 ([results_baselines.md](../results_baselines.md)).
- YLM has no protocol-text reasoning yet. No GRPO in this repo (it lives in labbench-posttrain).

## Lab tasks it serves

| task | input | output | benchmark |
|---|---|---|---|
| Protocol QA | protocol + question | choice / short answer | LAB-Bench ProtocolQA; BioProBench protocol QA |
| Step debugging | protocol + bad outcome | the step to fix and the fix | LAB-Bench ProtocolQA; BioProBench error correction |
| Step ordering | shuffled steps | correct order | BioProBench step ordering |
| Workflow generation | goal + materials | step list | BioProBench protocol generation; BioProt |
| Experiment design | goal + constraints | plan with steps | LAB-Bench CloningScenarios; BioProt |
| Molecule check | SMILES / 3D structure + question | fact (chirality, dipole, force) | TensorQA-v0 (this repo) |

Benchmarks: LAB-Bench (arXiv 2407.10362, HF `futurehouse/lab-bench`), BioProBench (arXiv 2505.07889, HF `BioProBench/BioProBench`), BioProt (arXiv 2310.10632, github.com/bioplanner/bioplanner). LAB-Bench is eval only.

## Plan and measured milestones (`M1–M4`)

| | goal | data | method | measured result (`2026-11-28`, Hoffman2 GPU) | artifact |
|---|---|---|---|---|---|
| M1 (`#64`) | Baseline: how well do open models do today? | LAB-Bench (`ProtocolQA` `n=108`, `CloningScenarios` `n=33`, `SeqQA` `n=600`); BioProBench `test` (`PQA`/`ORD`/`ERR`, `200` each) | 3 candidate teachers (`Qwen3-8B`, `Qwen2.5-7B-Instruct`, `Qwen3-4B`) + 3 small students (`Qwen3-1.7B`, `Qwen2.5-1.5B-Instruct`, `Qwen3-0.6B`), 2 seeds (`[0, 1]`) via `labbench-posttrain` + `lab/protocol_qa.py` | `Qwen2.5-7B-Instruct` leads zero-shot `LAB-Bench` (`24.4 ± 1.5%`, `25.6 ± 0.8%` `protocol_qa.py`); `Qwen3-8B` leads `BioProBench PQA` (`54.2 ± 0.3%`), `ORD` (`20.5%` / `0.429` tau), and `ERR` (`48.0%` detect); `Qwen3-1.7B` leads student `PQA` (`41.0%`) | [`lab/results/m1_baselines.md`](../lab/results/m1_baselines.md), [`lab/results/m1/`](../lab/results/m1/summary.json) |
| M2 (`#65`) | Molecule-aware prompts | `129` chemical-naming BioProBench `test` items (`122` `status=ok` OCSR `ouroboros.molecule_context/v1` blocks + `4` argon items with real `WignerFlow` `argon_flow_v0.pt` `[physics]` lines; non-argon systems cleanly refused/omitted) | Identical greedy decoding (`T=0`) WITH vs WITHOUT context block via `lab.protocol_qa.build_prompt` | Neutral on `Qwen3-1.7B` (`30.2% -> 29.5%`, `Δ = -0.8% [-7.0%, +5.4%]`, McNemar `p = 1.00`); hurts zero-shot `Qwen3-8B` overall (`51.9% -> 41.1%`, `Δ = -10.9% [-17.8%, -3.9%]`, `p = 0.0066`) due to uncalibrated MCQ formatting (`67.3% -> 40.4%`), while `exact` (`51.9% -> 55.6%`) and `order` pairwise (`82.7% -> 83.0%`) hold steady — confirming zero-shot context injection should not be turned on by default without format-aligned SFT | [`lab/results/m2_paired_context.md`](../lab/results/m2_paired_context.md), [`lab/results/m2/paired_summary.json`](../lab/results/m2/paired_summary.json) |
| M3 (`#66`) | Distill teacher to student | `141` checker-passing `Qwen3-8B` answers + `141` same-prompt pass/fail DPO pairs from `360` decontaminated `BioProBench` `train` prompts (`0` 13-gram/exact overlap with `test` or `LAB-Bench`, private `val` `n=120`) | `SFT -> DPO -> GRPO` on `Qwen/Qwen3-1.7B` (`LoRA r=16`, BF16, sequence packing + Liger kernels, private-val gate + `k3` KL anchor) | `Qwen3-1.7B` improves from `9.4% -> 20.4%` on `protocol_qa.py` overall (`LAB-Bench` `0.7% -> 12.1%`, `PQA` `41.5% -> 49.5%`, `ORD` `1.5% -> 15.5%` / `0.288` tau, `ERR` `17.5% -> 26.8%`; private `val` reward `0.204 -> 0.411`) | [`lab/results/m3_distill_report.md`](../lab/results/m3_distill_report.md), [`lab/results/m3/summary.json`](../lab/results/m3/summary.json), [`contamination_audit.json`](../lab/results/m3/contamination_audit.json) |
| M4 (`#67`) | Edge 4-bit build | Exact `M3` evaluation suite under an enforced `<= 24.0 GB` CUDA VRAM ceiling (no hardware purchase) | `bitsandbytes` 4-bit `NF4` double-quant (`float16` compute) vs `FP16` | Weight footprint drops **`3.44 -> 1.35 GB` (`2.55x`)**, online `batch=1` peak VRAM **`3.62 -> 1.55 GB`** (`7.78 GB` at `batch=24` eval; fits both a `24 GB` rented GPU and `16 GB` Jetson Orin), `batch=1` p50 latency `309 -> 481 ms` (`53.6 -> 35.6 tok/s`); `BioProBench` drops `-3.2 pp` (`PQA` `45.5%`), `-3.8 pp` (`ORD` `11.5%`, `0.296` tau), `-0.5 pp` (`ERR` `26.5%`), while zero-shot `LAB-Bench` `[ANSWER]` tag compliance drops `-11.9 pp` (`12.0% -> 0.1%`) under PTQ without QAT | [`lab/results/m4_edge_4bit.md`](../lab/results/m4_edge_4bit.md), [`lab/results/m4/quantize_4bit_summary.json`](../lab/results/m4/quantize_4bit_summary.json) |

Recipe: SFT -> DPO -> GRPO.

## Distillation and edge path

```mermaid
flowchart LR
    T["Teacher: Qwen/Qwen3-8B (Hoffman2 GPU)"] --> F["Filter by bioenvs checkers (141 clean rows)"]
    F --> S["Student Qwen/Qwen3-1.7B: SFT -> DPO -> GRPO"]
    S --> Q["4-bit NF4 double-quant (1.35 GB)"]
    Q --> E["Edge: <= 24 GB GPU / 16 GB Orin (1.55 GB batch=1 VRAM)"]
```

| stage | model / artifact | hardware |
|---|---|---|
| Teacher | `Qwen/Qwen3-8B` (`Apache-2.0`) | Hoffman2 `NVIDIA L40S` (48 GB) / `RTX PRO 6000 Blackwell` |
| Student | `Qwen/Qwen3-1.7B` (`Apache-2.0`, merged BF16 SHA-256 `e0762ed2be24...`) | Hoffman2 single GPU (`SFT -> DPO -> GRPO` with sequence packing + Liger) |
| Edge | `Qwen/Qwen3-1.7B` at 4-bit `NF4` (`1.35 GB` weights, `1.55 GB` `batch=1` / `7.78 GB` `batch=24` VRAM) | Verified under `24.0 GB` VRAM cap on Hoffman2 GPU (no hardware purchase; fits `24 GB` L4/4090 and `16 GB` Orin) |
| Molecule head | YLM v0 checkpoints, 1.0-1.8 MB each + a frozen text encoder ([checkpoints/v0/README.md](../checkpoints/v0/README.md)) | CPU (Quickstart in README loads on CPU) |

Plan check: `python -m lab.distill --dry-run` (config: [lab/configs/distill_protocol.json](../lab/configs/distill_protocol.json)).

## Cost

Rent first, do not buy a GPU box yet. Prices, buy-vs-rent math and monthly budget: [docs/lab_cost_setup.md](lab_cost_setup.md) (shared doc, also at https://github.com/yaniguan/YLM/blob/main/docs/lab_cost_setup.md). All prices are estimates.

Single-GPU saturation: how to keep one rented H200/B200 busy (colocated GRPO, memory sizing, MFU targets): [docs/single_gpu_saturation.md](single_gpu_saturation.md).

## Risks

- **License:** BioProBench is CC-BY-NC-4.0 (non-commercial). Fine for research; a product needs our own protocol data. LAB-Bench is CC-BY-SA-4.0 and eval only. BioProt license: check before use.
- **Contamination:** teachers may have seen LAB-Bench. Use labbench-posttrain contamination checks; keep a private held-out set.
- **Small-student gap:** a 1-8B student may lose too much reasoning. M3 must report the gap honestly.
- **Molecule value unproven:** the molecule block may not help protocol QA. M2 is a paired test, and we keep it only if it helps.
- **OCSR errors:** a wrong SMILES misleads the brain. Low-confidence structures are flagged, not hidden.

## Completed milestones & remaining product work

1. **Done (`M1`, `#64`)**: Ran 6 open teacher/student baselines across 2 seeds through `labbench-posttrain` + `lab/protocol_qa.py` ([`lab/results/m1_baselines.md`](../lab/results/m1_baselines.md)).
2. **Done (`M2`, `#65`)**: Ran paired `ouroboros.molecule_context/v1` + `WignerFlow` `[physics]` prompt evaluation on `129` chemical items ([`lab/results/m2_paired_context.md`](../lab/results/m2_paired_context.md)).
3. **Done (`M3`, `#66`)**: Distilled checker-filtered `Qwen/Qwen3-8B` into `Qwen/Qwen3-1.7B` (`SFT -> DPO -> GRPO`) with 13-gram/exact contamination verification ([`lab/results/m3_distill_report.md`](../lab/results/m3_distill_report.md)).
4. **Done (`M4`, `#67`)**: Quantized the `M3` student to 4-bit `NF4` (`1.35 GB` weights, `1.55 GB` `batch=1` VRAM) under a `24.0 GB` VRAM cap ([`lab/results/m4_edge_4bit.md`](../lab/results/m4_edge_4bit.md)).
5. **Remaining for commercial deployment**: Expand the clean-room `CC0-1.0` protocol dataset ([`lab/data/commercial_protocols_v1.jsonl`](../lab/data/commercial_protocols_v1.jsonl), [`lab/configs/distill_commercial.json`](../lab/configs/distill_commercial.json)) to replace `CC-BY-NC-4.0` BioProBench for product builds, and include `[ANSWER]` format QAT/calibration before 4-bit export.
