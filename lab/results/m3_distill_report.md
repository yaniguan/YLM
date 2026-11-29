# M3 Distillation Report: `Qwen3-8B` -> `Qwen3-1.7B` (`SFT -> DPO -> GRPO`, `#66`)

- **Date**: `2026-11-28` | **Git commit**: `63ecd71` | **GPU**: `NVIDIA RTX PRO 6000 Blackwell Server Edition`
- **Teacher filtering**: `141` checker-passing SFT responses and `141` same-prompt pass/fail DPO pairs from `360` decontaminated `BioProBench` `train` prompts ([`contamination_audit.json`](m3/contamination_audit.json): `0` overlap with `BioProBench test` or `LAB-Bench`, private held-out `val` `n=120`).
- **Checkpoint SHA-256 receipt**: `model.safetensors` (`e0762ed2be24762a22a5d230d84f06e22e4082402cf4dcbf39c79eceece0e626`) stored on scratch (`/u/scratch/y/yaniguan/autolab_gpu/ylm_runs/m3_distill/student_m3_merged`).

| Stage / Model | LAB-Bench Overall | BioProBench PQA | BioProBench ORD (Exact / Tau) | BioProBench ERR (Detect / Repair) | `lab/protocol_qa.py` Overall |
|---|---:|---:|---:|---:|---:|
| Teacher (`Qwen/Qwen3-8B`) | 0.1% | 54.2% | 20.5% / 0.429 | 48.0% / 0.069 | 18.3% |
| Student Base (`Qwen/Qwen3-1.7B`) | 0.7% | 41.5% | 1.5% / 0.063 | 17.5% / 0.000 | 9.4% |
| Student + `SFT` | 13.4% | 49.0% | 16.0% / 0.308 | 30.0% / 0.013 | 21.6% |
| Student + `SFT -> DPO` | 3.0% | 40.0% | 9.5% / 0.269 | 32.5% / 0.000 | 13.9% |
| Student + `SFT -> DPO -> GRPO` (`M3`) | 12.1% | 49.5% | 15.5% / 0.288 | 26.8% / 0.000 | 20.4% |
