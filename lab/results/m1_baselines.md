# M1 Baseline Results: Open Teachers & 1–8B Students on Protocol Reasoning (`#64`)

- **Date**: `2026-11-28` | **Git commit**: `63ecd71` | **GPU**: `NVIDIA L40S`
- **Config**: [`lab/configs/m1_baselines.json`](../configs/m1_baselines.json) | **Seeds**: `[0, 1]`
- **Benchmarks**: LAB-Bench (`ProtocolQA` `n=108`, `CloningScenarios` `n=33`, `SeqQA` `n=600`; eval-only `CC-BY-SA-4.0`) and BioProBench `test` (`PQA` `n=200`, `ORD` `n=200`, `ERR` `n=200`; `CC-BY-NC-4.0` research-only), exported and verified with [`lab/protocol_qa.py`](../protocol_qa.py).

| Role | Model | Seeds | LAB-Bench ProtocolQA | CloningScenarios | SeqQA | LAB-Bench Overall (Prec / Cov) | BioProBench PQA | ORD (Exact / Tau) | ERR (Detect / Repair) | `lab/protocol_qa.py` Overall | Results JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| teacher | `Qwen/Qwen3-8B` (8.2B) | 2 | 0.0 ± 0.0% | 0.0 ± 0.0% | 0.1 ± 0.1% | 0.1 ± 0.1% (50.0% / 0.2%) | 54.2 ± 0.3% | 20.5 ± 0.0% / 0.429 | 48.0 ± 0.0% / 0.069 | 18.3 ± 0.1% | [`qwen3_8b.json`](m1/qwen3_8b.json) |
| teacher | `Qwen/Qwen2.5-7B-Instruct` (7.6B) | 2 | 11.1 ± 1.9% | 1.5 ± 1.5% | 28.1 ± 1.4% | 24.4 ± 1.5% (42.4% / 57.6%) | 45.0 ± 0.0% | 1.8 ± 0.3% / 0.042 | 34.0 ± 0.0% / 0.007 | 25.6 ± 0.8% | [`qwen2p5_7b_inst.json`](m1/qwen2p5_7b_inst.json) |
| teacher | `Qwen/Qwen3-4B` (4.0B) | 2 | 10.6 ± 2.3% | 0.0 ± 0.0% | 1.6 ± 0.2% | 2.8 ± 0.1% (47.5% / 6.1%) | 44.8 ± 0.3% | 0.0 ± 0.0% / 0.006 | 20.5 ± 0.0% / 0.000 | 11.3 ± 0.0% | [`qwen3_4b.json`](m1/qwen3_4b.json) |
| student | `Qwen/Qwen3-1.7B` (1.7B) | 2 | 1.9 ± 0.9% | 0.0 ± 0.0% | 0.1 ± 0.1% | 0.3 ± 0.2% (33.6% / 1.1%) | 41.0 ± 0.0% | 1.5 ± 0.0% / 0.076 | 18.5 ± 0.5% / 0.000 | 9.3 ± 0.0% | [`qwen3_1p7b.json`](m1/qwen3_1p7b.json) |
| student | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B) | 2 | 17.6 ± 4.6% | 0.0 ± 0.0% | 21.6 ± 1.6% | 20.0 ± 0.6% (28.2% / 71.0%) | 26.0 ± 0.5% | 3.0 ± 0.0% / 0.088 | 10.5 ± 0.5% / 0.000 | 17.0 ± 0.4% | [`qwen2p5_1p5b_inst.json`](m1/qwen2p5_1p5b_inst.json) |
| student | `Qwen/Qwen3-0.6B` (0.6B) | 2 | 6.5 ± 0.9% | 0.0 ± 0.0% | 2.7 ± 0.2% | 3.1 ± 0.0% (29.8% / 10.5%) | 31.2 ± 0.3% | 0.0 ± 0.0% / 0.000 | 73.5 ± 0.0% / 0.000 | 17.3 ± 0.0% | [`qwen3_0p6b.json`](m1/qwen3_0p6b.json) |
