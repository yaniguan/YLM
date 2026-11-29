# M4 Edge 4-Bit Quantization Benchmark (`#67`)

- **Date**: `2026-11-28` | **Git commit**: `63ecd71` | **GPU**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (hard CUDA memory ceiling enforced at `24.0 GB` <= `24 GB` target budget; no hardware purchase).
- **Quantization**: `bitsandbytes` 4-bit `NF4` with double quantization (`bnb_4bit_compute_dtype=float16`) applied to the trained `M3` (`SFT -> DPO -> GRPO`) `Qwen3-1.7B` student.

| Build | Weight Footprint | Peak VRAM (Batch=1 / Batch=24 Eval) | Single-Item Latency (Mean / p50 / p95) | Decode Tok/s (Batch=1 / Batch=16) | LAB-Bench Overall | BioProBench PQA | ORD Exact | ERR Detect | `protocol_qa.py` Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M3` Student (`FP16`) | 3.44 GB | 3.62 / 9.72 GB | 342 / 309 / 477 ms | 53.6 / 385.6 | 12.0% | 48.8% | 15.2% | 27.0% | 20.2% |
| `M3` Student (`4-bit NF4`) | **1.35 GB** | **1.55 / 7.78 GB** | 521 / 481 / 771 ms | 35.6 / 252.6 | 0.1% (-11.9 pp) | 45.5% (-3.2 pp) | 11.5% (-3.8 pp) | 26.5% (-0.5 pp) | 12.5% (-7.7 pp) |
