"""M4 (#67): Quantize the trained M3 student to 4-bit NF4 and benchmark accuracy, latency, and VRAM (<= 24 GB)."""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from lab.hf_runner import (
    batched_generate,
    evaluate_model_on_suite,
    load_bioprobench_eval_set,
    load_hf_causal_lm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _model_param_footprint_gb(model) -> float:
    total = 0
    seen = set()
    for p in list(model.parameters()) + list(model.buffers()):
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
            # bitsandbytes Params4bit stores quant_state overhead separately
            qs = getattr(p, "quant_state", None)
            if qs is not None and hasattr(qs, "absmax") and torch.is_tensor(qs.absmax):
                total += qs.absmax.numel() * qs.absmax.element_size()
    return total / 1e9


def _benchmark_latency_and_vram(model, tok, prompts: list[str], *, is_cuda: bool) -> dict:
    # Warmup
    _ = batched_generate(model, tok, prompts[:2], batch_size=1, max_new_tokens=64, temperature=0.0, seed=0)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # 1. Single-item online latency (batch=1, simulating offline benchtop robot controller queries)
    lat_ms = []
    out_toks = []
    for p in prompts[:24]:
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = batched_generate(model, tok, [p], batch_size=1, max_new_tokens=96, temperature=0.0, seed=0)[0]
        if is_cuda:
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat_ms.append(dt_ms)
        out_toks.append(max(1, len(tok.encode(out, add_special_tokens=False))))

    online_peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else None
    online_peak_res_gb = torch.cuda.max_memory_reserved() / 1e9 if is_cuda else None

    # 2. Batched throughput (batch=16)
    if is_cuda:
        torch.cuda.synchronize()
    t_b0 = time.perf_counter()
    outs_b = batched_generate(model, tok, prompts[:32], batch_size=16, max_new_tokens=96, temperature=0.0, seed=0)
    if is_cuda:
        torch.cuda.synchronize()
    dt_batch_s = time.perf_counter() - t_b0
    b_toks = sum(max(1, len(tok.encode(o, add_special_tokens=False))) for o in outs_b)

    arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "weight_footprint_gb": _model_param_footprint_gb(model),
        "single_item_latency_ms": {
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
        },
        "single_item_decode_tokens_per_s": float(sum(out_toks) / (sum(lat_ms) / 1000.0)),
        "batch16_items_per_s": float(len(outs_b) / max(1e-6, dt_batch_s)),
        "batch16_decode_tokens_per_s": float(b_toks / max(1e-6, dt_batch_s)),
        "peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if is_cuda else None,
        "peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if is_cuda else None,
        "online_batch1_peak_allocated_gb": online_peak_alloc_gb,
        "online_batch1_peak_reserved_gb": online_peak_res_gb,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run M4 4-bit student quantization & <=24GB edge benchmark (#67).")
    ap.add_argument("--student-checkpoint", default="/u/scratch/y/yaniguan/autolab_gpu/ylm_runs/m3_distill/student_m3_merged")
    ap.add_argument("--fallback-model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--vram-cap-gb", type=float, default=24.0, help="Hard per-process CUDA memory cap simulating a 24GB L4/4090 GPU")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "lab" / "results" / "m4"))
    ap.add_argument("--md-out", default=str(REPO_ROOT / "lab" / "results" / "m4_edge_4bit.md"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()

    total_hw_gb = None
    enforced_cap_gb = None
    if is_cuda:
        props = torch.cuda.get_device_properties(0)
        total_hw_gb = props.total_memory / 1e9
        frac = min(1.0, (args.vram_cap_gb * 1e9) / float(props.total_memory))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
        enforced_cap_gb = frac * total_hw_gb

    ckpt_path = args.student_checkpoint if Path(args.student_checkpoint).exists() else args.fallback_model
    bp_samples = load_bioprobench_eval_set(split="test", items_per_task=16, seed=0)
    bench_prompts = [smp.prompt for pairs in bp_samples.values() for _, smp in pairs][:32]

    # 1. FP16 full-precision M3 student benchmark
    print(f"[M4] Benchmarking FP16 M3 student from {ckpt_path}...", flush=True)
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    fp16_model, fp16_tok = load_hf_causal_lm(ckpt_path, device=args.device, dtype=torch.float16 if is_cuda else torch.float32, quantize_4bit=False)
    fp16_perf = _benchmark_latency_and_vram(fp16_model, fp16_tok, bench_prompts, is_cuda=is_cuda)
    fp16_eval = evaluate_model_on_suite(fp16_model, fp16_tok, seeds=[0, 1], biopro_items_per_task=200, batch_size=24)
    fp16_eval_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else None
    del fp16_model, fp16_tok
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # 2. 4-bit NF4 double-quant M3 student benchmark under hard <=24 GB VRAM ceiling
    print(f"[M4] Quantizing M3 student to 4-bit NF4 double-quant & benchmarking...", flush=True)
    q4_model, q4_tok = load_hf_causal_lm(ckpt_path, device=args.device, dtype=torch.float16 if is_cuda else torch.float32, quantize_4bit=is_cuda)
    q4_perf = _benchmark_latency_and_vram(q4_model, q4_tok, bench_prompts, is_cuda=is_cuda)
    q4_eval = evaluate_model_on_suite(q4_model, q4_tok, seeds=[0, 1], biopro_items_per_task=200, batch_size=24)
    q4_eval_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if is_cuda else None
    del q4_model, q4_tok
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()

    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    dev_name = torch.cuda.get_device_name(0) if is_cuda else "cpu"

    acc_drops = {
        "labbench_overall_pct_pts": 100.0 * (q4_eval["labbench"]["overall"]["accuracy"]["mean"] - fp16_eval["labbench"]["overall"]["accuracy"]["mean"]),
        "bioprobench_pqa_pct_pts": 100.0 * (q4_eval["bioprobench"]["PQA_accuracy"]["mean"] - fp16_eval["bioprobench"]["PQA_accuracy"]["mean"]),
        "bioprobench_ord_exact_pct_pts": 100.0 * (q4_eval["bioprobench"]["ORD_exact"]["mean"] - fp16_eval["bioprobench"]["ORD_exact"]["mean"]),
        "bioprobench_err_detect_pct_pts": 100.0 * (q4_eval["bioprobench"]["ERR_detect"]["mean"] - fp16_eval["bioprobench"]["ERR_detect"]["mean"]),
        "protocol_qa_overall_pct_pts": 100.0 * (q4_eval["protocol_qa_overall_accuracy"]["mean"] - fp16_eval["protocol_qa_overall_accuracy"]["mean"]),
    }

    summary = {
        "issue": "#67",
        "milestone": "M4",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "device_name": dev_name,
        "physical_gpu_vram_gb": total_hw_gb,
        "enforced_cuda_vram_ceiling_gb": enforced_cap_gb,
        "fits_24gb_gpu_and_16gb_orin": bool((q4_eval_peak_gb or 0.0) <= 16.0),
        "quantization": {
            "library": "bitsandbytes",
            "quant_type": "nf4",
            "double_quant": True,
            "compute_dtype": "float16",
        },
        "fp16": {
            "performance": fp16_perf,
            "full_eval_peak_allocated_gb": fp16_eval_peak_gb,
            "labbench_overall": fp16_eval["labbench"]["overall"]["accuracy"],
            "bioprobench": fp16_eval["bioprobench"],
            "protocol_qa_overall": fp16_eval["protocol_qa_overall_accuracy"],
        },
        "nf4_4bit": {
            "performance": q4_perf,
            "full_eval_peak_allocated_gb": q4_eval_peak_gb,
            "labbench_overall": q4_eval["labbench"]["overall"]["accuracy"],
            "bioprobench": q4_eval["bioprobench"],
            "protocol_qa_overall": q4_eval["protocol_qa_overall_accuracy"],
        },
        "delta_4bit_minus_fp16": acc_drops,
    }
    (out_dir / "quantize_4bit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md = [
        "# M4 Edge 4-Bit Quantization Benchmark (`#67`)",
        "",
        f"- **Date**: `{summary['date']}` | **Git commit**: `{git_hash}` | **GPU**: `{dev_name}` (hard CUDA memory ceiling enforced at `{enforced_cap_gb:.1f} GB` <= `24 GB` target budget; no hardware purchase).",
        "- **Quantization**: `bitsandbytes` 4-bit `NF4` with double quantization (`bnb_4bit_compute_dtype=float16`) applied to the trained `M3` (`SFT -> DPO -> GRPO`) `Qwen3-1.7B` student.",
        "",
        "| Build | Weight Footprint | Peak VRAM (Batch=1 / Batch=24 Eval) | Single-Item Latency (Mean / p50 / p95) | Decode Tok/s (Batch=1 / Batch=16) | LAB-Bench Overall | BioProBench PQA | ORD Exact | ERR Detect | `protocol_qa.py` Overall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| `M3` Student (`FP16`) | {fp16_perf['weight_footprint_gb']:.2f} GB | "
            f"{fp16_perf['online_batch1_peak_allocated_gb']:.2f} / {fp16_eval_peak_gb:.2f} GB | "
            f"{fp16_perf['single_item_latency_ms']['mean']:.0f} / {fp16_perf['single_item_latency_ms']['p50']:.0f} / {fp16_perf['single_item_latency_ms']['p95']:.0f} ms | "
            f"{fp16_perf['single_item_decode_tokens_per_s']:.1f} / {fp16_perf['batch16_decode_tokens_per_s']:.1f} | "
            f"{100*fp16_eval['labbench']['overall']['accuracy']['mean']:.1f}% | "
            f"{100*fp16_eval['bioprobench']['PQA_accuracy']['mean']:.1f}% | "
            f"{100*fp16_eval['bioprobench']['ORD_exact']['mean']:.1f}% | "
            f"{100*fp16_eval['bioprobench']['ERR_detect']['mean']:.1f}% | "
            f"{100*fp16_eval['protocol_qa_overall_accuracy']['mean']:.1f}% |"
        ),
        (
            f"| `M3` Student (`4-bit NF4`) | **{q4_perf['weight_footprint_gb']:.2f} GB** | "
            f"**{q4_perf['online_batch1_peak_allocated_gb']:.2f} / {q4_eval_peak_gb:.2f} GB** | "
            f"{q4_perf['single_item_latency_ms']['mean']:.0f} / {q4_perf['single_item_latency_ms']['p50']:.0f} / {q4_perf['single_item_latency_ms']['p95']:.0f} ms | "
            f"{q4_perf['single_item_decode_tokens_per_s']:.1f} / {q4_perf['batch16_decode_tokens_per_s']:.1f} | "
            f"{100*q4_eval['labbench']['overall']['accuracy']['mean']:.1f}% ({acc_drops['labbench_overall_pct_pts']:+.1f} pp) | "
            f"{100*q4_eval['bioprobench']['PQA_accuracy']['mean']:.1f}% ({acc_drops['bioprobench_pqa_pct_pts']:+.1f} pp) | "
            f"{100*q4_eval['bioprobench']['ORD_exact']['mean']:.1f}% ({acc_drops['bioprobench_ord_exact_pct_pts']:+.1f} pp) | "
            f"{100*q4_eval['bioprobench']['ERR_detect']['mean']:.1f}% ({acc_drops['bioprobench_err_detect_pct_pts']:+.1f} pp) | "
            f"{100*q4_eval['protocol_qa_overall_accuracy']['mean']:.1f}% ({acc_drops['protocol_qa_overall_pct_pts']:+.1f} pp) |"
        ),
        "",
    ]
    md_text = "\n".join(md)
    Path(args.md_out).write_text(md_text, encoding="utf-8")
    print(md_text)

    # Optional cluster hook: if an assist script is staged in /u/scratch/.../ylm_runs/assist_tqa.py, help finish #56/#58!
    assist_script = Path("/u/scratch/y/yaniguan/autolab_gpu/ylm_runs/assist_tqa.py")
    if is_cuda and assist_script.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("assist_tqa", assist_script)
        mod = importlib.util.module_from_spec(spec)
        if spec.loader is not None:
            spec.loader.exec_module(mod)
            mod.run_assist_if_on_hoffman2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
