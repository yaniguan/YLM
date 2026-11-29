"""Before/after benchmark and `scripts/profile_gpu.py` workloads for Sequence Packing + Liger Kernels (#70).

Provides `scripts/profile_gpu.py --workload ...` factories for SFT, DPO, and GRPO:
  - `lab.profile_packing_liger:make_unpacked_sft`
  - `lab.profile_packing_liger:make_packed_liger_sft`
  - `lab.profile_packing_liger:make_unpacked_dpo`
  - `lab.profile_packing_liger:make_packed_liger_dpo`
  - `lab.profile_packing_liger:make_unpacked_grpo`
  - `lab.profile_packing_liger:make_packed_liger_grpo`

Also provides `run_loss_curve_and_profile_benchmark(...)` to verify on GPU that the packed + Liger-fused
BF16 loss trajectory tracks the unfused BF16 run on a real Qwen model while measuring before/after
`tokens/s` and peak GPU memory via `scripts/profile_gpu.py`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from src.tasks.liger_kernels import apply_liger_kernels
from src.tasks.packing import (
    pack_dpo_pairs,
    pack_token_sequences,
    packed_dpo_step_loss,
    packed_sft_loss,
    packed_token_logprobs,
)


def _default_model_spec(device: torch.device) -> str:
    env_spec = os.environ.get("YLM_BENCH_MODEL", "").strip()
    if env_spec:
        return env_spec
    return "Qwen/Qwen3-0.6B" if device.type == "cuda" else "tiny_qwen2"


def _load_model_and_tok(model_spec: str, device: torch.device, dtype: torch.dtype, *, seed: int = 0):
    torch.manual_seed(seed)
    if model_spec == "tiny_qwen2":
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)

        class _SimpleTok:
            pad_token_id = 0
            bos_token_id = 1
            eos_token_id = 2
            vocab_size = 512

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [3 + (b % 500) for b in text.encode("utf-8")]

        return model, _SimpleTok()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_spec)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_spec, torch_dtype=dtype).to(device)
    return model, tok


def _synthetic_variable_protocol_batch(tok, n_samples: int = 16, max_single_len: int = 384) -> tuple[list[dict], list[dict]]:
    """Create heterogeneous-length protocol QA examples (realistic short + medium + long mix)."""
    base_prompts = [
        "Protocol step check: Incubate PCR mix at 98 C for 30 s, then 30 cycles of 98 C 10 s, 62 C 20 s, 72 C 45 s.",
        "Reagent dilution: Prepare 50 mL of 1X TAE buffer from a 50X stock solution using nuclease-free water.",
        "Step ordering: [0] Elute DNA in 30 uL EB. [1] Bind lysate to silica column and spin 11000 xg 1 min. [2] Wash with 700 uL PE buffer and dry-spin 2 min.",
        "Error audit: Add 5 uL Proteinase K and incubate restriction digest at 95 C for 60 min before gel loading. Context: EcoRI-HF plasmid digestion.",
        "Cloning design: Assemble 50 fmol linearized vector with 150 fmol insert in 20 uL 2X HiFi master mix at 50 C for 15 min, then chill on ice prior to transformation into competent cells.",
    ]
    base_answers = [
        " [ANSWER_START]72 C for 45 s & 95[ANSWER_END]",
        " [ANSWER_START]1.0 mL 50X TAE + 49.0 mL water & 98[ANSWER_END]",
        " [ANSWER_START][1, 2, 0][ANSWER_END]",
        " [ANSWER_START]False || Incubate EcoRI-HF digest at 37 C for 15-60 min; 95 C denatures the enzyme and DNA.[ANSWER_END]",
        " [ANSWER_START]Transform 2 uL chilled HiFi reaction into 50 uL chemically competent E. coli on ice for 30 min.[ANSWER_END]",
    ]
    bad_answers = [
        " [ANSWER_START]25 C for 5 s & 90[ANSWER_END]",
        " [ANSWER_START]25 mL 50X TAE + 25 mL water & 80[ANSWER_END]",
        " [ANSWER_START][0, 1, 2][ANSWER_END]",
        " [ANSWER_START]True[ANSWER_END]",
        " [ANSWER_START]Boil competent cells at 100 C for 10 min before plating.[ANSWER_END]",
    ]
    sft_seqs = []
    dpo_pairs = []
    eos = tok.eos_token_id if tok.eos_token_id is not None else 2
    for i in range(n_samples):
        k = i % len(base_prompts)
        # Realistic skewed protocol distribution: 1-2 multi-step full protocols (~700-900 tok) + short step checks (~70-140 tok)
        repeat = 14 if (i % 8 == 0) else (1 + (i % 2))
        prompt = (" ".join([base_prompts[k]] * repeat))
        ans = base_answers[k]
        bad = bad_answers[k]
        p_ids = list(tok.encode(prompt, add_special_tokens=False))[: max_single_len - 48]
        c_ids = list(tok.encode(ans, add_special_tokens=False))[:46] + [int(eos)]
        ids = p_ids + c_ids
        cm = [0.0] * len(p_ids) + [1.0] * len(c_ids)
        sft_seqs.append({"input_ids": ids, "completion_mask": cm})
        dpo_pairs.append({"prompt": prompt, "chosen": ans, "rejected": bad})
    return sft_seqs, dpo_pairs


def _pad_unpacked(seqs: list[dict], pad_id: int, device: torch.device) -> dict:
    width = max(len(s["input_ids"]) for s in seqs)
    bsz = len(seqs)
    input_ids = torch.full((bsz, width), int(pad_id), dtype=torch.long, device=device)
    attn = torch.zeros((bsz, width), dtype=torch.long, device=device)
    labels = torch.full((bsz, width), -100, dtype=torch.long, device=device)
    comp = torch.zeros((bsz, width), dtype=torch.float32, device=device)
    active = 0
    for b, s in enumerate(seqs):
        ids = s["input_ids"]
        cm = s["completion_mask"]
        n = len(ids)
        active += n
        input_ids[b, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        attn[b, :n] = 1
        comp[b, :n] = torch.tensor(cm, dtype=torch.float32, device=device)
        lab = [int(t) if float(m) > 0.0 else -100 for t, m in zip(ids, cm)]
        lab[0] = -100
        labels[b, :n] = torch.tensor(lab, dtype=torch.long, device=device)
    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "labels": labels,
        "completion_mask": comp,
        "active_tokens": active,
        "allocated_tokens": bsz * width,
    }


def _unpacked_sft_loss(model, batch: dict) -> torch.Tensor:
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    logits = out.logits
    vocab = logits.shape[-1]
    shift_labels = batch["labels"][:, 1:].contiguous()
    return F.cross_entropy(logits[:, :-1, :].reshape(-1, vocab).float(), shift_labels.reshape(-1), ignore_index=-100)


def _unpacked_seq_logprobs(model, batch: dict) -> torch.Tensor:
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    logp = F.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
    tgt = batch["input_ids"][:, 1:].unsqueeze(-1)
    tok_lp = logp.gather(-1, tgt).squeeze(-1) * batch["completion_mask"][:, 1:]
    return tok_lp.sum(dim=-1)


def _build_sft_factory(torch_mod, device, dtype, *, packed_and_liger: bool):
    spec = _default_model_spec(device)
    n_samples = int(os.environ.get("YLM_BENCH_SAMPLES", "8" if device.type == "cuda" else "6"))
    max_len = int(os.environ.get("YLM_BENCH_MAX_LEN", "512" if device.type == "cuda" else "128"))
    max_pack = int(os.environ.get("YLM_BENCH_MAX_PACK", "1024" if device.type == "cuda" else "256"))
    model, tok = _load_model_and_tok(spec, device, dtype, seed=0)
    if packed_and_liger:
        apply_liger_kernels(model, rms_norm=True, rope=True, swiglu=True, fused_linear_cross_entropy=False)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    sft_seqs, _ = _synthetic_variable_protocol_batch(tok, n_samples=n_samples, max_single_len=max_len)
    n_params = sum(p.numel() for p in model.parameters())

    if packed_and_liger:
        batch = pack_token_sequences(
            sft_seqs,
            max_tokens=max_pack,
            pad_token_id=int(tok.pad_token_id or 0),
            mask_dtype=dtype,
            device=device,
        )
        active_tokens = batch["active_tokens"]

        def step():
            opt.zero_grad(set_to_none=True)
            loss, _ = packed_sft_loss(model, batch, use_liger_ce=True, token_level=True)
            loss.backward()
            opt.step()
            return loss

    else:
        batch = _pad_unpacked(sft_seqs, int(tok.pad_token_id or 0), device)
        active_tokens = batch["active_tokens"]

        def step():
            opt.zero_grad(set_to_none=True)
            loss = _unpacked_sft_loss(model, batch)
            loss.backward()
            opt.step()
            return loss

    # Report real useful (non-pad) tokens processed per step so before/after tokens/s is apples-to-apples!
    return {
        "step": step,
        "items_per_step": active_tokens,
        "flops_per_step": 6.0 * n_params * active_tokens,
        "bytes_per_step": None,
    }


def make_unpacked_sft(torch, device, dtype):
    return _build_sft_factory(torch, device, dtype, packed_and_liger=False)


def make_packed_liger_sft(torch, device, dtype):
    return _build_sft_factory(torch, device, dtype, packed_and_liger=True)


def _build_dpo_factory(torch_mod, device, dtype, *, packed_and_liger: bool):
    spec = _default_model_spec(device)
    n_pairs = int(os.environ.get("YLM_BENCH_PAIRS", "4" if device.type == "cuda" else "4"))
    max_len = int(os.environ.get("YLM_BENCH_MAX_LEN", "512" if device.type == "cuda" else "128"))
    max_pack = int(os.environ.get("YLM_BENCH_MAX_PACK", "1024" if device.type == "cuda" else "256"))
    model, tok = _load_model_and_tok(spec, device, dtype, seed=0)
    ref = copy.deepcopy(model).eval()
    ref.requires_grad_(False)
    if packed_and_liger:
        apply_liger_kernels(model, rms_norm=True, rope=True, swiglu=True)
        apply_liger_kernels(ref, rms_norm=True, rope=True, swiglu=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    _, dpo_pairs = _synthetic_variable_protocol_batch(tok, n_samples=n_pairs, max_single_len=max_len)
    n_params = sum(p.numel() for p in model.parameters())

    packed_b = pack_dpo_pairs(tok, dpo_pairs, max_length=max_len, max_tokens=max_pack, device=device)
    active_tokens = packed_b["active_tokens"]

    if packed_and_liger:
        def step():
            opt.zero_grad(set_to_none=True)
            loss, _ = packed_dpo_step_loss(model, ref, packed_b, beta=0.1)
            loss.backward()
            opt.step()
            return loss
    else:
        eos = int(tok.eos_token_id or 2)
        c_seqs, r_seqs = [], []
        for p in dpo_pairs:
            p_ids = list(tok.encode(p["prompt"], add_special_tokens=False))[: max_len - 48]
            cc = list(tok.encode(p["chosen"], add_special_tokens=False))[:46] + [eos]
            rc = list(tok.encode(p["rejected"], add_special_tokens=False))[:46] + [eos]
            c_seqs.append({"input_ids": p_ids + cc, "completion_mask": [0.0] * len(p_ids) + [1.0] * len(cc)})
            r_seqs.append({"input_ids": p_ids + rc, "completion_mask": [0.0] * len(p_ids) + [1.0] * len(rc)})
        unpacked = _pad_unpacked(c_seqs + r_seqs, int(tok.pad_token_id or 0), device)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                ref_all = _unpacked_seq_logprobs(ref, unpacked)
            pol_all = _unpacked_seq_logprobs(model, unpacked)
            pol_c, pol_r = pol_all[:n_pairs], pol_all[n_pairs:]
            ref_c, ref_r = ref_all[:n_pairs], ref_all[n_pairs:]
            loss = -F.logsigmoid(0.1 * ((pol_c - ref_c) - (pol_r - ref_r))).mean()
            loss.backward()
            opt.step()
            return loss

    # Policy fwd+bwd (6NT) + frozen ref fwd (2NT) = 8 * N * active_tokens
    return {
        "step": step,
        "items_per_step": active_tokens,
        "flops_per_step": 8.0 * n_params * active_tokens,
        "bytes_per_step": None,
    }


def make_unpacked_dpo(torch, device, dtype):
    return _build_dpo_factory(torch, device, dtype, packed_and_liger=False)


def make_packed_liger_dpo(torch, device, dtype):
    return _build_dpo_factory(torch, device, dtype, packed_and_liger=True)


def _build_grpo_scoring_factory(torch_mod, device, dtype, *, packed_and_liger: bool):
    """Profile the GRPO policy + reference log-prob scoring + clipped surrogate backward step."""
    spec = _default_model_spec(device)
    n_rollouts = int(os.environ.get("YLM_BENCH_ROLLOUTS", "8" if device.type == "cuda" else "6"))
    max_len = int(os.environ.get("YLM_BENCH_MAX_LEN", "512" if device.type == "cuda" else "128"))
    max_pack = int(os.environ.get("YLM_BENCH_MAX_PACK", "1024" if device.type == "cuda" else "256"))
    model, tok = _load_model_and_tok(spec, device, dtype, seed=0)
    ref = copy.deepcopy(model).eval()
    ref.requires_grad_(False)
    if packed_and_liger:
        apply_liger_kernels(model, rms_norm=True, rope=True, swiglu=True)
        apply_liger_kernels(ref, rms_norm=True, rope=True, swiglu=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    rollout_seqs, _ = _synthetic_variable_protocol_batch(tok, n_samples=n_rollouts, max_single_len=max_len)
    n_params = sum(p.numel() for p in model.parameters())
    adv = torch.linspace(-1.25, 1.25, steps=n_rollouts, device=device, dtype=torch.float32)

    if packed_and_liger:
        packed = pack_token_sequences(
            rollout_seqs,
            max_tokens=max_pack,
            pad_token_id=int(tok.pad_token_id or 0),
            mask_dtype=dtype,
            device=device,
        )
        active_tokens = packed["active_tokens"]
        with torch.no_grad():
            old_lp = packed_token_logprobs(model, packed).detach()
        seg_adv = torch.where(
            packed["shift_segment_ids"] >= 0,
            adv[packed["shift_segment_ids"].clamp(min=0)],
            torch.zeros_like(old_lp),
        )

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                ref_lp = packed_token_logprobs(ref, packed)
            pol_lp = packed_token_logprobs(model, packed)
            ratio = torch.exp(pol_lp - old_lp)
            surr1 = ratio * seg_adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * seg_adv
            pg = -torch.minimum(surr1, surr2)
            kl = torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0
            m = packed["shift_mask"]
            loss = ((pg + 0.01 * kl) * m).sum() / m.sum().clamp(min=1.0)
            loss.backward()
            opt.step()
            return loss
    else:
        unpacked = _pad_unpacked(rollout_seqs, int(tok.pad_token_id or 0), device)
        active_tokens = unpacked["active_tokens"]
        with torch.no_grad():
            out0 = model(input_ids=unpacked["input_ids"], attention_mask=unpacked["attention_mask"], use_cache=False)
            lp0 = F.log_softmax(out0.logits[:, :-1, :].float(), dim=-1)
            old_lp = lp0.gather(-1, unpacked["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1).detach()
        m = unpacked["completion_mask"][:, 1:]
        adv_2d = adv[:, None].expand_as(old_lp)

        def step():
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                rout = ref(input_ids=unpacked["input_ids"], attention_mask=unpacked["attention_mask"], use_cache=False)
                rlp_all = F.log_softmax(rout.logits[:, :-1, :].float(), dim=-1)
                ref_lp = rlp_all.gather(-1, unpacked["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
            pout = model(input_ids=unpacked["input_ids"], attention_mask=unpacked["attention_mask"], use_cache=False)
            plp_all = F.log_softmax(pout.logits[:, :-1, :].float(), dim=-1)
            pol_lp = plp_all.gather(-1, unpacked["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
            ratio = torch.exp(pol_lp - old_lp)
            pg = -torch.minimum(ratio * adv_2d, torch.clamp(ratio, 0.8, 1.2) * adv_2d)
            kl = torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0
            loss = ((pg + 0.01 * kl) * m).sum() / m.sum().clamp(min=1.0)
            loss.backward()
            opt.step()
            return loss

    return {
        "step": step,
        "items_per_step": active_tokens,
        "flops_per_step": 8.0 * n_params * active_tokens,
        "bytes_per_step": None,
    }


def make_unpacked_grpo(torch, device, dtype):
    return _build_grpo_scoring_factory(torch, device, dtype, packed_and_liger=False)


def make_packed_liger_grpo(torch, device, dtype):
    return _build_grpo_scoring_factory(torch, device, dtype, packed_and_liger=True)


def run_loss_curve_check(
    model_spec: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    steps: int = 20,
    n_samples: int = 8,
    max_len: int = 512,
    max_pack: int = 1024,
    lr: float = 2e-5,
) -> dict:
    """Train identical initial models for `steps` steps: unfused/unpacked BF16 vs packed + Liger BF16."""
    model_unfused, tok = _load_model_and_tok(model_spec, device, dtype, seed=42)
    init_sd = {k: v.detach().cpu().clone() for k, v in model_unfused.state_dict().items()}
    sft_seqs, _ = _synthetic_variable_protocol_batch(tok, n_samples=n_samples, max_single_len=max_len)

    # 1. Unpacked + unfused run
    unpacked = _pad_unpacked(sft_seqs, int(tok.pad_token_id or 0), device)
    model_unfused.train()
    opt_u = torch.optim.AdamW(model_unfused.parameters(), lr=lr)
    curve_unfused = []
    for _ in range(steps):
        opt_u.zero_grad(set_to_none=True)
        loss_u = _unpacked_sft_loss(model_unfused, unpacked)
        loss_u.backward()
        torch.nn.utils.clip_grad_norm_(model_unfused.parameters(), 1.0)
        opt_u.step()
        curve_unfused.append(float(loss_u.detach().cpu().item()))
    del model_unfused, opt_u
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Packed + Liger fused run from the EXACT same initial state_dict
    model_packed, _ = _load_model_and_tok(model_spec, device, dtype, seed=42)
    model_packed.load_state_dict(init_sd)
    model_packed = model_packed.to(device=device, dtype=dtype)
    liger_info = apply_liger_kernels(model_packed, rms_norm=True, rope=True, swiglu=True, fused_linear_cross_entropy=False)
    packed = pack_token_sequences(
        sft_seqs,
        max_tokens=max_pack,
        pad_token_id=int(tok.pad_token_id or 0),
        mask_dtype=dtype,
        device=device,
    )
    model_packed.train()
    opt_p = torch.optim.AdamW(model_packed.parameters(), lr=lr)
    curve_packed = []
    used_liger_ce_any = False
    for _ in range(steps):
        opt_p.zero_grad(set_to_none=True)
        loss_p, meta_p = packed_sft_loss(model_packed, packed, use_liger_ce=True, token_level=True)
        used_liger_ce_any = used_liger_ce_any or bool(meta_p.get("used_liger_ce"))
        loss_p.backward()
        torch.nn.utils.clip_grad_norm_(model_packed.parameters(), 1.0)
        opt_p.step()
        curve_packed.append(float(loss_p.detach().cpu().item()))
    del model_packed, opt_p
    if device.type == "cuda":
        torch.cuda.empty_cache()

    diffs = [abs(a - b) for a, b in zip(curve_unfused, curve_packed)]
    return {
        "model": model_spec,
        "dtype": str(dtype).replace("torch.", ""),
        "steps": steps,
        "liger_patch": liger_info,
        "used_liger_fused_linear_ce": used_liger_ce_any,
        "active_tokens": packed["active_tokens"],
        "unpacked_allocated_tokens": unpacked["allocated_tokens"],
        "packed_allocated_tokens": packed["allocated_tokens"],
        "padding_reduction_pct": 100.0 * (1.0 - packed["allocated_tokens"] / max(1, unpacked["allocated_tokens"])),
        "loss_curve_unfused": curve_unfused,
        "loss_curve_packed_liger": curve_packed,
        "step0_abs_diff": diffs[0],
        "mean_abs_diff": sum(diffs) / len(diffs),
        "max_abs_diff": max(diffs),
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run Issue #70 loss-curve parity + profile_gpu.py before/after benchmark.")
    ap.add_argument("--model", default=None, help="HF model ID (default: Qwen/Qwen3-0.6B on CUDA, tiny_qwen2 on CPU)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--peak-tflops", type=float, default=None, help="Dense BF16 peak TFLOPS for MFU calculation")
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--loss-steps", type=int, default=20)
    ap.add_argument("--out-json", required=True, help="Summary JSON output path")
    ap.add_argument("--runs-dir", default="runs/issue70_profiles", help="Git-ignored directory for raw JSONL traces")
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model_spec = args.model or _default_model_spec(dev)

    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("PYTHON_BIN") or os.sys.executable

    # Run subprocess profiles BEFORE initializing a CUDA context in the parent process.
    stages = [
        ("sft", "unpacked_bf16", "lab.profile_packing_liger:make_unpacked_sft"),
        ("sft", "packed_liger_bf16", "lab.profile_packing_liger:make_packed_liger_sft"),
        ("dpo", "unpacked_bf16", "lab.profile_packing_liger:make_unpacked_dpo"),
        ("dpo", "packed_liger_bf16", "lab.profile_packing_liger:make_packed_liger_dpo"),
        ("grpo", "unpacked_bf16", "lab.profile_packing_liger:make_unpacked_grpo"),
        ("grpo", "packed_liger_bf16", "lab.profile_packing_liger:make_packed_liger_grpo"),
    ]
    profiles: dict = {}
    for stage, variant, wl in stages:
        jsonl_out = runs_dir / f"{stage}_{variant}.jsonl"
        cmd = [
            py,
            str(repo_root / "scripts" / "profile_gpu.py"),
            "--workload", wl,
            "--device", args.device,
            "--steps", str(args.steps),
            "--warmup", str(args.warmup),
            "--nvtx",
            "--out", str(jsonl_out),
        ]
        if args.peak_tflops is not None:
            cmd += ["--peak-tflops", str(args.peak_tflops)]
        env = dict(os.environ)
        env["YLM_BENCH_MODEL"] = model_spec
        env["PYTHONPATH"] = str(repo_root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)
        recs = [json.loads(ln) for ln in jsonl_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        meta = next(r for r in recs if r["type"] == "meta")
        summary = next(r for r in recs if r["type"] == "summary")
        step_recs = [r for r in recs if r["type"] == "step" and not r["warmup"]]
        gpu_utils = [r["gpu_util_pct"] for r in step_recs if r.get("gpu_util_pct") is not None]
        profiles.setdefault(stage, {})[variant] = {
            "workload": wl,
            "mean_seconds": summary["mean_seconds"],
            "tokens_per_s": summary["items_per_s"],
            "achieved_tflops": summary["achieved_tflops"],
            "mfu": summary["mfu"],
            "peak_mem_gb": summary["peak_mem_gb"],
            "peak_mem_pct_of_hbm": summary.get("peak_mem_pct_of_hbm"),
            "mean_nvml_gpu_util_pct": (sum(gpu_utils) / len(gpu_utils)) if gpu_utils else None,
            "device_name": meta.get("device_name"),
            "peak_tflops": meta.get("peak_tflops"),
        }

    loss_check = run_loss_curve_check(model_spec, dev, dtype, steps=args.loss_steps)

    comparisons = {}
    for stage, by_var in profiles.items():
        u = by_var["unpacked_bf16"]
        p = by_var["packed_liger_bf16"]
        speedup = (p["tokens_per_s"] / u["tokens_per_s"]) if (u["tokens_per_s"] and p["tokens_per_s"]) else None
        mem_saved_gb = (
            (u["peak_mem_gb"] - p["peak_mem_gb"])
            if (u["peak_mem_gb"] is not None and p["peak_mem_gb"] is not None)
            else None
        )
        mem_saved_pct = (
            100.0 * mem_saved_gb / u["peak_mem_gb"]
            if (mem_saved_gb is not None and u["peak_mem_gb"])
            else None
        )
        comparisons[stage] = {
            "tokens_per_s_speedup": speedup,
            "peak_mem_saved_gb": mem_saved_gb,
            "peak_mem_saved_pct": mem_saved_pct,
        }

    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True).strip()
    report = {
        "issue": "#70",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "peak_tflops": args.peak_tflops,
        "loss_curve_parity": loss_check,
        "profiles": profiles,
        "comparisons": comparisons,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
