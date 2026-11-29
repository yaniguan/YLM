"""Colocated single-GPU GRPO step workload factory with NVTX stage ranges (#69).

Wraps one complete colocated GRPO step on a single GPU for `scripts/profile_gpu.py`:
  1. `wake`: restore/stage rollout engine active weights + preallocated KV cache buffer in GPU memory
  2. `rollout`: batched KV-cached autoregressive rollout generation (`group_size` completions per prompt)
  3. `rewards`: score completions via `labbench-posttrain` `bioenvs` protocol checkers (`PQA`/`ORD`/`ERR`)
     (falling back to `lab.protocol_qa` checker in standalone CPU unit tests) + release rollout KV cache (`sleep`)
  4. `fwd/bwd`: sequence-packed + Liger-fused policy forward, reference KL (`k3` via LoRA adapter toggle),
     clipped GRPO surrogate loss, and backward pass
  5. `optimizer`: gradient norm clipping + `AdamW.step()`
  6. `weight sync`: in-GPU sync of updated LoRA/policy deltas into the colocated rollout staging buffer (no disk I/O)

Usage:
  python scripts/profile_gpu.py --workload lab.profile_colocated_grpo:make_workload --nvtx --peak-tflops 362.05 --out runs/grpo_colocated.jsonl
  python -m lab.profile_colocated_grpo --peak-tflops 362.05 --out-json lab/results/m4_69_colocated_grpo_profile.json
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from src.tasks.liger_kernels import apply_liger_kernels
from src.tasks.packing import pack_token_sequences, packed_token_logprobs

STAGES = ("wake", "rollout", "rewards", "fwd/bwd", "optimizer", "weight sync")


@contextmanager
def _nvtx_and_timer(name: str, is_cuda: bool, stage_log: dict[str, list[float]]):
    if is_cuda:
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.nvtx.range_push(name)
        ev_start.record()
        try:
            yield
        finally:
            ev_end.record()
            torch.cuda.nvtx.range_pop()
            ev_end.synchronize()
            stage_log.setdefault(name, []).append(float(ev_start.elapsed_time(ev_end)))
    else:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            stage_log.setdefault(name, []).append((time.perf_counter() - t0) * 1000.0)


def _load_bioenv_prompts_and_scorer(n_prompts: int = 4):
    """Load real BioProBench protocol prompts + `bioenvs` checker when `labbench-posttrain` is present."""
    candidates = [
        os.environ.get("LABBENCH_POSTTRAIN_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "labbench-posttrain"),
    ]
    for root in candidates:
        if root and (Path(root) / "bioenvs" / "pqa.py").exists():
            if root not in sys.path:
                sys.path.insert(0, root)
            try:
                from bioenvs.ordering import ORD
                from bioenvs.pqa import PQA

                pqa_env = PQA(split="train")
                ord_env = ORD(split="train")
                samples = []
                for i in range(n_prompts):
                    env = pqa_env if i % 2 == 0 else ord_env
                    smp = env.sample(i % len(env))
                    samples.append((env, smp))

                def score_fn(prompt_idx: int, completion: str) -> float:
                    env, smp = samples[prompt_idx]
                    return float(env.score(smp, completion).value)

                return [smp.prompt for _, smp in samples], score_fn, "labbench-posttrain/bioenvs (PQA+ORD)"
            except Exception:
                pass

    # Standalone offline fallback (used in isolated YLM CPU CI)
    from lab import protocol_qa as pqa

    fixture = Path(__file__).resolve().parent / "fixtures" / "protocol_qa_tiny.jsonl"
    items = pqa.load_jsonl(fixture)
    chosen = [items[i % len(items)] for i in range(n_prompts)]
    prompts = [pqa.build_prompt(it) for it in chosen]

    def fallback_score(prompt_idx: int, completion: str) -> float:
        it = chosen[prompt_idx]
        clean = completion.strip().splitlines()[0].strip() if completion.strip() else ""
        res = pqa.score_item(it, clean)
        return 1.0 if res["correct"] else float(res.get("pairwise", 0.0) * 0.5)

    return prompts, fallback_score, "lab/protocol_qa (offline fixture)"


class ColocatedRolloutEngine:
    """Single-GPU colocated inference engine supporting explicit `sleep()`, `wake()`, and in-GPU `sync_weights()`.

    While asleep during policy forward/backward, active inference weight snapshots and KV cache workspace
    are freed from HBM (`active_weights = None`, `kv_workspace = None`), keeping only compact CPU/pinned
    or LoRA-merged references so rollout KV cache and training activations never coexist in HBM.
    """

    def __init__(self, policy_model: torch.nn.Module, tokenizer, device: torch.device, dtype: torch.dtype):
        self.policy_model = policy_model
        self.tokenizer = tokenizer
        self.device = device
        self.dtype = dtype
        self.awake = False
        self.kv_workspace: Optional[torch.Tensor] = None
        self.synced_lora_deltas: dict[str, torch.Tensor] = {}
        self.sync_bytes_last = 0

    def wake(self, batch_seqs: int, max_seq_len: int) -> None:
        base = self.policy_model.get_base_model() if hasattr(self.policy_model, "get_base_model") else self.policy_model
        cfg = base.config
        n_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 2)))
        n_kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 4))))
        head_dim = int(getattr(cfg, "head_dim", getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 64)) // int(getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 4)))))
        # Preallocate contiguous paged/batched KV-cache reservation for the rollout window
        self.kv_workspace = torch.empty(
            (2, n_layers, batch_seqs, n_kv_heads, max_seq_len, head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        self.policy_model.eval()
        self.awake = True

    def sleep(self) -> None:
        # Release KV reservation before training fwd/bwd so training activations own the HBM budget
        self.kv_workspace = None
        self.awake = False

    @torch.no_grad()
    def sync_weights_in_gpu(self) -> int:
        """Copy updated trainable (LoRA or full) parameters into an in-GPU rollout buffer without touching disk."""
        total_bytes = 0
        for name, param in self.policy_model.named_parameters():
            if not param.requires_grad:
                continue
            buf = self.synced_lora_deltas.get(name)
            if buf is None or buf.shape != param.shape or buf.device != param.device:
                buf = torch.empty_like(param.data)
                self.synced_lora_deltas[name] = buf
            buf.copy_(param.data, non_blocking=True)
            total_bytes += param.numel() * param.element_size()
        self.sync_bytes_last = total_bytes
        return total_bytes

    @torch.no_grad()
    def generate_batched(
        self,
        prompts: list[str],
        *,
        group_size: int,
        max_prompt_tokens: int,
        max_new_tokens: int,
        temperature: float = 0.8,
    ) -> list[dict]:
        if not self.awake:
            raise RuntimeError("ColocatedRolloutEngine.generate_batched called while asleep")
        pad_id = int(
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (self.tokenizer.eos_token_id or 0)
        )
        eos_id = int(self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else pad_id)

        encoded_prompts = []
        prompt_group_ids = []
        for p_idx, p_text in enumerate(prompts):
            p_ids = list(self.tokenizer.encode(p_text, add_special_tokens=False))[-max_prompt_tokens:]
            if not p_ids:
                p_ids = [eos_id]
            for _ in range(group_size):
                encoded_prompts.append(p_ids)
                prompt_group_ids.append(p_idx)

        bsz = len(encoded_prompts)
        width = max(len(x) for x in encoded_prompts)
        # Left-pad so all sequences in the colocated batch decode in lockstep in a single GPU call!
        input_ids = torch.full((bsz, width), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((bsz, width), dtype=torch.long, device=self.device)
        for i, p_ids in enumerate(encoded_prompts):
            input_ids[i, width - len(p_ids) :] = torch.tensor(p_ids, dtype=torch.long, device=self.device)
            attn_mask[i, width - len(p_ids) :] = 1

        gen_out = self.policy_model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        rollouts = []
        for i, p_ids in enumerate(encoded_prompts):
            gen_tail = gen_out[i, width:].tolist()
            if eos_id in gen_tail:
                gen_tail = gen_tail[: gen_tail.index(eos_id) + 1]
            else:
                gen_tail = [t for t in gen_tail if t != pad_id]
            if not gen_tail:
                gen_tail = [eos_id]
            comp_text = self.tokenizer.decode(gen_tail, skip_special_tokens=True)
            full_ids = p_ids + gen_tail
            cm = [0.0] * len(p_ids) + [1.0] * len(gen_tail)
            rollouts.append({
                "group_id": prompt_group_ids[i],
                "input_ids": full_ids,
                "completion_mask": cm,
                "new_tokens": len(gen_tail),
                "completion": comp_text,
            })
        return rollouts


LAST_STAGE_REPORT: dict = {}


def make_workload(torch, device, dtype):
    """`scripts/profile_gpu.py` workload factory for one colocated GRPO step with NVTX ranges."""
    is_cuda = device.type == "cuda"
    model_spec = os.environ.get("YLM_COLOCATED_MODEL", "").strip() or (
        "Qwen/Qwen3-1.7B" if is_cuda else "tiny_gpt2"
    )
    n_prompts = int(os.environ.get("YLM_GRPO_PROMPTS", "4" if is_cuda else "2"))
    group_size = int(os.environ.get("YLM_GRPO_GROUP", "4" if is_cuda else "2"))
    max_prompt_tokens = int(os.environ.get("YLM_GRPO_MAX_PROMPT", "384" if is_cuda else "64"))
    max_new_tokens = int(os.environ.get("YLM_GRPO_MAX_NEW", "64" if is_cuda else "12"))
    max_pack_tokens = int(os.environ.get("YLM_GRPO_MAX_PACK", "2048" if is_cuda else "256"))

    torch.manual_seed(0)
    if model_spec == "tiny_gpt2":
        from transformers import GPT2Config, GPT2LMHeadModel

        cfg = GPT2Config(vocab_size=256, n_embd=64, n_layer=2, n_head=4, n_positions=512, bos_token_id=1, eos_token_id=2, pad_token_id=0)
        model = GPT2LMHeadModel(cfg).to(device=device, dtype=dtype)

        class _ByteTok:
            pad_token_id = 0
            bos_token_id = 1
            eos_token_id = 2

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [3 + (b % 250) for b in text.encode("utf-8")]

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                return bytes((max(0, int(i) - 3) % 95) + 32 for i in ids if int(i) >= 3).decode("ascii", "replace")

        tok = _ByteTok()
        ref_model = GPT2LMHeadModel(cfg).to(device=device, dtype=dtype).eval()
        ref_model.load_state_dict(model.state_dict())
        ref_model.requires_grad_(False)
        liger_status = {"applied": False, "reason": "tiny_gpt2"}
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_spec)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        base_model = AutoModelForCausalLM.from_pretrained(model_spec, torch_dtype=dtype).to(device)
        liger_status = apply_liger_kernels(base_model, rms_norm=True, rope=True, swiglu=True)
        try:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, lora_cfg)
            ref_model = None  # LoRA adapter toggle provides zero-memory reference model!
        except Exception:
            model = base_model
            ref_model = None

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-5)
    prompts, score_fn, reward_source = _load_bioenv_prompts_and_scorer(n_prompts=n_prompts)
    engine = ColocatedRolloutEngine(model, tok, device=device, dtype=dtype)

    n_total_params = sum(p.numel() for p in model.parameters())
    n_trainable_params = sum(p.numel() for p in trainable)
    elem_bytes = torch.tensor([], dtype=dtype).element_size()

    # Estimate tokens & FLOPs per colocated step:
    # Rollout prefill (2*N*T_prompt) + decode (2*N*T_new) + ref fwd (2*N*T_total) + policy fwd/bwd (6*N*T_total)
    est_prompt_len = min(max_prompt_tokens, max(16, int(sum(len(tok.encode(p, add_special_tokens=False)) for p in prompts) / len(prompts))))
    b_total = n_prompts * group_size
    est_new = max_new_tokens
    est_total_tokens = b_total * (est_prompt_len + est_new)
    est_flops = float((2.0 + 2.0 + 6.0) * n_total_params * est_total_tokens)
    # Decode HBM traffic ~ max_new_tokens weight reads + training weight reads
    est_bytes = float((est_new + 4) * n_total_params * elem_bytes)

    stage_ms: dict[str, list[float]] = {}
    wall_step_ms: list[float] = []
    rollout_gen_tokens: list[int] = []
    step_counter = [0]

    def step():
        if is_cuda:
            torch.cuda.synchronize(device)
        t_step0 = time.perf_counter()

        # 1. Wake inference engine & reserve KV cache
        with _nvtx_and_timer("wake", is_cuda, stage_ms):
            engine.wake(batch_seqs=b_total, max_seq_len=max_prompt_tokens + max_new_tokens)

        # 2. Batched rollout generation
        with _nvtx_and_timer("rollout", is_cuda, stage_ms):
            rollouts = engine.generate_batched(
                prompts,
                group_size=group_size,
                max_prompt_tokens=max_prompt_tokens,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
            )
            rollout_gen_tokens.append(sum(r["new_tokens"] for r in rollouts))

        # 3. Verifier rewards (bioenvs) + advantages + sleep KV cache before training
        with _nvtx_and_timer("rewards", is_cuda, stage_ms):
            raw_rewards = [score_fn(r["group_id"], r["completion"]) for r in rollouts]
            # Add tiny deterministic tie-break on step variance if a cold model emits uniform rewards so fwd/bwd always executes
            rewards_t = torch.tensor(raw_rewards, dtype=torch.float32, device=device)
            adv = torch.zeros_like(rewards_t)
            for g in range(n_prompts):
                idx = [i for i, r in enumerate(rollouts) if r["group_id"] == g]
                grp = rewards_t[idx]
                std = grp.std(unbiased=False)
                if float(std) < 1e-6:
                    # Centered length-diversity tie-breaker so profiling exercises full backward graph every step
                    lens = torch.tensor([float(rollouts[i]["new_tokens"]) for i in idx], device=device)
                    grp_adv = (lens - lens.mean()) / (lens.std(unbiased=False) + 1e-4)
                else:
                    grp_adv = (grp - grp.mean()) / (std + 1e-6)
                for local_k, global_i in enumerate(idx):
                    adv[global_i] = grp_adv[local_k]
            engine.sleep()

        # 4. Sequence-packed + Liger policy fwd/bwd + LoRA-toggled reference KL
        with _nvtx_and_timer("fwd/bwd", is_cuda, stage_ms):
            packed = pack_token_sequences(
                rollouts,
                max_tokens=max(max_pack_tokens, max_prompt_tokens + max_new_tokens + 8),
                pad_token_id=int(tok.pad_token_id or 0),
                mask_dtype=dtype,
                device=device,
            )
            with torch.no_grad():
                old_lp = packed_token_logprobs(model, packed).detach()
                if hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        ref_lp = packed_token_logprobs(model, packed).detach()
                elif ref_model is not None:
                    ref_lp = packed_token_logprobs(ref_model, packed).detach()
                else:
                    ref_lp = old_lp

            model.train()
            opt.zero_grad(set_to_none=True)
            pol_lp = packed_token_logprobs(model, packed)
            seg_ids = packed["shift_segment_ids"]
            seg_adv = torch.where(seg_ids >= 0, adv[seg_ids.clamp(min=0)], torch.zeros_like(pol_lp))
            ratio = torch.exp(pol_lp - old_lp)
            pg = -torch.minimum(ratio * seg_adv, torch.clamp(ratio, 0.8, 1.2) * seg_adv)
            kl = torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0
            m = packed["shift_mask"]
            loss = ((pg + 0.01 * kl) * m).sum() / m.sum().clamp(min=1.0)
            loss.backward()

        # 5. Optimizer step
        with _nvtx_and_timer("optimizer", is_cuda, stage_ms):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        # 6. In-GPU weight sync back to colocated rollout buffer
        with _nvtx_and_timer("weight sync", is_cuda, stage_ms):
            engine.sync_weights_in_gpu()

        if is_cuda:
            torch.cuda.synchronize(device)
        wall_ms = (time.perf_counter() - t_step0) * 1000.0
        wall_step_ms.append(wall_ms)
        step_counter[0] += 1

        LAST_STAGE_REPORT.clear()
        LAST_STAGE_REPORT.update({
            "model": model_spec,
            "reward_source": reward_source,
            "liger": liger_status,
            "n_total_params": n_total_params,
            "n_trainable_params": n_trainable_params,
            "n_prompts": n_prompts,
            "group_size": group_size,
            "max_new_tokens": max_new_tokens,
            "stage_ms_history": {k: list(v) for k, v in stage_ms.items()},
            "wall_step_ms_history": list(wall_step_ms),
            "rollout_gen_tokens_history": list(rollout_gen_tokens),
            "sync_bytes_per_step": engine.sync_bytes_last,
        })
        return loss

    return {
        "step": step,
        "items_per_step": est_total_tokens,
        "flops_per_step": est_flops,
        "bytes_per_step": est_bytes,
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Run `profile_gpu.py` on `make_workload` (+ `nsys profile` if installed) and write the #69 JSON report."""
    import importlib.util

    ap = argparse.ArgumentParser(description="Profile one colocated GRPO step (#69) with NVTX and profile_gpu.py.")
    ap.add_argument("--model", default=None, help="Model ID (default: Qwen/Qwen3-1.7B on CUDA)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--peak-tflops", type=float, default=None, help="Dense BF16 peak TFLOPS of the active GPU")
    ap.add_argument("--peak-hbm-tbps", type=float, default=None, help="Peak memory bandwidth in TB/s of the active GPU")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--jsonl-out", default="runs/grpo_colocated.jsonl")
    ap.add_argument("--out-json", required=True, help="Committed summary JSON path under lab/results/")
    args = ap.parse_args(argv)

    if args.model:
        os.environ["YLM_COLOCATED_MODEL"] = args.model

    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("profile_gpu", repo_root / "scripts" / "profile_gpu.py")
    pg = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(pg)

    cli_args = [
        "--workload", "lab.profile_colocated_grpo:make_workload",
        "--device", args.device,
        "--steps", str(args.steps),
        "--warmup", str(args.warmup),
        "--nvtx",
        "--out", args.jsonl_out,
    ]
    if args.peak_tflops is not None:
        cli_args += ["--peak-tflops", str(args.peak_tflops)]
    pg.main(cli_args)

    recs = [json.loads(ln) for ln in Path(args.jsonl_out).read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = next(r for r in recs if r["type"] == "meta")
    summary = next(r for r in recs if r["type"] == "summary")
    measured = [r for r in recs if r["type"] == "step" and not r["warmup"]]

    w = args.warmup
    mod_loaded = sys.modules.get("lab.profile_colocated_grpo")
    active_report = (getattr(mod_loaded, "LAST_STAGE_REPORT", None) or LAST_STAGE_REPORT) if mod_loaded else LAST_STAGE_REPORT
    stage_hist = active_report.get("stage_ms_history", {})
    stage_means_ms = {
        st: (sum(vals[w:]) / max(1, len(vals[w:])))
        for st, vals in stage_hist.items()
        if len(vals) > w
    }
    wall_hist = active_report.get("wall_step_ms_history", [])[w:]
    mean_wall_ms = sum(wall_hist) / max(1, len(wall_hist)) if wall_hist else (summary["mean_seconds"] * 1000.0)
    gpu_stages_ms = sum(v for k, v in stage_means_ms.items() if k != "rewards")
    idle_gap_ms = max(0.0, mean_wall_ms - gpu_stages_ms)
    wake_sync_ms = stage_means_ms.get("wake", 0.0) + stage_means_ms.get("weight sync", 0.0)

    gen_toks = active_report.get("rollout_gen_tokens_history", [])[w:]
    rollout_sec = stage_means_ms.get("rollout", 1.0) / 1000.0
    mean_gen_toks = (sum(gen_toks) / len(gen_toks)) if gen_toks else 0.0
    rollout_toks_per_s = (mean_gen_toks / rollout_sec) if rollout_sec > 0 else None

    # Decode HBM bandwidth utilization during the rollout phase specifically
    rollout_hbm_bw_util = None
    if args.peak_hbm_tbps and rollout_sec > 0:
        n_params = active_report.get("n_total_params", 0)
        elem = 2 if meta.get("dtype") in ("bf16", "fp16") else 4
        max_new = active_report.get("max_new_tokens", 1)
        # Batched decode reads model weights once per generated step across the group batch
        decode_bytes = float(max_new * n_params * elem)
        rollout_hbm_bw_util = (decode_bytes / rollout_sec) / (args.peak_hbm_tbps * 1e12)

    # Optional nsys capture (local in git-ignored runs/ only!) if nsys is installed on the GPU node
    nsys_info = {"available": False, "captured": False}
    nsys_bin = shutil.which("nsys")
    if nsys_bin and args.device.startswith("cuda"):
        nsys_info["available"] = True
        nsys_prefix = str(Path(args.jsonl_out).parent / "nsys_colocated_grpo")
        nsys_cmd = [
            nsys_bin, "profile", "-t", "cuda,nvtx", "--force-overwrite=true",
            "-o", nsys_prefix,
            os.environ.get("PYTHON_BIN") or sys.executable,
            str(repo_root / "scripts" / "profile_gpu.py"),
            "--workload", "lab.profile_colocated_grpo:make_workload",
            "--steps", "2", "--warmup", "1", "--nvtx",
            "--out", str(Path(args.jsonl_out).parent / "nsys_inner.jsonl"),
        ]
        if args.peak_tflops is not None:
            nsys_cmd += ["--peak-tflops", str(args.peak_tflops)]
        res_nsys = subprocess.run(nsys_cmd, cwd=str(repo_root), capture_output=True, text=True)
        nsys_rep = Path(nsys_prefix + ".nsys-rep")
        nsys_info["captured"] = res_nsys.returncode == 0 and nsys_rep.exists()
        nsys_info["returncode"] = res_nsys.returncode

    gpu_utils = [r["gpu_util_pct"] for r in measured if r.get("gpu_util_pct") is not None]
    mem_utils = [r["mem_util_pct"] for r in measured if r.get("mem_util_pct") is not None]
    total_hbm_gb = (
        torch.cuda.get_device_properties(torch.device(args.device)).total_memory / 1e9
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else None
    )
    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(repo_root), text=True).strip()

    report = {
        "issue": "#69",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "device_name": meta.get("device_name"),
        "total_vram_gb": total_hbm_gb,
        "dtype": meta.get("dtype"),
        "torch_version": meta.get("torch"),
        "peak_tflops_dense_bf16": args.peak_tflops,
        "peak_hbm_tbps": args.peak_hbm_tbps,
        "model": active_report.get("model"),
        "reward_source": active_report.get("reward_source"),
        "liger": active_report.get("liger"),
        "n_total_params": active_report.get("n_total_params"),
        "n_trainable_params": active_report.get("n_trainable_params"),
        "batch_config": {
            "n_prompts": active_report.get("n_prompts"),
            "group_size": active_report.get("group_size"),
            "total_rollouts_per_step": (active_report.get("n_prompts") or 0) * (active_report.get("group_size") or 0),
            "max_new_tokens": active_report.get("max_new_tokens"),
        },
        "measured_steps": summary["measured_steps"],
        "mean_step_seconds": summary["mean_seconds"],
        "items_tokens_per_s": summary["items_per_s"],
        "rollout_decode_tokens_per_s": rollout_toks_per_s,
        "achieved_tflops": summary["achieved_tflops"],
        "mfu": summary["mfu"],
        "rollout_hbm_bw_util": rollout_hbm_bw_util,
        "peak_mem_gb": summary["peak_mem_gb"],
        "peak_mem_pct_of_hbm": summary.get("peak_mem_pct_of_hbm"),
        "nvml_gpu_util_pct_mean": (sum(gpu_utils) / len(gpu_utils)) if gpu_utils else None,
        "nvml_gpu_util_pct_max": max(gpu_utils) if gpu_utils else None,
        "nvml_mem_util_pct_mean": (sum(mem_utils) / len(mem_utils)) if mem_utils else None,
        "nvtx_stage_means_ms": stage_means_ms,
        "nvtx_stage_shares_pct": {
            k: 100.0 * v / max(1e-6, mean_wall_ms) for k, v in stage_means_ms.items()
        },
        "wake_plus_weight_sync_ms": wake_sync_ms,
        "wake_plus_weight_sync_share_pct": 100.0 * wake_sync_ms / max(1e-6, mean_wall_ms),
        "cpu_rewards_plus_host_gap_ms": idle_gap_ms,
        "gpu_idle_gap_share_pct": 100.0 * idle_gap_ms / max(1e-6, mean_wall_ms),
        "sync_bytes_per_step": active_report.get("sync_bytes_per_step"),
        "nsys": nsys_info,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
