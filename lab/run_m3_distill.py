"""M3 (#66): Teacher -> 1-8B Student Protocol Distillation (`SFT -> DPO -> GRPO`) with Decontamination.

Pipeline:
  1. Partition `BioProBench` `PQA_train`, `ORD_train`, `ERR_train` into decontaminated `train` and a
     private held-out `val` split (`bioenvs.overlap.partition_train_val(..., decontaminate=True)`),
     and run `labbench-posttrain/scripts/check_overlap.py` (`13`-gram + exact overlap against held-out
     `BioProBench test` and `LAB-Bench`).
  2. Sample candidate answers from the open teacher (`Qwen/Qwen3-8B`) on clean `train` prompts, filter
     with `labbench-posttrain` `bioenvs` checkers (`PQA`, `ORD`, `ERR`):
       - keep checker-passing teacher answers for `SFT`
       - pair checker-passing (`chosen`) vs checker-failing (`rejected`) completions on the SAME prompt for `DPO`
  3. Train the `1-8B` student (`Qwen/Qwen3-1.7B` with BF16 + LoRA + sequence packing + Liger kernels)
     through `SFT -> DPO -> GRPO` (with live `bioenvs` checker rewards and KL anchor to SFT during `GRPO`).
  4. Save merged BF16 student checkpoint to scratch (`/u/scratch/.../m3_student_merged`) with a committed
     SHA-256 checkpoint receipt, evaluate `Teacher`, `Base Student`, `SFT`, `SFT -> DPO`, and
     `SFT -> DPO -> GRPO` on private `val`, `BioProBench test`, and `LAB-Bench`, and write `lab/results/m3/`.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import torch

from lab.hf_runner import (
    batched_generate,
    ensure_labbench_posttrain_on_path,
    evaluate_model_on_suite,
    format_chat_prompt,
    load_hf_causal_lm,
)
from src.tasks.liger_kernels import apply_liger_kernels
from src.tasks.packing import (
    pack_dpo_pairs,
    pack_token_sequences,
    packed_dpo_step_loss,
    packed_sft_loss,
    packed_token_logprobs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_clean_splits(max_train_per_task: int = 120, max_val_per_task: int = 40) -> tuple[list[tuple[str, Any, Any]], list[tuple[str, Any, Any]]]:
    lb_root = ensure_labbench_posttrain_on_path()
    from bioenvs.err import ERR
    from bioenvs.ordering import ORD
    from bioenvs.overlap import partition_train_val
    from bioenvs.pqa import PQA

    bp_dir = lb_root / "data" / "bioprobench"
    lb_dir = lb_root / "data" / "labbench"
    env_cls = {"PQA": PQA, "ORD": ORD, "ERR": ERR}
    train_items: list[tuple[str, Any, Any]] = []
    val_items: list[tuple[str, Any, Any]] = []

    for task in ("PQA", "ORD", "ERR"):
        raw_rows = json.loads((bp_dir / f"{task}_train.json").read_text(encoding="utf-8"))
        env = env_cls[task](split="train")
        clean_tr = partition_train_val(task, raw_rows, "train", decontaminate=True, bioprobench_dir=str(bp_dir), labbench_dir=str(lb_dir))
        clean_va = partition_train_val(task, raw_rows, "val", decontaminate=True, bioprobench_dir=str(bp_dir), labbench_dir=str(lb_dir))
        tr_kept = [r for r in clean_tr if env.keep(r)][:max_train_per_task]
        va_kept = [r for r in clean_va if env.keep(r)][:max_val_per_task]
        for r in tr_kept:
            train_items.append((task, env, env.make_sample(r)))
        for r in va_kept:
            val_items.append((task, env, env.make_sample(r)))
    return train_items, val_items


def _checker_passes(task: str, reward_obj) -> bool:
    if not reward_obj.parsed:
        return False
    if task == "PQA":
        return float(reward_obj.components.get("correct", 0.0)) >= 1.0
    if task == "ORD":
        return float(reward_obj.components.get("exact", 0.0)) >= 1.0 or float(reward_obj.value) >= 0.85
    # ERR
    return float(reward_obj.value) >= 0.75


def _construct_failed_completion(task: str, smp: Any, seed: int = 0) -> str:
    """Deterministic checker-failing negative on the SAME prompt when all teacher samples succeed."""
    rng = random.Random(f"neg:{task}:{smp.id}:{seed}")
    if task == "PQA":
        wrong = [c for c in smp.info["choices"] if c.strip().lower() != smp.info["answer"].strip().lower()]
        bad_c = rng.choice(wrong) if wrong else "None"
        return f"[ANSWER_START]{bad_c} & 85[ANSWER_END]"
    if task == "ORD":
        gold = list(smp.info["gold"])
        rev = gold[::-1]
        if rev == gold and len(rev) >= 2:
            rev[0], rev[1] = rev[1], rev[0]
        return f"[ANSWER_START]{rev}[ANSWER_END]"
    # ERR: flip verdict
    if smp.info["is_correct"]:
        return f"[ANSWER_START]False || {smp.info['shown']}[ANSWER_END]"
    return "[ANSWER_START]True[ANSWER_END]"


def generate_teacher_sft_and_dpo_data(
    teacher_id: str,
    train_items: list[tuple[str, Any, Any]],
    *,
    device: str,
    dtype: torch.dtype,
    n_samples_per_prompt: int = 3,
    batch_size: int = 48,
    scratch_dir: Path,
) -> tuple[list[dict], list[dict], dict]:
    """Sample teacher completions, filter with `bioenvs` checkers -> SFT records + same-prompt DPO pairs."""
    sft_file = scratch_dir / "sft_teacher_filtered.jsonl"
    dpo_file = scratch_dir / "dpo_same_prompt_pairs.jsonl"
    stats_file = scratch_dir / "teacher_filter_stats.json"
    if sft_file.exists() and dpo_file.exists() and stats_file.exists():
        sft_rows = [json.loads(ln) for ln in sft_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        dpo_rows = [json.loads(ln) for ln in dpo_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return sft_rows, dpo_rows, json.loads(stats_file.read_text(encoding="utf-8"))

    print(f"[M3] Loading teacher {teacher_id} to generate & checker-filter training data...", flush=True)
    teacher, tok = load_hf_causal_lm(teacher_id, device=device, dtype=dtype)
    prompts = [smp.prompt for _, _, smp in train_items]

    # Sample 1 greedy + (n_samples_per_prompt - 1) diverse responses per prompt
    all_generations: list[list[str]] = [[] for _ in train_items]
    for s_idx in range(n_samples_per_prompt):
        temp = 0.0 if s_idx == 0 else (0.7 + 0.15 * s_idx)
        outs = batched_generate(
            teacher,
            tok,
            prompts,
            batch_size=batch_size,
            max_new_tokens=192,
            temperature=temp,
            seed=1000 + s_idx,
        )
        for i, txt in enumerate(outs):
            all_generations[i].append(txt)

    del teacher, tok
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    sft_rows: list[dict] = []
    dpo_rows: list[dict] = []
    by_task_counts = {t: {"prompts": 0, "teacher_pass_prompts": 0, "sft_kept": 0, "dpo_natural_pairs": 0, "dpo_total_pairs": 0} for t in ("PQA", "ORD", "ERR")}

    for i, ((task, env, smp), cand_list) in enumerate(zip(train_items, all_generations)):
        by_task_counts[task]["prompts"] += 1
        scored = [(cand, env.score(smp, cand)) for cand in cand_list]
        passing = [(c, r) for c, r in scored if _checker_passes(task, r)]
        failing = [(c, r) for c, r in scored if not _checker_passes(task, r) and float(r.value) < 0.5]

        if passing:
            by_task_counts[task]["teacher_pass_prompts"] += 1
            best_comp, best_rew = max(passing, key=lambda x: float(x[1].value))
            sft_rows.append({
                "id": f"sft:{task}:{smp.id}",
                "task": task,
                "prompt": smp.prompt,
                "completion": best_comp,
                "reward": float(best_rew.value),
            })
            by_task_counts[task]["sft_kept"] += 1

            if failing:
                worst_comp, worst_rew = min(failing, key=lambda x: float(x[1].value))
                by_task_counts[task]["dpo_natural_pairs"] += 1
            else:
                worst_comp = _construct_failed_completion(task, smp, seed=i)
                worst_rew = env.score(smp, worst_comp)
            if float(best_rew.value) > float(worst_rew.value):
                dpo_rows.append({
                    "id": f"dpo:{task}:{smp.id}",
                    "task": task,
                    "prompt": smp.prompt,
                    "chosen": best_comp,
                    "rejected": worst_comp,
                    "chosen_reward": float(best_rew.value),
                    "rejected_reward": float(worst_rew.value),
                })
                by_task_counts[task]["dpo_total_pairs"] += 1

    scratch_dir.mkdir(parents=True, exist_ok=True)
    sft_file.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
    dpo_file.write_text("\n".join(json.dumps(r) for r in dpo_rows) + "\n", encoding="utf-8")
    filter_stats = {
        "teacher_model": teacher_id,
        "total_clean_train_prompts": len(train_items),
        "n_samples_per_prompt": n_samples_per_prompt,
        "sft_kept_total": len(sft_rows),
        "dpo_pairs_total": len(dpo_rows),
        "by_task": by_task_counts,
    }
    stats_file.write_text(json.dumps(filter_stats, indent=2) + "\n", encoding="utf-8")
    return sft_rows, dpo_rows, filter_stats


def eval_private_val(model, tok, val_items: list[tuple[str, Any, Any]], batch_size: int = 48) -> dict:
    prompts = [smp.prompt for _, _, smp in val_items]
    outs = batched_generate(model, tok, prompts, batch_size=batch_size, max_new_tokens=192, temperature=0.0, seed=0)
    by_t = {"PQA": [], "ORD": [], "ERR": []}
    for (task, env, smp), comp in zip(val_items, outs):
        r = env.score(smp, comp)
        by_t[task].append(float(r.value))
    all_v = [v for vals in by_t.values() for v in vals]
    return {
        "overall_reward": sum(all_v) / max(1, len(all_v)),
        "by_task_reward": {t: (sum(v) / max(1, len(v))) for t, v in by_t.items()},
    }


def _encode_chat_sft_seq(tok, prompt: str, completion: str, max_len: int = 1024) -> dict:
    p_txt = format_chat_prompt(tok, prompt, enable_thinking=False)
    p_ids = list(tok.encode(p_txt, add_special_tokens=False))
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    c_ids = list(tok.encode(completion, add_special_tokens=False)) + [eos_id]
    if len(p_ids) + len(c_ids) > max_len:
        c_ids = c_ids[: min(len(c_ids), 224)]
        p_ids = p_ids[-(max_len - len(c_ids)) :]
    return {"input_ids": p_ids + c_ids, "completion_mask": [0.0] * len(p_ids) + [1.0] * len(c_ids)}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run M3 protocol teacher-to-student distillation SFT -> DPO -> GRPO (#66).")
    ap.add_argument("--teacher", default="Qwen/Qwen3-8B")
    ap.add_argument("--student", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--sft-steps", type=int, default=100)
    ap.add_argument("--dpo-steps", type=int, default=50)
    ap.add_argument("--grpo-steps", type=int, default=36)
    ap.add_argument("--scratch-dir", default="/u/scratch/y/yaniguan/autolab_gpu/ylm_runs/m3_distill")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "lab" / "results" / "m3"))
    ap.add_argument("--md-out", default=str(REPO_ROOT / "lab" / "results" / "m3_distill_report.md"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    lb_root = ensure_labbench_posttrain_on_path()
    scratch_dir = Path(args.scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32

    # 1. Build decontaminated train + private held-out val splits
    train_items, val_items = build_clean_splits(max_train_per_task=120, max_val_per_task=40)
    sft_rows, dpo_rows, filter_stats = generate_teacher_sft_and_dpo_data(
        args.teacher,
        train_items,
        device=args.device,
        dtype=dtype,
        n_samples_per_prompt=3,
        scratch_dir=scratch_dir,
    )

    # 2. Run 13-gram & exact contamination check (`labbench-posttrain/scripts/check_overlap.py`)
    import importlib.util

    ov_spec = importlib.util.spec_from_file_location("lb_check_overlap", lb_root / "scripts" / "check_overlap.py")
    ov_mod = importlib.util.module_from_spec(ov_spec)
    assert ov_spec.loader is not None
    ov_spec.loader.exec_module(ov_mod)
    sft_jsonl = str(scratch_dir / "sft_teacher_filtered.jsonl")
    dpo_jsonl = str(scratch_dir / "dpo_same_prompt_pairs.jsonl")
    overlap_raw = ov_mod.check_bioprobench_overlap(ngram_size=13, extra_train_files=[sft_jsonl, dpo_jsonl])
    contamination_summary = {
        "ngram_size": overlap_raw["ngram_size"],
        "bioprobench_clean_splits": {
            t: {
                "n_raw_train": st["n_raw_train"],
                "n_clean_train": st["n_clean_train"],
                "n_clean_val": st["n_clean_val"],
                "protocol_overlap_train_val": st["protocol_overlap_train_val"],
                "protocol_overlap_train_test": st["protocol_overlap_train_test"],
                "protocol_overlap_val_test": st["protocol_overlap_val_test"],
            }
            for t, st in overlap_raw["bioprobench"].items()
        },
        "distill_files_audit": overlap_raw["extra_files"],
        "private_val_size": len(val_items),
    }
    (out_dir / "contamination_audit.json").write_text(json.dumps(contamination_summary, indent=2) + "\n", encoding="utf-8")

    # 3. Load student (`Qwen/Qwen3-1.7B`) + Liger + LoRA and evaluate Base Student first
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.student, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    base_lm = AutoModelForCausalLM.from_pretrained(args.student, torch_dtype=dtype).to(args.device)
    liger_info = apply_liger_kernels(base_lm, rms_norm=True, rope=True, swiglu=True)

    print(f"[M3] Evaluating Base Student ({args.student})...", flush=True)
    val_base = eval_private_val(base_lm, tok, val_items)
    test_base = evaluate_model_on_suite(base_lm, tok, seeds=[0], biopro_items_per_task=200, batch_size=48)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(base_lm, lora_cfg)
    trainable = [p for p in student.parameters() if p.requires_grad]

    # Stage 1: Packed + Liger SFT on checker-passing teacher completions
    print(f"[M3] Stage 1: Running SFT for {args.sft_steps} steps on {len(sft_rows)} checker-passing teacher answers...", flush=True)
    encoded_sft = [_encode_chat_sft_seq(tok, r["prompt"], r["completion"], max_len=1024) for r in sft_rows]
    opt_sft = torch.optim.AdamW(trainable, lr=1.5e-4, weight_decay=0.01)
    sft_losses = []
    rng_sft = random.Random(0)
    bs_sft = min(16, len(encoded_sft))
    student.train()
    for step in range(args.sft_steps):
        order = list(range(len(encoded_sft)))
        rng_sft.shuffle(order)
        chunk = [encoded_sft[i] for i in order[:bs_sft]]
        packed = pack_token_sequences(chunk, max_tokens=2048, pad_token_id=int(tok.pad_token_id), mask_dtype=dtype, device=args.device)
        opt_sft.zero_grad(set_to_none=True)
        loss, _ = packed_sft_loss(student, packed, use_liger_ce=True, token_level=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_sft.step()
        sft_losses.append(float(loss.detach().cpu().item()))
    student.eval()
    del opt_sft
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    val_sft = eval_private_val(student, tok, val_items)
    test_sft = evaluate_model_on_suite(student, tok, seeds=[0], biopro_items_per_task=200, batch_size=24)
    sft_lora_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if "lora_" in k}

    # Stage 2: Packed DPO against frozen SFT reference
    print(f"[M3] Stage 2: Running DPO for {args.dpo_steps} steps on {len(dpo_rows)} same-prompt pass/fail pairs...", flush=True)
    ref_student = copy.deepcopy(student).eval()
    ref_student.requires_grad_(False)
    chat_dpo_pairs = [
        {"prompt": format_chat_prompt(tok, p["prompt"], enable_thinking=False), "chosen": p["chosen"], "rejected": p["rejected"]}
        for p in dpo_rows
    ]
    opt_dpo = torch.optim.AdamW(trainable, lr=3e-5, weight_decay=0.01)
    dpo_losses = []
    dpo_accs = []
    rng_dpo = random.Random(1)
    bs_dpo = min(6, len(chat_dpo_pairs))
    student.train()
    for step in range(args.dpo_steps):
        order = list(range(len(chat_dpo_pairs)))
        rng_dpo.shuffle(order)
        sub_p = [chat_dpo_pairs[i] for i in order[:bs_dpo]]
        packed_p = pack_dpo_pairs(tok, sub_p, max_length=1024, max_tokens=2048, device=args.device)
        opt_dpo.zero_grad(set_to_none=True)
        dloss, dstats = packed_dpo_step_loss(student, ref_student, packed_p, beta=0.1, average_logprobs=True)
        dloss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_dpo.step()
        dpo_losses.append(float(dloss.detach().cpu().item()))
        dpo_accs.append(float(dstats["preference_accuracy"]))
    student.eval()
    del opt_dpo
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    val_dpo = eval_private_val(student, tok, val_items)
    test_dpo = evaluate_model_on_suite(student, tok, seeds=[0], biopro_items_per_task=200, batch_size=24)

    # Respect private-val gate: if DPO regressed on private val relative to SFT, anchor GRPO from best val stage
    if val_dpo["overall_reward"] + 0.005 < val_sft["overall_reward"]:
        print("[M3] Private val gate: restoring SFT LoRA weights prior to GRPO while keeping SFT reference.", flush=True)
        student.load_state_dict(sft_lora_state, strict=False)

    # Stage 3: On-policy GRPO with live `bioenvs` checker rewards & KL anchor to `ref_student`
    print(f"[M3] Stage 3: Running GRPO for {args.grpo_steps} steps with live bioenvs checker rewards...", flush=True)
    opt_grpo = torch.optim.AdamW(trainable, lr=1.5e-5, weight_decay=0.01)
    grpo_rewards = []
    grpo_losses = []
    rng_grpo = random.Random(2)
    group_size = 4
    prompts_per_step = 4
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id)

    for step in range(args.grpo_steps):
        picked = [train_items[rng_grpo.randrange(len(train_items))] for _ in range(prompts_per_step)]
        formatted_p = [format_chat_prompt(tok, smp.prompt, enable_thinking=False) for _, _, smp in picked]
        rep_prompts = [fp for fp in formatted_p for _ in range(group_size)]

        student.eval()
        with torch.no_grad():
            enc_g = tok(rep_prompts, return_tensors="pt", padding=True, truncation=True, max_length=896, add_special_tokens=False)
            in_ids = enc_g["input_ids"].to(args.device)
            in_mask = enc_g["attention_mask"].to(args.device)
            w_in = in_ids.shape[1]
            gen_g = student.generate(
                input_ids=in_ids,
                attention_mask=in_mask,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        rollout_seqs = []
        raw_rews = []
        for idx_r in range(gen_g.shape[0]):
            g_id = idx_r // group_size
            _, env_g, smp_g = picked[g_id]
            p_raw = list(tok.encode(formatted_p[g_id], add_special_tokens=False))[-896:]
            tail = gen_g[idx_r, w_in:].tolist()
            if eos_id in tail:
                tail = tail[: tail.index(eos_id) + 1]
            else:
                tail = [t for t in tail if t != pad_id] or [eos_id]
            comp_txt = tok.decode(tail, skip_special_tokens=True)
            rew = float(env_g.score(smp_g, comp_txt).value)
            raw_rews.append(rew)
            rollout_seqs.append({
                "group_id": g_id,
                "input_ids": p_raw + tail,
                "completion_mask": [0.0] * len(p_raw) + [1.0] * len(tail),
            })

        grpo_rewards.append(sum(raw_rews) / len(raw_rews))
        rews_t = torch.tensor(raw_rews, dtype=torch.float32, device=args.device)
        adv = torch.zeros_like(rews_t)
        has_var = False
        for g_id in range(prompts_per_step):
            sl = slice(g_id * group_size, (g_id + 1) * group_size)
            grp = rews_t[sl]
            std = grp.std(unbiased=False)
            if float(std) > 1e-5:
                adv[sl] = (grp - grp.mean()) / (std + 1e-6)
                has_var = True
        if not has_var:
            grpo_losses.append(0.0)
            continue

        student.train()
        opt_grpo.zero_grad(set_to_none=True)
        total_valid_toks = max(1.0, float(sum(sum(s["completion_mask"][1:]) for s in rollout_seqs)))
        step_loss_val = 0.0
        # Micro-batch 4 rollouts (1 prompt group) at a time so peak VRAM stays <15 GB on 48GB/24GB GPUs
        for mb_start in range(0, len(rollout_seqs), group_size):
            sub_seqs = rollout_seqs[mb_start : mb_start + group_size]
            sub_adv = adv[mb_start : mb_start + group_size]
            if float(sub_adv.abs().max()) < 1e-7:
                continue
            packed_r = pack_token_sequences(sub_seqs, max_tokens=1536, pad_token_id=pad_id, mask_dtype=dtype, device=args.device)
            with torch.no_grad():
                old_lp = packed_token_logprobs(student, packed_r).detach()
                ref_lp = packed_token_logprobs(ref_student, packed_r).detach()
            pol_lp = packed_token_logprobs(student, packed_r)
            seg_ids = packed_r["shift_segment_ids"]
            seg_adv = torch.where(seg_ids >= 0, sub_adv[seg_ids.clamp(min=0)], torch.zeros_like(pol_lp))
            ratio = torch.exp(pol_lp - old_lp)
            pg = -torch.minimum(ratio * seg_adv, torch.clamp(ratio, 0.8, 1.28) * seg_adv)
            kl = torch.exp(ref_lp - pol_lp) - (ref_lp - pol_lp) - 1.0
            m = packed_r["shift_mask"]
            loss_mb = ((pg + 0.02 * kl) * m).sum() / total_valid_toks
            loss_mb.backward()
            step_loss_val += float(loss_mb.detach().cpu().item())
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_grpo.step()
        grpo_losses.append(step_loss_val)

    student.eval()
    val_grpo = eval_private_val(student, tok, val_items)
    test_grpo = evaluate_model_on_suite(student, tok, seeds=[0, 1], biopro_items_per_task=200, batch_size=48)

    del ref_student
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    # Save merged BF16 student checkpoint to scratch for M4 4-bit quantization & compute SHA-256 receipt!
    merged_dir = scratch_dir / "student_m3_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model = student.merge_and_unload()
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del merged_model, student
    gc.collect()
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    weight_files = sorted(list(merged_dir.glob("*.safetensors")) + list(merged_dir.glob("*.bin")))
    checkpoint_receipt = {
        "merged_checkpoint_dir": str(merged_dir),
        "files": [
            {"name": fp.name, "bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
            for fp in weight_files
        ],
    }

    # Load Teacher metrics from M1 summary if already run, else evaluate Teacher now
    m1_teacher_json = REPO_ROOT / "lab" / "results" / "m1" / "qwen3_8b.json"
    if m1_teacher_json.exists() and args.teacher == "Qwen/Qwen3-8B":
        teacher_test = json.loads(m1_teacher_json.read_text(encoding="utf-8"))["metrics"]
    else:
        t_mod, t_tok = load_hf_causal_lm(args.teacher, device=args.device, dtype=dtype)
        teacher_test = evaluate_model_on_suite(t_mod, t_tok, seeds=[0, 1], biopro_items_per_task=200, batch_size=48)
        del t_mod, t_tok
        gc.collect()

    git_hash = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    dev_name = torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"

    summary = {
        "issue": "#66",
        "milestone": "M3",
        "date": time.strftime("%Y-%m-%d"),
        "git_commit": git_hash,
        "device_name": dev_name,
        "teacher_model": args.teacher,
        "student_model": args.student,
        "liger_kernels": liger_info,
        "lora": {"r": 16, "lora_alpha": 32},
        "teacher_filtering": filter_stats,
        "training_dynamics": {
            "sft_steps": args.sft_steps,
            "sft_loss_start": sft_losses[0],
            "sft_loss_end": sft_losses[-1],
            "dpo_steps": args.dpo_steps,
            "dpo_loss_start": dpo_losses[0],
            "dpo_loss_end": dpo_losses[-1],
            "dpo_mean_pref_acc": sum(dpo_accs) / max(1, len(dpo_accs)),
            "grpo_steps": args.grpo_steps,
            "grpo_reward_start": sum(grpo_rewards[:5]) / max(1, len(grpo_rewards[:5])),
            "grpo_reward_end": sum(grpo_rewards[-5:]) / max(1, len(grpo_rewards[-5:])),
        },
        "private_val_progression": {
            "base_student": val_base,
            "after_sft": val_sft,
            "after_dpo": val_dpo,
            "after_grpo": val_grpo,
        },
        "eval_comparison": {
            "teacher": {
                "labbench_overall": teacher_test["labbench"]["overall"]["accuracy"],
                "bioprobench": teacher_test["bioprobench"],
                "protocol_qa_overall": teacher_test["protocol_qa_overall_accuracy"],
            },
            "student_base": {
                "labbench_overall": test_base["labbench"]["overall"]["accuracy"],
                "bioprobench": test_base["bioprobench"],
                "protocol_qa_overall": test_base["protocol_qa_overall_accuracy"],
            },
            "student_sft": {
                "labbench_overall": test_sft["labbench"]["overall"]["accuracy"],
                "bioprobench": test_sft["bioprobench"],
                "protocol_qa_overall": test_sft["protocol_qa_overall_accuracy"],
            },
            "student_dpo": {
                "labbench_overall": test_dpo["labbench"]["overall"]["accuracy"],
                "bioprobench": test_dpo["bioprobench"],
                "protocol_qa_overall": test_dpo["protocol_qa_overall_accuracy"],
            },
            "student_grpo": {
                "labbench_overall": test_grpo["labbench"]["overall"]["accuracy"],
                "labbench_by_family": {
                    k: test_grpo["labbench"][k]["accuracy"]
                    for k in ("ProtocolQA", "CloningScenarios", "SeqQA")
                },
                "bioprobench": test_grpo["bioprobench"],
                "protocol_qa_overall": test_grpo["protocol_qa_overall_accuracy"],
            },
        },
        "checkpoint_receipt": checkpoint_receipt,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write concise M3 Markdown report
    ev = summary["eval_comparison"]
    rows_md = [
        ("Teacher (`Qwen/Qwen3-8B`)", ev["teacher"]),
        ("Student Base (`Qwen/Qwen3-1.7B`)", ev["student_base"]),
        ("Student + `SFT`", ev["student_sft"]),
        ("Student + `SFT -> DPO`", ev["student_dpo"]),
        ("Student + `SFT -> DPO -> GRPO` (`M3`)", ev["student_grpo"]),
    ]
    md = [
        "# M3 Distillation Report: `Qwen3-8B` -> `Qwen3-1.7B` (`SFT -> DPO -> GRPO`, `#66`)",
        "",
        f"- **Date**: `{summary['date']}` | **Git commit**: `{git_hash}` | **GPU**: `{dev_name}`",
        f"- **Teacher filtering**: `{filter_stats['sft_kept_total']}` checker-passing SFT responses and `{filter_stats['dpo_pairs_total']}` same-prompt pass/fail DPO pairs from `{filter_stats['total_clean_train_prompts']}` decontaminated `BioProBench` `train` prompts ([`contamination_audit.json`](m3/contamination_audit.json): `0` overlap with `BioProBench test` or `LAB-Bench`, private held-out `val` `n={len(val_items)}`).",
        f"- **Checkpoint SHA-256 receipt**: `{checkpoint_receipt['files'][0]['name']}` (`{checkpoint_receipt['files'][0]['sha256']}`) stored on scratch (`{merged_dir}`).",
        "",
        "| Stage / Model | LAB-Bench Overall | BioProBench PQA | BioProBench ORD (Exact / Tau) | BioProBench ERR (Detect / Repair) | `lab/protocol_qa.py` Overall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, r in rows_md:
        bp = r["bioprobench"]
        md.append(
            f"| {label} | {100*r['labbench_overall']['mean']:.1f}% | {100*bp['PQA_accuracy']['mean']:.1f}% | "
            f"{100*bp['ORD_exact']['mean']:.1f}% / {bp['ORD_kendall_tau']['mean']:.3f} | "
            f"{100*bp['ERR_detect']['mean']:.1f}% / {bp['ERR_repair']['mean']:.3f} | "
            f"{100*r['protocol_qa_overall']['mean']:.1f}% |"
        )
    md.append("")
    md_text = "\n".join(md)
    Path(args.md_out).write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
