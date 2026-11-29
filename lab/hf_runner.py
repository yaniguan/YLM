"""Shared HuggingFace batched generation and `labbench-posttrain` <-> `lab/protocol_qa.py` bridge."""
from __future__ import annotations

import json
import os
import random
import re
import string
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from lab import protocol_qa as pqa

LETTERS = string.ascii_uppercase


def ensure_labbench_posttrain_on_path() -> Path:
    candidates = [
        os.environ.get("LABBENCH_POSTTRAIN_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "labbench-posttrain"),
        "/u/scratch/y/yaniguan/autolab_gpu/repos/labbench-posttrain",
    ]
    for cand in candidates:
        if cand and (Path(cand) / "labeval" / "data.py").exists():
            if cand not in sys.path:
                sys.path.insert(0, cand)
            return Path(cand)
    raise FileNotFoundError(
        "Could not locate sibling `labbench-posttrain` repo; set LABBENCH_POSTTRAIN_ROOT."
    )


def ensure_wignerflow_on_path() -> Optional[Path]:
    candidates = [
        os.environ.get("WIGNERFLOW_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "WignerFlow"),
        "/u/scratch/y/yaniguan/autolab_gpu/repos/WignerFlow",
    ]
    for cand in candidates:
        if cand and (Path(cand) / "lab" / "surrogate_query.py").exists():
            if cand not in sys.path:
                sys.path.insert(0, cand)
            return Path(cand)
    return None


def ensure_ouroboros_on_path() -> Optional[Path]:
    candidates = [
        os.environ.get("OUROBOROS_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "ouroboros-ocsr"),
        "/u/scratch/y/yaniguan/autolab_gpu/repos/ouroboros-ocsr",
    ]
    for cand in candidates:
        if cand and (Path(cand) / "lab" / "molecule_context.py").exists():
            if cand not in sys.path:
                sys.path.insert(0, cand)
            return Path(cand)
    return None


def format_chat_prompt(tokenizer, user_text: str, system_text: Optional[str] = None, *, enable_thinking: bool = False) -> str:
    """Render a single-turn instruction prompt cleanly across Qwen3 (`enable_thinking=False`) and Qwen2.5."""
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    return (f"{system_text}\n\n" if system_text else "") + user_text + "\nAnswer:"


def load_hf_causal_lm(
    model_id_or_path: str,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    quantize_4bit: bool = False,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id_or_path, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    if quantize_4bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        dev_map = {"": 0} if device.startswith("cuda") else {"": device}
        model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            quantization_config=qcfg,
            device_map=dev_map,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id_or_path, torch_dtype=dtype).to(device)
    model.eval()
    return model, tok


@torch.no_grad()
def batched_generate(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    batch_size: int = 32,
    max_input_tokens: int = 1536,
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    seed: int = 0,
    enable_thinking: bool = False,
    system_text: Optional[str] = None,
) -> list[str]:
    """Left-padded batched generation with deterministic seeding."""
    if not prompts:
        return []
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    eos_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    formatted = [
        format_chat_prompt(tokenizer, p, system_text=system_text, enable_thinking=enable_thinking)
        for p in prompts
    ]
    do_sample = bool(temperature and float(temperature) > 1e-6)
    gen_kw: dict[str, Any] = (
        {"do_sample": True, "temperature": float(temperature), "top_p": 0.95}
        if do_sample
        else {"do_sample": False}
    )

    n_params = sum(p.numel() for p in model.parameters())
    eff_bs = min(int(batch_size), 12) if (dev.type == "cuda" and n_params > 5_000_000_000) else min(int(batch_size), 24) if (dev.type == "cuda" and n_params > 2_500_000_000) else int(batch_size)
    outputs: list[str] = []
    for start in range(0, len(formatted), eff_bs):
        chunk = formatted[start : start + eff_bs]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"].to(dev)
        attn_mask = enc["attention_mask"].to(dev)
        in_width = input_ids.shape[1]
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
            **gen_kw,
        )
        for row_i in range(gen.shape[0]):
            tail = gen[row_i, in_width:].tolist()
            txt = tokenizer.decode(tail, skip_special_tokens=True)
            # Strip empty/residual <think>...</think> wrapper if present
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            outputs.append(txt)
    return outputs


_LABBENCH_FALLBACK_LETTER = re.compile(
    r"(?:answer\s*(?:is|:)\s*\(?([A-Z])\)?|^\s*\(?([A-Z])\)?\s*$)", re.I | re.M
)


def parse_labbench_letter(text: str, n_choices: int) -> Optional[str]:
    """Parse `[ANSWER]X[/ANSWER]` (primary `labeval.run.parse`) with clean single-letter fallback."""
    ensure_labbench_posttrain_on_path()
    from labeval.run import parse as labeval_parse

    picked = labeval_parse(text, n_choices)
    if picked is not None:
        return picked
    m = _LABBENCH_FALLBACK_LETTER.findall(text or "")
    if m:
        last = m[-1][0] or m[-1][1]
        cand = last.upper()
        if 0 <= (ord(cand) - 65) < n_choices:
            return cand
    return None


def load_bioprobench_eval_set(
    *,
    split: str = "test",
    items_per_task: int = 200,
    seed: int = 0,
) -> dict[str, list[Any]]:
    """Load deterministic stratified `PQA`, `ORD`, `ERR` `bioenvs` samples."""
    ensure_labbench_posttrain_on_path()
    from bioenvs.err import ERR
    from bioenvs.ordering import ORD
    from bioenvs.pqa import PQA

    envs = {"PQA": PQA(split=split), "ORD": ORD(split=split), "ERR": ERR(split=split)}
    selected: dict[str, list[Any]] = {}
    for task_name, env in envs.items():
        all_samples = [env.sample(i) for i in range(len(env))]
        rng = random.Random(f"bioprobench:{split}:{task_name}:{seed}")
        order = list(range(len(all_samples)))
        rng.shuffle(order)
        keep_idx = sorted(order[: min(items_per_task, len(all_samples))])
        selected[task_name] = [(env, all_samples[i]) for i in keep_idx]
    return selected


def export_and_score_protocol_qa(
    labbench_items: Sequence[Any],
    labbench_preds: Sequence[Optional[str]],
    biopro_samples: dict[str, list[Any]],
    biopro_completions: dict[str, list[str]],
    *,
    export_items_path: Optional[Path] = None,
    export_preds_path: Optional[Path] = None,
) -> dict:
    """Convert LAB-Bench + BioProBench runs into `lab/protocol_qa.py` JSONL schema and score them."""
    ensure_labbench_posttrain_on_path()
    from bioenvs.base import extract_answer
    from bioenvs.err import parse as err_parse
    from bioenvs.pqa import _norm as pqa_norm, parse as pqa_parse

    pqa_items: list[dict] = []
    pqa_preds: list[dict] = []

    # 1. LAB-Bench MCQ items
    for it, pred_letter in zip(labbench_items, labbench_preds):
        plain_choices = [re.sub(r"^\([A-Z]\)\s*", "", c) for c in it.choices]
        item_id = f"labbench:{it.family}:{it.id}"
        pqa_items.append({
            "id": item_id,
            "task": "mcq",
            "question": it.prompt_question,
            "choices": plain_choices,
            "answer": it.answer,
        })
        pqa_preds.append({"id": item_id, "pred": pred_letter})

    # 2. BioProBench PQA -> mcq
    for (_, smp), comp in zip(biopro_samples.get("PQA", []), biopro_completions.get("PQA", [])):
        choices = list(smp.info["choices"])
        norm_map = {pqa_norm(c): i for i, c in enumerate(choices)}
        gold_i = norm_map.get(pqa_norm(smp.info["answer"]), 0)
        gold_letter = LETTERS[gold_i]
        ans_span = extract_answer(comp)
        pick_text, _ = pqa_parse(ans_span, choices) if ans_span is not None else (None, None)
        pred_i = norm_map.get(pqa_norm(pick_text)) if pick_text is not None else None
        pred_letter = LETTERS[pred_i] if pred_i is not None else None
        item_id = f"bioprobench:PQA:{smp.id}"
        pqa_items.append({
            "id": item_id,
            "task": "mcq",
            "question": smp.prompt,
            "choices": choices,
            "answer": gold_letter,
        })
        pqa_preds.append({"id": item_id, "pred": pred_letter})

    # 3. BioProBench ORD -> order
    import ast
    for (_, smp), comp in zip(biopro_samples.get("ORD", []), biopro_completions.get("ORD", [])):
        gold_seq = [f"s{x}" for x in smp.info["gold"]]
        ans_span = extract_answer(comp)
        pred_seq = None
        if ans_span is not None and "#" not in ans_span:
            try:
                parsed_list = ast.literal_eval(ans_span)
                if isinstance(parsed_list, (list, tuple)) and all(isinstance(x, int) and not isinstance(x, bool) for x in parsed_list):
                    pred_seq = [f"s{x}" for x in parsed_list]
            except Exception:
                pred_seq = None
        item_id = f"bioprobench:ORD:{smp.id}"
        pqa_items.append({
            "id": item_id,
            "task": "order",
            "question": smp.prompt,
            "answer": gold_seq,
        })
        pqa_preds.append({"id": item_id, "pred": pred_seq})

    # 4. BioProBench ERR -> exact ("True" vs "False")
    for (_, smp), comp in zip(biopro_samples.get("ERR", []), biopro_completions.get("ERR", [])):
        gold_verdict = "True" if smp.info["is_correct"] else "False"
        ans_span = extract_answer(comp)
        verdict, _ = err_parse(ans_span) if ans_span is not None else (None, "")
        pred_str = "True" if verdict is True else ("False" if verdict is False else None)
        item_id = f"bioprobench:ERR:{smp.id}"
        pqa_items.append({
            "id": item_id,
            "task": "exact",
            "question": smp.prompt,
            "answer": gold_verdict,
        })
        pqa_preds.append({"id": item_id, "pred": pred_str})

    if export_items_path is not None:
        export_items_path.parent.mkdir(parents=True, exist_ok=True)
        export_items_path.write_text("\n".join(json.dumps(x) for x in pqa_items) + "\n", encoding="utf-8")
    if export_preds_path is not None:
        export_preds_path.parent.mkdir(parents=True, exist_ok=True)
        export_preds_path.write_text("\n".join(json.dumps(x) for x in pqa_preds) + "\n", encoding="utf-8")

    scored = pqa.score(pqa_items, pqa_preds)
    return {k: v for k, v in scored.items() if k != "rows"}


def evaluate_model_on_suite(
    model,
    tokenizer,
    *,
    seeds: Sequence[int] = (0, 1),
    labbench_families: Sequence[str] = ("ProtocolQA", "CloningScenarios", "SeqQA"),
    labbench_limit_per_subset: Optional[int] = None,
    biopro_items_per_task: int = 200,
    batch_size: int = 48,
    max_new_tokens: int = 192,
    export_dir: Optional[Path] = None,
    slug: str = "model",
) -> dict:
    """Evaluate an open causal LM across `seeds` on LAB-Bench and BioProBench test."""
    ensure_labbench_posttrain_on_path()
    from labeval.data import load as load_labbench
    from labeval.run import build_prompt as build_labbench_prompt

    biopro_base = load_bioprobench_eval_set(split="test", items_per_task=biopro_items_per_task, seed=0)
    per_seed = []

    for seed in seeds:
        temp = 0.0 if seed == 0 else 0.2
        lb_items = load_labbench(seed=seed, families=list(labbench_families), limit_per_subset=labbench_limit_per_subset)
        lb_prompts = [str(build_labbench_prompt(it)) for it in lb_items]
        lb_outs = batched_generate(
            model,
            tokenizer,
            lb_prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            seed=seed,
        )
        lb_preds = [parse_labbench_letter(txt, len(it.choices)) for it, txt in zip(lb_items, lb_outs)]

        fam_metrics: dict[str, dict] = {}
        for fam in labbench_families:
            sub = [(it, pr) for it, pr in zip(lb_items, lb_preds) if it.family == fam]
            n = len(sub)
            n_correct = sum(1 for it, pr in sub if pr == it.answer)
            n_attempted = sum(1 for it, pr in sub if pr is not None and pr != it.unsure)
            fam_metrics[fam] = {
                "n": n,
                "correct": n_correct,
                "attempted": n_attempted,
                "accuracy": n_correct / max(1, n),
                "coverage": n_attempted / max(1, n),
                "precision": (n_correct / n_attempted) if n_attempted > 0 else 0.0,
            }
        n_lb = len(lb_items)
        lb_correct = sum(1 for it, pr in zip(lb_items, lb_preds) if pr == it.answer)
        lb_attempted = sum(1 for it, pr in zip(lb_items, lb_preds) if pr is not None and pr != it.unsure)
        fam_metrics["overall"] = {
            "n": n_lb,
            "correct": lb_correct,
            "attempted": lb_attempted,
            "accuracy": lb_correct / max(1, n_lb),
            "coverage": lb_attempted / max(1, n_lb),
            "precision": (lb_correct / lb_attempted) if lb_attempted > 0 else 0.0,
        }

        biopro_outs: dict[str, list[str]] = {}
        biopro_metrics: dict[str, dict] = {}
        for task_name, pairs in biopro_base.items():
            prompts_t = [smp.prompt for _, smp in pairs]
            outs_t = batched_generate(
                model,
                tokenizer,
                prompts_t,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                seed=seed + 100,
            )
            biopro_outs[task_name] = outs_t
            rewards = [env.score(smp, comp) for (env, smp), comp in zip(pairs, outs_t)]
            n_t = len(rewards)
            mean_val = sum(float(r.value) for r in rewards) / max(1, n_t)
            parsed_rate = sum(1 for r in rewards if r.parsed) / max(1, n_t)
            if task_name == "PQA":
                acc = sum(float(r.components.get("correct", 0.0)) for r in rewards) / max(1, n_t)
                biopro_metrics[task_name] = {"n": n_t, "accuracy": acc, "reward_mean": mean_val, "parsed_rate": parsed_rate}
            elif task_name == "ORD":
                exact = sum(float(r.components.get("exact", 0.0)) for r in rewards) / max(1, n_t)
                tau = sum(float(r.components.get("tau", 0.0)) for r in rewards) / max(1, n_t)
                biopro_metrics[task_name] = {"n": n_t, "exact_accuracy": exact, "kendall_tau": tau, "reward_mean": mean_val, "parsed_rate": parsed_rate}
            else:
                detect = sum(float(r.components.get("detect", 0.0)) for r in rewards) / max(1, n_t)
                repairs = [float(r.components["repair"]) for r in rewards if float(r.components.get("repair", -1.0)) >= 0.0]
                biopro_metrics[task_name] = {
                    "n": n_t,
                    "detect_accuracy": detect,
                    "repair_score": (sum(repairs) / len(repairs)) if repairs else 0.0,
                    "reward_mean": mean_val,
                    "parsed_rate": parsed_rate,
                }

        items_out = (export_dir / "protocol_qa_eval_items_seed0.jsonl") if (export_dir and seed == 0) else None
        preds_out = (export_dir / f"preds_{slug}_seed{seed}.jsonl") if export_dir else None
        pqa_scored = export_and_score_protocol_qa(
            lb_items,
            lb_preds,
            biopro_base,
            biopro_outs,
            export_items_path=items_out,
            export_preds_path=preds_out,
        )
        per_seed.append({
            "seed": seed,
            "temperature": temp,
            "labbench": fam_metrics,
            "bioprobench": biopro_metrics,
            "protocol_qa_scorer": pqa_scored,
        })

    def _agg(vals: list[float]) -> dict:
        import numpy as np
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std())}

    summary = {
        "seeds": list(seeds),
        "labbench": {
            k: {
                m: _agg([ps["labbench"][k][m] for ps in per_seed])
                for m in ("accuracy", "coverage", "precision")
            }
            for k in (*labbench_families, "overall")
        },
        "bioprobench": {
            "PQA_accuracy": _agg([ps["bioprobench"]["PQA"]["accuracy"] for ps in per_seed]),
            "ORD_exact": _agg([ps["bioprobench"]["ORD"]["exact_accuracy"] for ps in per_seed]),
            "ORD_kendall_tau": _agg([ps["bioprobench"]["ORD"]["kendall_tau"] for ps in per_seed]),
            "ERR_detect": _agg([ps["bioprobench"]["ERR"]["detect_accuracy"] for ps in per_seed]),
            "ERR_repair": _agg([ps["bioprobench"]["ERR"]["repair_score"] for ps in per_seed]),
            "ERR_reward": _agg([ps["bioprobench"]["ERR"]["reward_mean"] for ps in per_seed]),
        },
        "protocol_qa_overall_accuracy": _agg([ps["protocol_qa_scorer"]["overall"]["accuracy"] for ps in per_seed]),
        "per_seed": per_seed,
    }
    return summary
