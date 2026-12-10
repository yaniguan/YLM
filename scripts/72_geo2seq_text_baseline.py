"""Geo2Seq-style invariant serialization as a text-only force baseline on TensorQA-v0 (issue #137).

Two modes:

  --frame-check   CPU-only check of the canonical frame (src/geo2seq.py) on RDKit-embedded small
                  organic molecules: round-trip serialization error, frame equivariance under
                  random rotations + reflections, and degenerate / planar frame rates.

  (default)       Fine-tune a plain causal LM (Qwen2.5-0.5B via `--lm hf:Qwen/Qwen2.5-0.5B`, or a
                  tiny random GPT-2 with `--lm tiny` for smoke tests) to read
                  `question + Geo2Seq serialization` and emit the queried-atom force as three
                  local-frame components (eV/A). The answer is rotated back to the lab frame with
                  the canonical frame, so it is O(3)-equivariant by construction. Scored on the
                  force items of the 200 `test` / 200 `test_heldout` IDs in
                  `checkpoints/generative_v0/eval_ids.json`, with errors reported separately for
                  frame-degenerate molecules.

This is a new baseline; it does not touch the existing coordinates-as-text runs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.geo2seq import (  # noqa: E402
    canonical_ranks,
    format_vector_answer,
    frame_equivariance_check,
    parse_vector_answer,
    random_o3_matrices,
    rotate_back,
    serialize_geo2seq,
    vector_to_local,
)
from src.tasks.tokenizer import get_tokenizer  # noqa: E402

AU_FORCE_TO_EV_ANG = 51.4220674763
ANG_TO_BOHR = 1.0 / 0.529177210903

# Small QM9-like organic molecules (<= 9 heavy atoms, H/C/N/O/F), including linear and planar cases
FRAME_CHECK_SMILES = [
    "O", "N", "C", "C#N", "CC#N", "C#C", "CO", "CCO", "CC=O", "OC=O", "COC", "CN", "C1CO1", "C1CC1",
    "CC(C)=O", "NCC(=O)O", "FC(F)F", "CC(=O)N", "c1ccoc1", "c1ccccc1", "CC(O)C#N", "OCC1CO1",
    "CC1=CC=CN1", "O=C1CCCO1", "CC(C)(C)O", "N#CC#N", "OCC(O)CO", "CC12CC1C2", "C1=CC=NC=N1", "CCOC(C)=O",
]


def embed_smiles(smiles: str, seed: int = 0) -> tuple[list[int], np.ndarray] | None:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(mol)
    pos = mol.GetConformer().GetPositions() * ANG_TO_BOHR
    return [a.GetAtomicNum() for a in mol.GetAtoms()], pos


def run_frame_check(smiles: list[str], n_transforms: int, decimals: int, seed: int = 0) -> dict:
    rows = []
    for smi in smiles:
        emb = embed_smiles(smi, seed=seed)
        if emb is None:
            continue
        zs, pos = emb
        for q in range(len(zs)):
            r = frame_equivariance_check(zs, pos, q, n_transforms=n_transforms, seed=seed + q, decimals=decimals)
            r.update({"smiles": smi, "query_atom": q, "n_atoms": len(zs)})
            rows.append(r)
    ok = [r for r in rows if not r["degenerate"] and not r["planar"]]
    planar_ok = [r for r in rows if r["planar"] and not r["degenerate"]]

    def _mx(rs, k):
        return float(max(r[k] for r in rs)) if rs else None

    return {
        "status": "MEASURED",
        "script": "scripts/72_geo2seq_text_baseline.py --frame-check",
        "n_molecules": len({r["smiles"] for r in rows}),
        "n_query_pairs": len(rows),
        "n_transforms_per_pair": n_transforms,
        "transforms": "Haar-random rotations, every second one multiplied by -1 (improper reflection)",
        "decimals": decimals,
        "degenerate_rate": round(sum(r["degenerate"] for r in rows) / max(1, len(rows)), 4),
        "planar_rate": round(sum(r["planar"] for r in rows) / max(1, len(rows)), 4),
        "degenerate_smiles": sorted({r["smiles"] for r in rows if r["degenerate"]}),
        "non_degenerate_non_planar": {
            "n": len(ok),
            "max_frame_err": _mx(ok, "frame_err"),
            "max_local_coord_err_bohr": _mx(ok, "local_err"),
            "max_vec_rel_err": _mx(ok, "vec_rel_err"),
            "mean_string_match": round(float(np.mean([r["string_match"] for r in ok])), 4) if ok else None,
        },
        "planar_non_degenerate": {
            "n": len(planar_ok),
            "max_vec_rel_err_rotations": _mx(planar_ok, "vec_rel_err_rotations"),
            "max_vec_rel_err_reflections": _mx(planar_ok, "vec_rel_err_reflections"),
        },
        "max_roundtrip_err_bohr": _mx(rows, "roundtrip_err"),
    }


# ---------------------------------------------------------------------------------------------
# Fine-tuning path
# ---------------------------------------------------------------------------------------------


def build_prompt(question: str, serialization: str) -> str:
    return f"Q: {question} | Geometry: {serialization} | Force (eV/A, local frame):"


def make_force_items(labels, questions, ids: list[int]) -> list[dict]:
    """Force-question items with Geo2Seq prompt, local-frame target and frame (lab target in eV/A)."""
    items = []
    rank_cache: dict[int, list[int]] = {}
    for qid in ids:
        q = questions[qid]
        if q["task"] != "force":
            continue
        m = int(q["mol"])
        lab = labels[m]
        zs = [int(z) for z in lab["numbers"]]
        pos = np.asarray(lab["pos"], dtype=np.float64)
        f_lab = np.asarray(lab["forces"][int(q["atom"])], dtype=np.float64) * AU_FORCE_TO_EV_ANG
        if not np.isfinite(f_lab).all():
            continue
        if m not in rank_cache:
            rank_cache[m] = canonical_ranks(zs, pos)
        ser, frame = serialize_geo2seq(zs, pos, int(q["atom"]), rank_cache[m])
        items.append({
            "qid": int(qid),
            "mol": m,
            "atom": int(q["atom"]),
            "question": q["question"],
            "prompt": build_prompt(q["question"], ser),
            "answer": " " + format_vector_answer(vector_to_local(f_lab, frame)),
            "frame": frame,
            "target_lab": f_lab,
            "Z": zs,
            "pos": pos,
            "ranks": rank_cache[m],
        })
    return items


def build_lm(lm: str, tok, device: str):
    if lm.startswith("hf:"):
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(lm[3:])
        if model.get_input_embeddings().num_embeddings < tok.vocab_size:
            model.resize_token_embeddings(tok.vocab_size)
    else:
        from transformers import GPT2Config, GPT2LMHeadModel

        cfg = GPT2Config(
            vocab_size=tok.vocab_size, n_positions=2048, n_embd=64, n_layer=2, n_head=2,
            bos_token_id=tok.bos_id, eos_token_id=tok.eos_id, pad_token_id=tok.pad_id,
        )
        model = GPT2LMHeadModel(cfg)
    return model.to(device)


def encode_pair(tok, prompt: str, answer: str | None) -> tuple[list[int], list[int]]:
    p_ids = [tok.bos_id] + tok.encode(prompt)
    if answer is None:
        return p_ids, [-100] * len(p_ids)
    a_ids = tok.encode(answer) + [tok.eos_id]
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def collate_train(tok, batch: list[dict], device: str):
    seqs = [encode_pair(tok, it["prompt"], it["answer"]) for it in batch]
    L = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_id, dtype=torch.long)
    lab = torch.full((len(seqs), L), -100, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return ids.to(device), lab.to(device), att.to(device)


@torch.no_grad()
def generate_answers(model, tok, prompts: list[str], device: str, max_new: int = 24, batch_size: int = 16) -> list[str]:
    """Greedy decoding with left padding; returns the decoded continuation per prompt."""
    model.eval()
    outs: list[str] = []
    for s in range(0, len(prompts), batch_size):
        enc = [[tok.bos_id] + tok.encode(p) for p in prompts[s : s + batch_size]]
        L = max(len(e) for e in enc)
        ids = torch.full((len(enc), L), tok.pad_id, dtype=torch.long)
        att = torch.zeros((len(enc), L), dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, L - len(e):] = torch.tensor(e)
            att[i, L - len(e):] = 1
        gen = model.generate(
            input_ids=ids.to(device), attention_mask=att.to(device), max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.pad_id, eos_token_id=tok.eos_id,
        )
        for row in gen[:, L:].tolist():
            if tok.eos_id in row:
                row = row[: row.index(tok.eos_id)]
            outs.append(tok.decode(row))
    return outs


def score_items(items: list[dict], texts: list[str]) -> dict:
    def _agg(sel):
        if not sel:
            return {"n": 0}
        preds = [p for _, p, _ in sel]
        tgts = [t for _, _, t in sel]
        P, T = np.asarray(preds), np.asarray(tgts)
        cos = (P * T).sum(-1) / np.maximum(np.linalg.norm(P, axis=-1) * np.linalg.norm(T, axis=-1), 1e-12)
        return {
            "n": len(sel),
            "mae_ev_ang": round(float(np.abs(P - T).mean()), 4),
            "cosine": round(float(cos.mean()), 4),
            "zero_vector_mae_ev_ang": round(float(np.abs(T).mean()), 4),
        }

    rows, parsed = [], 0
    for it, txt in zip(items, texts):
        v_loc = parse_vector_answer(txt)
        parsed += int(v_loc is not None)
        pred = rotate_back(v_loc, it["frame"]) if v_loc is not None else np.zeros(3)
        rows.append((it, pred, it["target_lab"]))
    return {
        "parse_rate": round(parsed / max(1, len(items)), 4),
        "all": _agg(rows),
        "non_degenerate": _agg([r for r in rows if not r[0]["frame"].degenerate]),
        "degenerate": _agg([r for r in rows if r[0]["frame"].degenerate]),
        "degenerate_rate": round(sum(r[0]["frame"].degenerate for r in rows) / max(1, len(rows)), 4),
        "planar_rate": round(sum(r[0]["frame"].planar for r in rows) / max(1, len(rows)), 4),
    }


def equivariance_probe(model, tok, items: list[dict], device: str, n_items: int, max_new: int, seed: int = 0) -> dict:
    """Regenerate on randomly rotated / reflected geometries and compare rotated-back answers."""
    sub = items[:n_items]
    if not sub:
        return {"n": 0}
    base = generate_answers(model, tok, [it["prompt"] for it in sub], device, max_new=max_new)
    Qs = random_o3_matrices(len(sub), seed=seed)
    prompts_r, frames_r = [], []
    for it, Q in zip(sub, Qs):
        ser, fr = serialize_geo2seq(it["Z"], it["pos"] @ Q.T, it["atom"], it["ranks"])
        prompts_r.append(build_prompt(it["question"], ser))
        frames_r.append(fr)
    rot = generate_answers(model, tok, prompts_r, device, max_new=max_new)
    errs, same_prompt = [], 0
    for it, Q, fr, b, r, pr in zip(sub, Qs, frames_r, base, rot, prompts_r):
        same_prompt += int(pr == it["prompt"])
        vb, vr = parse_vector_answer(b), parse_vector_answer(r)
        if vb is None or vr is None:
            continue
        y0 = rotate_back(vb, it["frame"])
        if np.linalg.norm(y0) < 1e-6:
            continue
        errs.append(float(np.linalg.norm(rotate_back(vr, fr) - Q @ y0) / np.linalg.norm(y0)))
    return {
        "n": len(sub),
        "n_compared": len(errs),
        "prompt_identical_rate": round(same_prompt / len(sub), 4),
        "eq_err_mean": float(np.mean(errs)) if errs else None,
        "eq_err_max": float(np.max(errs)) if errs else None,
    }


def run_finetune(args) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    labels = pickle.load(open(args.labels, "rb"))
    questions = json.load(open(args.questions, encoding="utf-8"))
    eval_ids = json.loads(Path(args.eval_ids).read_text(encoding="utf-8"))["splits"]

    rng = random.Random(args.seed)
    tr_ids = [i for i, q in enumerate(questions) if q["split"] == "train" and q["task"] == "force"]
    va_ids = [i for i, q in enumerate(questions) if q["split"] == "val" and q["task"] == "force"]
    rng.shuffle(tr_ids)
    rng.shuffle(va_ids)
    train = make_force_items(labels, questions, tr_ids[: args.train_size])
    val = make_force_items(labels, questions, va_ids[: args.val_size])
    evals = {sp: make_force_items(labels, questions, [int(i) for i in eval_ids[sp]]) for sp in ("test", "test_heldout")}
    print(f"Geo2Seq items: train={len(train)} val={len(val)} " + " ".join(f"{k}={len(v)}" for k, v in evals.items()), flush=True)

    device = args.device
    tok = get_tokenizer(args.lm)
    model = build_lm(args.lm, tok, device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    total = max(1, args.epochs * math.ceil(len(train) / args.batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * max(0.0, 1 - s / total))
    t0 = time.time()
    best_val, best_sd = float("inf"), None
    for ep in range(args.epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        for s in range(0, len(order), args.batch_size):
            ids, lab, att = collate_train(tok, [train[i] for i in order[s : s + args.batch_size]], device)
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        v_txt = generate_answers(model, tok, [it["prompt"] for it in val], device, max_new=args.max_new)
        v_res = score_items(val, v_txt)
        v_mae = v_res["all"].get("mae_ev_ang", float("inf"))
        print(f"ep {ep + 1}/{args.epochs} loss={float(loss):.4f} val_mae={v_mae} parse={v_res['parse_rate']} ({time.time() - t0:.0f}s)", flush=True)
        if v_mae < best_val:
            best_val = v_mae
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_sd is not None:
        model.load_state_dict(best_sd)

    out = {
        "status": "MEASURED",
        "baseline": "Geo2Seq-style invariant serialization + text-only causal LM (local-frame force, rotated back)",
        "lm": args.lm,
        "seed": args.seed,
        "train_items": len(train),
        "epochs": args.epochs,
        "eval_ids": args.eval_ids,
        "wall_seconds": None,
    }
    for sp, items in evals.items():
        txt = generate_answers(model, tok, [it["prompt"] for it in items], device, max_new=args.max_new)
        out[sp] = score_items(items, txt)
        out[sp]["o3_equivariance"] = equivariance_probe(model, tok, items, device, args.eq_items, args.max_new, seed=args.seed)
        out[sp]["sample_generations"] = [{"prompt_tail": it["prompt"][-60:], "generated": g} for it, g in list(zip(items, txt))[:3]]
    out["wall_seconds"] = round(time.time() - t0, 1)
    out_dir = Path(args.out_dir) / f"s{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("test", "test_heldout")}, indent=2, default=str)[:2000], flush=True)
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frame-check", action="store_true")
    ap.add_argument("--n-transforms", type=int, default=1000)
    ap.add_argument("--decimals", type=int, default=2)
    ap.add_argument("--labels", default="data/qm9_xtb.pkl")
    ap.add_argument("--questions", default="data/tensorqa_v0.json")
    ap.add_argument("--eval-ids", default="checkpoints/generative_v0/eval_ids.json")
    ap.add_argument("--lm", default="hf:Qwen/Qwen2.5-0.5B", help="'tiny' (random GPT-2, offline) or 'hf:<model_id>'")
    ap.add_argument("--train-size", type=int, default=12000)
    ap.add_argument("--val-size", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--eq-items", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="results/geo2seq_text_baseline")
    args = ap.parse_args(argv)

    if args.frame_check:
        res = run_frame_check(FRAME_CHECK_SMILES, args.n_transforms, args.decimals, seed=args.seed)
        out_p = Path(args.out_dir) / "frame_check.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return res
    return run_finetune(args)


if __name__ == "__main__":
    main()
